#include "execution/maps.hpp"
#include "structure/properties.hpp"
#include "execution/density_plan.hpp"
#include "execution/products.hpp"
#include "algebra/placement.hpp"
#include "operators/measurement.hpp"
#include "structure/relations.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <deque>
#include <iterator>
#include <map>
#include <sstream>

namespace hb::execution {
using algebra::Expr;
using algebra::MapPtr;
using algebra::Space;
namespace {
void append(Contexts& into,const Contexts& from) {
    for(const auto& item:from) if(std::find(into.begin(),into.end(),item)==into.end()) into.push_back(item);
}
Array import_array(const std::shared_ptr<Context>& target,const std::shared_ptr<Context>& source,const Array& value) {
    if(target->runtime==source->runtime) return value;
    RuntimeTransaction lock({&target->runtime->mutex,&source->runtime->mutex});
    return imported(*target->runtime,*source->runtime,Resident(value)).values;
}
EvolutionOptions interval_options(const algebra::IntervalPtr& interval,const Context& context) {
    EvolutionOptions out;
    out.start=interval->start;out.duration=interval->duration;out.segments=interval->segments;
    out.rtol=interval->rtol.value_or(context.runtime->fp32?3e-5:1e-9);
    out.atol=interval->atol.value_or(context.runtime->fp32?3e-7:1e-11);
    out.max_step=interval->max_step.value_or(std::numeric_limits<double>::infinity());return out;
}
Options segment_options(const EvolutionOptions& options,const std::pair<double,double>& interval) {
    return {interval.first,interval.second,options.rtol,options.atol,options.max_step};
}
std::vector<std::pair<double,double>> segments(const EvolutionOptions& options) {
    return options.segments.empty()&&options.duration?std::vector<std::pair<double,double>>{{options.start,options.duration}}:options.segments;
}
bool native(const MapPlan& plan) {return !plan.map->interval->adapter&&(plan.output->backend=="native"||plan.output->backend=="cuda");}
Expr local_products(MapPlan& plan,const Expr& state) {
    auto& child=*plan.children.front();const auto& map=*plan.map;
    auto natural=product_terms(state);
    if(child.map->source.is_unit()&&!natural)
        natural=std::make_shared<ProductView>(state->source,state->target,
            ProductPartition{{state->source,state->target}},std::vector<ProductTerm>{{algebra::literal(1.),{state}}});
    if(!natural||(!child.map->source.is_unit()&&natural->groups.size()<2))return {};
    // A local map on A also acts locally on an opaque AB factor. Merge only
    // factors touched by its mathematical domain, retaining every independent
    // spectator; no factorization of the AB buffer is inferred.
    const auto active=child.map->source.identities();
    std::vector<Space> selected;
    algebra::Identities overlap;
    ProductPartition partition;
    for(const auto& group:natural->groups){
        overlap.clear();const auto ids=group.first.identities();
        std::set_intersection(active.begin(),active.end(),ids.begin(),ids.end(),std::back_inserter(overlap));
        if(!overlap.empty())selected.push_back(group.first);
        else partition.push_back(group);
    }
    if((selected.empty()&&!child.map->source.is_unit())||partition.empty())return {};
    const auto source=algebra::tensor_product(selected);
    partition.insert(partition.begin(),{source,source});
    auto view=align_products(*natural,partition);
    if(!view)return {};
    std::shared_ptr<MapPlan> expanded;
    auto* local=&child;
    if(source!=child.map->source){
        const auto rebound=algebra::bind_map(child.map,source);
        if(rebound->kind!="local"||rebound->children.size()!=1||rebound->children[0]!=child.map)return {};
        expanded=std::make_shared<MapPlan>();expanded->map=rebound;
        expanded->output=child.output;expanded->children={plan.children.front()};
        expanded->homogeneous=child.homogeneous;expanded->has_callback=child.has_callback;
        expanded->contains_evolution=child.contains_evolution;expanded->single_history=child.single_history;
        expanded->requires_adapter=child.requires_adapter;
        local=expanded.get();
    }
    std::unordered_map<std::uint64_t,Expr> memo;std::vector<ProductTerm> rows;
    for(const auto& row:view->terms) {
        auto found=memo.find(row.parts[0]->id);
        if(found==memo.end()) found=memo.emplace(row.parts[0]->id,local->apply(row.parts[0])).first;
        auto parts=row.parts;auto coefficient=row.coefficient;
        if(local->map->target.is_unit()){
            coefficient=product_coefficient(coefficient,found->second);
            parts.erase(parts.begin());
        }else parts[0]=found->second;
        rows.push_back({std::move(coefficient),std::move(parts)});
    }
    if(local->map->target.is_unit())partition.erase(partition.begin());
    else partition[0]={local->map->target,local->map->target};
    ProductView result{map.target,map.target,std::move(partition),std::move(rows)};
    auto expr=product_expression(result);
    return plan.output->transfer(expr);
}
}
struct MapStorage {
    struct Entry {
        std::string key;std::weak_ptr<const algebra::Map> map;
        std::vector<std::weak_ptr<Context>> environments;
        std::optional<Array> matrix;std::optional<Factorization> factor;
        std::size_t bytes=0;
    };
    std::deque<Entry> entries;
    std::size_t bytes=0;
    std::size_t byte_limit=256u*1024*1024,entry_limit=64;
    std::uint64_t factorizations=0;
    std::map<std::string,std::uint64_t> materializations;
    Entry* get(const std::string& key) {
        for(auto it=entries.begin();it!=entries.end();) {
            bool expired=it->map.expired();for(const auto& env:it->environments)expired=expired||env.expired();
            if(expired){bytes-=it->bytes;it=entries.erase(it);}else {if(it->key==key)return &*it;++it;}
        }
        return nullptr;
    }
    void put(Entry entry) {
        if(entry.bytes>byte_limit||!entry_limit)return;
        for(auto it=entries.begin();it!=entries.end();++it)if(it->key==entry.key){bytes-=it->bytes;entries.erase(it);break;}
        bytes+=entry.bytes;entries.push_back(std::move(entry));
        while(entries.size()>entry_limit||bytes>byte_limit){bytes-=entries.front().bytes;entries.pop_front();}
    }
};
namespace {
MapStorage& cache(Context& context) {
    if(!context.map_storage)context.map_storage=std::make_shared<MapStorage>();return *context.map_storage;
}
struct MatrixRequest {
    std::unordered_map<std::string,Array> values;
    std::unordered_map<std::string,std::size_t> remaining;
    void count(const MapPlan& plan) {
        ++remaining[plan.key()];
        const auto& kind=plan.map->kind;
        if(plan.exported||kind=="scale")count(*plan.children[0]);
        else if(plan.homogeneous&&(kind=="compose"||kind=="add"||kind=="subtract")) {
            count(*plan.children[0]);
            if(plan.children[0]->map!=plan.children[1]->map||plan.has_callback)count(*plan.children[1]);
        }
    }
    void used(const std::string& key,const Array& value) {
        auto found=remaining.find(key);
        if(found!=remaining.end()&&found->second&&--found->second)values[key]=value;
        else values.erase(key);
    }
};
thread_local MatrixRequest* matrix_request=nullptr;
struct MatrixRequestScope {
    MatrixRequest local;
    MatrixRequest* previous=matrix_request;
    bool root;
    explicit MatrixRequestScope(const MapPlan& plan):root(!previous||plan.has_callback) {
        if(root){local.count(plan);matrix_request=&local;}
    }
    ~MatrixRequestScope(){if(root)matrix_request=previous;}
};
void env_keys(const MapPlan& plan,std::ostringstream& key,std::vector<std::weak_ptr<Context>>* environments=nullptr) {
    key<<plan.map->id<<':'<<reinterpret_cast<std::uintptr_t>(plan.output.get())<<':'<<plan.exported<<';';
    if(environments)environments->push_back(plan.output);
    for(const auto& child:plan.children)env_keys(*child,key,environments);
}
MapStorage::Entry cache_entry(const MapPlan& plan) {
    MapStorage::Entry entry;std::ostringstream key;env_keys(plan,key,&entry.environments);entry.key=key.str();entry.map=plan.map;return entry;
}
}
MapCacheInfo map_cache_info(Context& context) {
    std::lock_guard lock(context.runtime->mutex);auto& pool=cache(context);pool.get("");
    MapCacheInfo out;out.bytes=pool.bytes;out.entries=pool.entries.size();
    out.byte_limit=pool.byte_limit;out.entry_limit=pool.entry_limit;
    out.factorizations=pool.factorizations;out.materializations=pool.materializations;
    for(const auto& entry:pool.entries){out.matrices+=bool(entry.matrix);out.factors+=bool(entry.factor);}
    return out;
}
void map_cache_limits(Context& context,std::size_t bytes,std::size_t entries) {
    std::lock_guard lock(context.runtime->mutex);auto& pool=cache(context);
    pool.entries.clear();pool.bytes=0;pool.byte_limit=bytes;pool.entry_limit=entries;
    pool.materializations.clear();pool.factorizations=0;
}
const std::string& MapPlan::key()const {
    std::lock_guard lock(output->runtime->mutex);
    if(cache_key_.empty()){std::ostringstream out;env_keys(*this,out);cache_key_=out.str();}
    return cache_key_;
}
std::shared_ptr<MapPlan> prepare_map(const MapPtr& map,const Contexts& owners,const EnvironmentResolver& resolve,const ExternalEvolution& external) {
    if(!map->bound)throw std::invalid_argument("map execution requires resolved mathematical endpoints");
    auto plan=std::make_shared<MapPlan>();plan->map=map;
    const auto& kind=map->kind;
    if(kind=="compose") {
        auto right=prepare_map(map->children[1],owners,resolve,external);
        auto left=prepare_map(map->children[0],{right->output},resolve,external);
        plan->children={left,right};plan->output=left->output;
    } else if(kind=="add"||kind=="subtract") {
        for(const auto& child:map->children)plan->children.push_back(prepare_map(child,owners,resolve,external));
        plan->output=resolve({plan->children[0]->output,plan->children[1]->output},{});
    } else if(kind=="local"||kind=="scale") {
        plan->children={prepare_map(map->children[0],owners,resolve,external)};plan->output=plan->children[0]->output;
    } else {
        auto actual=owners;
        if(kind=="evolution"&&map->interval->duration) {
            for(const auto* group:{&map->interval->model->coherent,&map->interval->model->collapse})for(const auto& expr:*group){append(actual,storage_info(expr).owners);plan->has_callback=plan->has_callback||expr->has_callback;}
            plan->contains_evolution=true;
        } else if(kind=="kraus")for(const auto& amplitude:map->amplitudes){auto info=storage_info(amplitude);append(actual,info.owners);plan->single_history=plan->single_history||info.single_history;}
        plan->output=resolve(actual,map->selection);
    }
    plan->single_history=plan->single_history||plan->output->runtime->fp32;
    plan->requires_adapter=kind=="evolution"&&!native(*plan);
    if(plan->requires_adapter)plan->external=external;
    for(const auto& child:plan->children){plan->homogeneous=plan->homogeneous&&child->homogeneous&&child->output==plan->output;plan->has_callback=plan->has_callback||child->has_callback;plan->contains_evolution=plan->contains_evolution||child->contains_evolution;plan->single_history=plan->single_history||child->single_history;plan->requires_adapter|=child->requires_adapter;}
    return plan;
}
std::shared_ptr<MapPlan> export_map(std::shared_ptr<MapPlan> plan,std::shared_ptr<Context> output) {
    if(plan->output==output)return plan;
    auto out=std::make_shared<MapPlan>();out->map=plan->map;out->output=std::move(output);out->children={std::move(plan)};
    out->external=out->children[0]->external;out->exported=true;out->homogeneous=false;out->has_callback=out->children[0]->has_callback;
    out->contains_evolution=out->children[0]->contains_evolution;out->single_history=out->output->runtime->fp32||out->children[0]->single_history;out->requires_adapter=out->children[0]->requires_adapter;return out;
}
Expr MapPlan::apply(const Expr& input) {
    if(input->source!=map->source||input->target!=map->source)throw std::invalid_argument("operator must act on the map's declared space");
    if(exported)return output->transfer(children[0]->apply(input));
    const auto& kind=map->kind;auto& rt=*output->runtime;
    if(kind=="compose")return children[0]->apply(children[1]->apply(input));
    if(kind=="add"||kind=="subtract") {
        auto left=children[0]->apply(input);auto right=children[0]->map==children[1]->map&&!has_callback?left:children[1]->apply(input);
        left=output->transfer(left);right=output->transfer(right);
        if(kind=="subtract")right=algebra::make_expression("scale",{algebra::literal(-1.),right},right->source,right->target);
        auto result=algebra::binary_expression("add",left,right);
        if(auto view=product_terms(result);view&&view->groups.size()>1){
            const auto initial=product_terms(input);
            if(view->terms.size()==1||(initial&&view->preserves(*initial))||view->profitable(false))
                return resident_products(*output,*view);
        }
        auto proof=structure::union_relation(structure::expression_support(left),structure::expression_support(right));
        return output->buffer(output->resident(result),map->target,map->target,false,false,single_history,proof);
    }
    if(kind=="scale") {
        auto result=children[0]->apply(input);
        auto expression=algebra::make_expression("scale",{algebra::literal(map->coefficient),result},result->source,result->target);
        if(auto view=product_terms(expression);view&&view->groups.size()>1)return resident_products(*output,*view);
        return output->buffer(output->resident(expression),map->target,map->target,false,false,single_history,structure::expression_support(expression));
    }
    if(kind=="identity")return output->transfer(input);
    if(kind=="local")if(auto result=local_products(*this,input))return result;
    if(kind=="evolution"&&native(*this)) {
        const auto& model=map->interval->model;
        return evolve_linear(output,input,map->source,model->coherent,model->collapse,interval_options(map->interval,*output),std::vector<Index>(map->silent.begin(),map->silent.end()));
    }
    if(kind=="kraus") {
        ContextTransaction transaction(*output,map->amplitudes,{},input);
        if(auto result=factor_kraus(*output,input,map->amplitudes,false))return result;
        auto data=output->resident(input);auto proof=structure::kraus_relation(map->amplitudes,structure::expression_support(input));
        return output->buffer(output->kraus(map->amplitudes,data),map->target,map->target,false,false,single_history,proof);
    }
    auto state=output->dense(input);auto n=map->source.numeric_dim();
    auto result=columns(state.view(checked_area(n,n),1),output);
    return output->buffer(Resident(result.view(map->target.numeric_dim(),map->target.numeric_dim())),map->target,map->target,false,false,single_history);
}
Array MapPlan::columns(const Array& input,std::shared_ptr<Context> owner) {
    const auto& kind=map->kind;auto& rt=*output->runtime;
    if(exported)return import_array(output,children[0]->output,children[0]->columns(input,std::move(owner)));
    if(kind=="compose"){auto middle=children[1]->columns(input,owner);return children[0]->columns(middle,children[1]->output);}
    if(kind=="add"||kind=="subtract") {
        auto left=import_array(output,children[0]->output,children[0]->columns(input,owner));
        auto right=children[0]->map==children[1]->map&&!has_callback?left:import_array(output,children[1]->output,children[1]->columns(input,owner));
        std::lock_guard lock(rt.mutex);return runtime_ops::combination(rt,{left,right},{1.,kind=="add"?1.:-1.});
    }
    if(kind=="scale"){auto value=children[0]->columns(input,owner);std::lock_guard lock(rt.mutex);return runtime_ops::combination(rt,{value},{map->coefficient});}
    auto values=import_array(output,owner,input);
    if(kind=="identity")return values;
    if(kind=="local") {
        auto grouped=grouped_density(output->runtime,values,map->source,map->input_axes);
        auto acted=children[0]->columns(grouped,output);
        return ungrouped_density(output->runtime,acted,map->target,map->output_axes,input.cols);
    }
    if(kind=="evolution") {
        if(!map->interval->duration)return values;
        auto silent=std::vector<Index>(map->silent.begin(),map->silent.end());
        if(!native(*this)){if(!external)throw std::runtime_error("external evolution adapter is unavailable");return external(map->interval,map->source,silent,output,values,false);}
        auto model=prepare_model(output,map->source,map->interval->model->coherent,map->interval->model->collapse);
        auto flow=prepare_density(model,density_coordinates(map->source),silent);auto opts=interval_options(map->interval,*output);
        for(const auto& stage:segments(opts))values=flow->apply(values,segment_options(opts,stage));return values;
    }
    ContextTransaction lock(*output,map->amplitudes);
    if(kind=="coordinates") {
        auto prepared=matrix();return runtime_ops::product(rt,prepared,values,false,false);
    }
    if(kind=="kraus") {
        std::vector<OperatorAction> actions;for(const auto& expr:map->amplitudes)actions.push_back(output->action(expr,map->source.numeric_dim()*values.cols));
        return kraus_columns(rt,actions,values);
    }
    throw std::invalid_argument("unknown native operator map execution kind");
}
Array MapPlan::materialize() {
    auto& rt=*output->runtime;const auto& kind=map->kind;const auto from=checked_area(map->source.numeric_dim(),map->source.numeric_dim());
    const auto to=checked_area(map->target.numeric_dim(),map->target.numeric_dim());checked_area(to,from);
    if(exported)return import_array(output,children[0]->output,children[0]->matrix());
    if(kind=="scale"){auto child=children[0]->matrix();std::lock_guard lock(rt.mutex);return runtime_ops::combination(rt,{child},{map->coefficient});}
    if(kind=="coordinates"){std::lock_guard lock(rt.mutex);return rt.upload(to,from,map->coordinates->values.data());}
    if(kind=="identity"){std::lock_guard lock(rt.mutex);return runtime_ops::identity(rt,from);}
    if(kind=="evolution") {
        if(!map->interval->duration){std::lock_guard lock(rt.mutex);return runtime_ops::identity(rt,from);}
        auto silent=std::vector<Index>(map->silent.begin(),map->silent.end());
        if(!native(*this)){if(!external)throw std::runtime_error("external evolution adapter is unavailable");return external(map->interval,map->source,silent,output,Array{},true);}
        auto model=prepare_model(output,map->source,map->interval->model->coherent,map->interval->model->collapse);
        auto flow=prepare_density(model,density_coordinates(map->source),silent);auto opts=interval_options(map->interval,*output);auto stages=segments(opts);
        auto out=flow->matrix(segment_options(opts,stages.front()));for(std::size_t i=1;i<stages.size();++i)out=flow->apply(out,segment_options(opts,stages[i]));return out;
    }
    if(homogeneous&&(kind=="compose"||kind=="add"||kind=="subtract")) {
        auto left=children[0]->matrix();auto right=children[0]->map==children[1]->map&&!has_callback?left:children[1]->matrix();
        std::lock_guard lock(rt.mutex);return kind=="compose"?runtime_ops::product(rt,left,right,false,false):runtime_ops::combination(rt,{left,right},{1.,kind=="add"?1.:-1.});
    }
    const auto batch=std::max<std::size_t>(1,8192/std::max(from,to));std::vector<Array> results;
    for(std::size_t first=0;first<from;first+=batch) {
        auto count=std::min(batch,from-first);Array input;
        {std::lock_guard lock(rt.mutex);std::vector<Index> indices;for(std::size_t k=0;k<count;++k)indices.push_back(first+k*(from+1));input=runtime_ops::placed(rt,{runtime_ops::full(rt,count,1,1.)},{rt.indices(indices)},from,count);}
        results.push_back(columns(input,output));
    }
    std::lock_guard lock(rt.mutex);return runtime_ops::join_columns(rt,to,results);
}
Array MapPlan::matrix(bool retain) {
    MatrixRequestScope scope(*this);const auto& identity=key();
    if(!has_callback) {
        if(auto found=matrix_request->values.find(identity);found!=matrix_request->values.end()) {
            auto value=found->second;matrix_request->used(identity,value);return value;
        }
        std::lock_guard lock(output->runtime->mutex);
        if(auto entry=cache(*output).get(identity);entry&&entry->matrix) {
            auto value=*entry->matrix;matrix_request->used(identity,value);return value;
        }
    }
    {std::lock_guard lock(output->runtime->mutex);++cache(*output).materializations[map->kind];}
    auto value=materialize();
    if(retain&&!has_callback){
        std::lock_guard lock(output->runtime->mutex);auto& pool=cache(*output);
        auto entry=cache_entry(*this);if(auto previous=pool.get(identity))entry=*previous;
        if(!entry.matrix)entry.bytes+=value.size()*(output->runtime->fp32?8:16);
        entry.matrix=value;pool.put(std::move(entry));
    }
    if(!has_callback)matrix_request->used(identity,value);
    return value;
}
Expr MapPlan::solve(const Expr& rhs) {
    const auto from=checked_area(map->source.numeric_dim(),map->source.numeric_dim()),to=checked_area(map->target.numeric_dim(),map->target.numeric_dim());
    if(from!=to)throw std::invalid_argument("solve requires a square operator map");
    auto value=output->dense(rhs).view(to,1);auto& rt=*output->runtime;std::optional<Factorization> factor;
    if(!has_callback){std::lock_guard lock(rt.mutex);if(auto entry=cache(*output).get(key()))factor=entry->factor;}
    if(!factor){auto dense=matrix(false);std::lock_guard lock(rt.mutex);factor=rt.factor(dense);
        auto& pool=cache(*output);++pool.factorizations;
        if(!has_callback){auto entry=cache_entry(*this);if(auto previous=pool.get(key()))entry=*previous;
            if(!entry.factor)entry.bytes+=dense.size()*(rt.fp32?8:16)+16*from;
            entry.factor=factor;pool.put(std::move(entry));}}
    std::lock_guard lock(rt.mutex);auto result=rt.solve(*factor,value);auto n=map->source.numeric_dim();
    return output->buffer(Resident(result.view(n,n)),map->source,map->source,false,false,single_history||storage_info(rhs).single_history);
}
Expr apply_map(const MapPtr& mapping,const Expr& input,const EnvironmentResolver& resolve,
               const ExternalEvolution& external,bool export_selected) {
    Expr state;
    try {state=algebra::resolve_ambient(input);}
    catch(const algebra::ContextRequired&) {state=algebra::place_square(input,algebra::map_input_space(mapping));}
    if(state->source!=state->target)throw algebra::AlgebraError("operator map requires an endomorphism on a declared space");
    auto bound=algebra::bind_map(mapping,algebra::map_input_space(mapping,state->source));
    if(bound->kind=="identity"&&!export_selected)return state;
    auto plan=prepare_map(bound,storage_info(state).owners,resolve,external);
    if(export_selected)plan=export_map(plan,resolve({plan->output},{}));
    return structure::map_result_properties(plan->apply(state),bound,state);
}
Expr solve_map(const MapPtr& mapping,const Expr& input,const Space& requested,
               const EnvironmentResolver& resolve,const ExternalEvolution& external,bool export_selected) {
    Expr state=input;Space source=requested;
    if(source.is_empty()) {
        try {
            state=algebra::resolve_ambient(input);
            if(state->source!=state->target)throw algebra::AlgebraError("rhs must be an endomorphism on the map's target space");
            source=algebra::map_source_for(mapping,state->source);
        } catch(const algebra::ContextRequired&) {source=algebra::map_input_space(mapping);}
    }
    auto bound=algebra::bind_map(mapping,source);
    if(bound->source.dim()!=bound->target.dim())throw std::invalid_argument("solve requires a square operator map");
    if(state->open())state=algebra::place_square(state,bound->target);
    if(state->source!=bound->target||state->target!=bound->target)throw algebra::AlgebraError("rhs must act on the map's declared target space");
    auto plan=prepare_map(bound,storage_info(state).owners,resolve,external);
    if(export_selected)plan=export_map(plan,resolve({plan->output},{}));
    return plan->solve(state);
}
} // namespace hb::execution
