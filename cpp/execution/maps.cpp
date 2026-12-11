#include "execution/maps.hpp"
#include "structure/properties.hpp"
#include "structure/map_analysis.hpp"
#include "execution/density_plan.hpp"
#include "execution/products.hpp"
#include "execution/contractions.hpp"
#include "structure/outer_products.hpp"
#include "execution/operations.hpp"
#include "algebra/placement.hpp"
#include "operators/measurement.hpp"
#include "structure/relations.hpp"
#include "structure/sparse.hpp"
#include "propagation/linear_solve.hpp"
#include "runtime/runtime_ops.hpp"
#include "runtime/orthogonalization.hpp"

#include <algorithm>
#include <deque>
#include <iterator>
#include <map>
#include <sstream>
#include <unordered_set>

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
std::vector<Expr> map_expressions(const MapPtr& root) {
    std::vector<MapPtr> pending{root};std::vector<Expr> result;
    std::unordered_set<std::uint64_t> visited;
    while(!pending.empty()) {
        auto map=pending.back();pending.pop_back();
        if(!visited.insert(map->id).second)continue;
        result.insert(result.end(),map->amplitudes.begin(),map->amplitudes.end());
        if(map->interval)for(const auto* group:{&map->interval->model->coherent,&map->interval->model->collapse})
            result.insert(result.end(),group->begin(),group->end());
        pending.insert(pending.end(),map->children.begin(),map->children.end());
    }
    return result;
}
Expr local_products(MapPlan& plan,const Expr& state,bool inverse=false,const SolveOptions& options = {}) {
    auto& child=*plan.children.front();const auto& map=*plan.map;
    if(inverse&&child.map->source!=child.map->target)return {};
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
    if(inverse&&view->terms.empty())return {}; // Still test every local inverse for a zero RHS.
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
    // Solve every active full-domain problem, then check the combined original
    // equation. Individual factor residuals do not control a cancelling sum.
    // Suppress only redundant original-action checks inside those solves;
    // their complete-domain factorization/rank/condition checks are unchanged.
    auto local_options=options;
    if(inverse) {
        local_options.rtol=options.rtol.value_or(plan.output->runtime->fp32?3e-5:1e-9);
        local_options.atol=options.atol.value_or(0.);
        local_options.verify_original=false;
    }
    const bool verify=inverse && options.verify_original;
    std::unordered_map<std::uint64_t,Expr> memo,residual_memo;
    std::vector<ProductTerm> rows,residual_rows;
    for(const auto& row:view->terms) {
        auto found=memo.find(row.parts[0]->id);
        if(found==memo.end()) found=memo.emplace(row.parts[0]->id,inverse?local->solve(row.parts[0],local_options):local->apply(row.parts[0])).first;
        if(verify) {
            auto defect=residual_memo.find(row.parts[0]->id);
            if(defect==residual_memo.end()) {
                // Subtract the local numerical arrays before forming Gram
                // products. Subtracting two nearly equal global norms would
                // lose the small residual that the check is meant to measure.
                auto applied=local->apply(found->second);
                const auto left=plan.output->resident(row.parts[0]);
                const auto right=plan.output->resident(applied);
                std::lock_guard lock(plan.output->runtime->mutex);
                auto difference=linear(*plan.output->runtime,{left,right},{1.,-1.});
                defect=residual_memo.emplace(row.parts[0]->id,plan.output->buffer(difference,
                    row.parts[0]->source,row.parts[0]->target)).first;
            }
            auto residual_parts=row.parts;residual_parts[0]=defect->second;
            residual_rows.push_back({row.coefficient,std::move(residual_parts)});
        }
        auto parts=row.parts;auto coefficient=row.coefficient;
        if(local->map->target.is_unit()){
            coefficient=product_coefficient(coefficient,found->second);
            parts.erase(parts.begin());
        }else parts[0]=found->second;
        rows.push_back({std::move(coefficient),std::move(parts)});
    }
    if(verify) {
        const auto residual=product_expression({view->source,view->target,view->groups,std::move(residual_rows)});
        const auto error=log_frobenius_norm(*plan.output,residual,8u<<20,NormBound::upper);
        const auto scale=log_frobenius_norm(*plan.output,state,8u<<20,NormBound::lower);
        const auto rtol=*local_options.rtol,atol=*local_options.atol;
        const auto absolute=atol>0 ? std::log(atol) : -std::numeric_limits<double>::infinity();
        const auto relative=rtol>0 ? std::log(rtol)+scale : -std::numeric_limits<double>::infinity();
        const auto largest=std::max(absolute,relative);
        const auto limit=std::isfinite(largest) ? largest+std::log1p(std::exp(std::min(absolute,relative)-largest)) : largest;
        if(error>limit)
            throw std::runtime_error("linear solve cannot meet the complete product original map residual Frobenius tolerance in the selected precision; use higher precision or a better-conditioned representation");
    }
    if(local->map->target.is_unit())partition.erase(partition.begin());
    else partition[0]={local->map->target,local->map->target};
    ProductView result{map.target,map.target,std::move(partition),std::move(rows)};
    auto expr=product_expression(result);
    return plan.output->transfer(expr,true);
}

// Reuse the Hilbert-expression sparse reader, then form the complete map
// action in column-stacked coordinates. Budgets limit preparation work, not
// the mathematical domain. A failed analysis leaves the dense path intact.
class SparseMapReader {
    algebra::ProofBudget budget;
    std::unordered_map<std::uint64_t,structure::SparseEntries> saved;
    std::size_t retained=0;
    structure::SparseEntries visit(MapPlan& plan) {
        algebra::ProofFrame frame(budget);budget.spend();
        if(plan.exported||!plan.homogeneous||plan.has_callback||plan.requires_adapter)
            throw algebra::Unproved("map requires numerical stage semantics");
        const auto& map=*plan.map;const auto& kind=map.kind;
        const auto in=map.source.numeric_dim(),out=map.target.numeric_dim();
        const auto rows=checked_area(out,out),cols=checked_area(in,in);
        structure::SparseEntries result;
        if(kind=="identity"||(kind=="evolution"&&!map.interval->duration)) {
            budget.storage(rows);for(std::size_t i=0;i<rows;++i)result.emplace(algebra::Coordinate{i,i},1.);
        } else if(kind=="coordinates") {
            if(map.coordinates->values.size()>(128u<<20)/sizeof(Complex))throw algebra::Unproved("map coordinate scan budget exceeded");
            for(std::size_t p=0;p<map.coordinates->values.size();++p)if(map.coordinates->values[p]!=Complex{}) {
                result.emplace(algebra::Coordinate{p%rows,p/rows},map.coordinates->values[p]);budget.storage(result.size());
            }
        } else if(kind=="kraus" || kind=="bilateral") {
            const auto count=kind=="bilateral" ? std::size_t(1) : map.amplitudes.size();
            for(std::size_t term=0;term<count;++term) {
                const auto& amplitude=map.amplitudes[term];
                auto entries=structure::sparse_coordinates(amplitude,[&](const Expr& e){return plan.output->scalar(e);},budget);
                if(!entries)throw algebra::Unproved("opaque Kraus amplitude");
                // Numerical cancellation cannot prove a missing edge. Use
                // the existing conservative mathematical relation, retaining
                // an explicit zero coefficient wherever that proof needs it.
                const auto support=structure::expression_support(amplitude,budget.entries);
                if(support->unknown)throw algebra::Unproved("Kraus support exceeds proof budget");
                for(const auto& key:support->entries)entries->try_emplace(key,0.);
                std::optional<structure::SparseEntries> right;
                if(kind=="bilateral") {
                    right=structure::sparse_coordinates(map.amplitudes[1],[&](const Expr& e){return plan.output->scalar(e);},budget);
                    if(!right)throw algebra::Unproved("opaque bilateral right factor");
                    auto support_right=structure::expression_support(map.amplitudes[1],budget.entries);
                    if(support_right->unknown)throw algebra::Unproved("bilateral right support exceeds proof budget");
                    for(const auto& key:support_right->entries)right->try_emplace(key,0.);
                }
                const auto& right_entries=right ? *right : *entries;
                if(entries->size()&&right_entries.size()>budget.entries/entries->size())throw algebra::Unproved("bilateral map coordinates exceed budget");
                budget.spend(entries->size()*right_entries.size());
                for(const auto& [ij,a]:*entries)for(const auto& [kl,b]:right_entries) {
                    const algebra::Coordinate key{ij.first+out*kl.first,ij.second+in*kl.second};
                    auto value=a*std::conj(b);auto found=result.find(key);
                    if(found!=result.end())value+=found->second;
                    result[key]=value;
                }
                budget.storage(result.size());
            }
        } else if(kind=="scale") {
            result=read(*plan.children[0]);
            if(map.coefficient==Complex{})result.clear();else for(auto& [key,value]:result)value*=map.coefficient;
        } else if(kind=="add"||kind=="subtract") {
            result=read(*plan.children[0]);auto other=read(*plan.children[1]);
            for(const auto& [key,value]:other)result[key]+=(kind=="add"?1.:-1.)*value;
        } else if(kind=="compose") {
            auto left=read(*plan.children[0]),right=read(*plan.children[1]);
            std::map<std::size_t,std::vector<std::pair<std::size_t,Complex>>> rows;
            for(const auto& [ij,value]:right)rows[ij.first].emplace_back(ij.second,value);
            for(const auto& [ik,a]:left) {
                auto found=rows.find(ik.second);if(found==rows.end())continue;
                budget.spend(found->second.size());
                for(const auto& [j,b]:found->second)result[{ik.first,j}]+=a*b;
                budget.storage(result.size());
            }
        } else if(kind=="local") {
            auto child=read(*plan.children[0]);const auto& inner=*map.children[0];
            const auto a=inner.source.numeric_dim(),b=inner.target.numeric_dim();
            const auto rest=in/a;
            if(rest&&rest>budget.entries/rest)throw algebra::Unproved("local map spectators exceed budget");
            const auto copies=rest*rest;
            if(copies&&child.size()>budget.entries/copies)throw algebra::Unproved("local map coordinates exceed budget");
            auto input=density_permutation(map.source,map.input_axes),output=density_permutation(map.target,map.output_axes);
            for(std::size_t spectator=0;spectator<copies;++spectator)for(const auto& [ij,value]:child)
                result.emplace(algebra::Coordinate{std::size_t(output.gather[ij.first+b*b*spectator]),
                    std::size_t(input.gather[ij.second+a*a*spectator])},value);
        } else throw algebra::Unproved("map has no exact sparse action");
        budget.storage(result.size());budget.spend(result.size());return result;
    }
public:
    structure::SparseEntries read(MapPlan& plan) {
        auto found=saved.find(plan.map->id);if(found!=saved.end())return found->second;
        auto result=visit(plan);
        if(result.size()<=32768-retained&&saved.size()<256){saved.emplace(plan.map->id,result);retained+=result.size();}
        return result;
    }
};

struct MapInverseCertificate {
    struct Term { std::vector<std::size_t> path;Complex weight; };
    std::vector<Term> terms;
    Complex identity;
    double contraction=0;
    bool positive=false;
    std::size_t bytes()const {
        std::size_t result=sizeof(*this)+terms.capacity()*sizeof(Term);
        for(const auto& term:terms)result+=term.path.capacity()*sizeof(std::size_t);
        return result;
    }
};

algebra::Rational absolute_bound(const algebra::ExactComplex& z) {
    return (z.real<algebra::Rational(0)?-z.real:z.real)+(z.imag<algebra::Rational(0)?-z.imag:z.imag);
}
algebra::Rational trace_norm_bound(const MapPtr& map,algebra::ProofBudget& budget) {
    using namespace algebra;using E=PropertyEvidence;
    ProofFrame frame(budget);budget.spend();
    const auto& kind=map->kind;
    if(kind=="scale")return absolute_bound(ExactComplex(map->coefficient))*trace_norm_bound(map->children[0],budget);
    if(kind=="add"||kind=="subtract")return trace_norm_bound(map->children[0],budget)+trace_norm_bound(map->children[1],budget);
    if(kind=="compose")return trace_norm_bound(map->children[0],budget)*trace_norm_bound(map->children[1],budget);
    if(kind=="local")return trace_norm_bound(map->children[0],budget);
    const auto properties=structure::map_properties(map);
    // A proved CP trace-nonincreasing map has induced trace norm at most
    // one, including arbitrary ancillary identities. Numerical validation
    // is not a certificate for this algorithm-selection decision.
    if(properties.completely_positive==E::proved&&properties.trace_nonincreasing==E::proved)return Rational(1);
    if(kind!="kraus")throw Unproved("map has no complete-domain norm certificate");
    // ||E||_1 = ||sum K†K||_2 for a CP map. An exact induced row-sum bound
    // on that Hilbert-space effect is sufficient; it never constructs E's
    // d²-by-d² matrix. Strip common spectators with the shared tensor proof.
    auto amplitudes=map->amplitudes;
    if(map->source==map->target)if(auto local=structure::local_terms(map->source,{},amplitudes))amplitudes=local->channels;
    structure::ExactEntries effect;
    for(const auto& amplitude:amplitudes) {
        auto entries=structure::exact_coordinates(amplitude,budget);
        if(!entries)throw Unproved("Kraus norm requires exact coefficient evidence");
        auto product=structure::exact_multiply(structure::exact_adjoint(*entries),*entries,budget);
        structure::exact_accumulate(effect,product,ExactComplex(1),budget);
    }
    std::map<std::size_t,Rational> rows;
    for(const auto& [ij,value]:effect){rows[ij.first]=rows[ij.first]+absolute_bound(value);budget.coefficient(value.bit_size());}
    Rational bound;for(const auto& [row,value]:rows)if(bound<value)bound=value;
    return bound;
}

std::shared_ptr<const MapInverseCertificate> prove_inverse(MapPlan& plan) {
    using namespace algebra;using E=PropertyEvidence;
    if(plan.exported||!plan.homogeneous||plan.has_callback||plan.requires_adapter||plan.map->source!=plan.map->target)return {};
    try {
        ProofBudget budget;ExactComplex identity;
        struct Term { std::vector<std::size_t> path;ExactComplex coefficient;MapPtr map; };
        std::vector<Term> terms;
        std::function<void(const MapPlan&,ExactComplex,std::vector<std::size_t>)> split;
        split=[&](const MapPlan& node,ExactComplex coefficient,std::vector<std::size_t> path) {
            ProofFrame frame(budget);budget.spend();budget.coefficient(coefficient.bit_size());
            if(!coefficient)return;
            const auto& kind=node.map->kind;
            if(kind=="identity"){identity+=coefficient;return;}
            if(kind=="scale"){path.push_back(0);split(*node.children[0],coefficient*ExactComplex(node.map->coefficient),std::move(path));return;}
            if(kind=="add"||kind=="subtract") {
                auto left=path;left.push_back(0);path.push_back(1);
                split(*node.children[0],coefficient,std::move(left));
                split(*node.children[1],kind=="subtract"?-coefficient:coefficient,std::move(path));return;
            }
            if(terms.size()>=1024)throw Unproved("inverse certificate term budget exceeded");
            terms.push_back({std::move(path),std::move(coefficient),node.map});
        };
        split(plan,ExactComplex(1),{});
        if(!identity)return {};
        auto result=std::make_shared<MapInverseCertificate>();result->identity=identity.numeric();
        if(!std::isfinite(result->identity.real())||!std::isfinite(result->identity.imag()))return {};
        result->positive=!identity.imag&&identity.real>Rational(0);
        Rational bound;
        for(const auto& term:terms) {
            auto weight=-term.coefficient/identity;
            bound=bound+absolute_bound(weight)*trace_norm_bound(term.map,budget);
            if(bound>=Rational(1))return {};
            const auto numeric=weight.numeric();
            if(!std::isfinite(numeric.real())||!std::isfinite(numeric.imag()))return {};
            result->terms.push_back({term.path,numeric});
            result->positive=result->positive&&!weight.imag&&weight.real>=Rational(0)
                &&structure::map_properties(term.map).completely_positive==E::proved;
        }
        result->contraction=bound.real64();
        if(Rational::binary(result->contraction)<bound)result->contraction=std::nextafter(result->contraction,std::numeric_limits<double>::infinity());
        if(result->contraction>=1)return {};
        return result;
    } catch(const Unproved&) {return {};}
}
}
struct MapStorage {
    struct Entry {
        std::string key;std::weak_ptr<const algebra::Map> map;
        std::vector<std::weak_ptr<Context>> environments;
        std::optional<Array> matrix;std::optional<Factorization> factor;
        std::optional<SylvesterFactorization> sylvester,preconditioner;
        std::shared_ptr<const structure::SylvesterInverseBound> precondition_proof;
        std::shared_ptr<SparseLinearSolve> structured;
        std::shared_ptr<const MapInverseCertificate> certificate;
        bool certificate_checked=false,iterative=false;
        std::size_t bytes=0;
    };
    std::deque<Entry> entries;
    std::size_t bytes=0;
    std::size_t byte_limit=256u*1024*1024,entry_limit=64;
    std::uint64_t factorizations=0,iterations=0,preconditioner_calls=0,iterative_actions=0;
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
    std::unordered_set<const MapPlan*> counted;
    void count(const MapPlan& plan) {
        ++remaining[plan.key()];
        // A shared preparation executes its children only on its first
        // materialization. Count its incoming uses without expanding its DAG.
        if(!counted.insert(&plan).second)return;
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
void env_keys(const MapPlan& plan,std::ostringstream& key,std::vector<std::weak_ptr<Context>>* environments,
              std::unordered_map<const MapPlan*,std::size_t>& visited) {
    const auto [found,inserted]=visited.emplace(&plan,visited.size());
    if(!inserted){key<<'@'<<found->second<<';';return;}
    key<<plan.map->id<<':'<<reinterpret_cast<std::uintptr_t>(plan.output.get())<<':'<<plan.exported<<';';
    if(environments)environments->push_back(plan.output);
    for(const auto& child:plan.children)env_keys(*child,key,environments,visited);
}
void env_keys(const MapPlan& plan,std::ostringstream& key,std::vector<std::weak_ptr<Context>>* environments=nullptr) {
    std::unordered_map<const MapPlan*,std::size_t> visited;env_keys(plan,key,environments,visited);
}
MapStorage::Entry cache_entry(const MapPlan& plan) {
    MapStorage::Entry entry;std::ostringstream key;env_keys(plan,key,&entry.environments);entry.key=key.str();entry.map=plan.map;return entry;
}
std::shared_ptr<const MapInverseCertificate> inverse_certificate(MapPlan& plan) {
    if(plan.has_callback)return {};
    {
        std::lock_guard lock(plan.output->runtime->mutex);
        if(auto entry=cache(*plan.output).get(plan.key());entry&&entry->certificate_checked)return entry->certificate;
    }
    auto certificate=prove_inverse(plan);
    std::lock_guard lock(plan.output->runtime->mutex);auto& pool=cache(*plan.output);auto entry=cache_entry(plan);
    if(auto previous=pool.get(plan.key()))entry=*previous;
    entry.certificate_checked=true;entry.certificate=certificate;
    if(certificate)entry.bytes+=certificate->bytes();pool.put(std::move(entry));
    return certificate;
}
Array solve_certified(MapPlan& plan,const MapInverseCertificate& certificate,const Array& rhs,double rtol,double atol) {
    ContextTransaction transaction(*plan.output,map_expressions(plan.map));
    std::vector<MapPlan*> terms;std::vector<Complex> weights;
    for(const auto& term:certificate.terms) {
        auto* current=&plan;for(auto index:term.path)current=current->children[index].get();
        terms.push_back(current);weights.push_back(term.weight);
    }
    auto& rt=*plan.output->runtime;
    const auto action=[&](const Array& value) {
        auto result=rt.copy(value);
        for(std::size_t i=0;i<terms.size();++i) {
            auto contribution=terms[i]->columns(value,plan.output);
            rt.linear(result,{result,contribution},{1.,-weights[i]});
        }
        return result;
    };
    auto input=runtime_ops::combination(rt,{rhs},{Complex(1.)/certificate.identity});
    auto result=certified_linear_solve(rt,action,input,plan.map->source.numeric_dim(),certificate.contraction,rtol,atol);
    if(auto entry=cache(*plan.output).get(plan.key()))entry->iterative=true;
    return result;
}
Array solve_preconditioned(MapPlan& plan,const SylvesterFactorization& factor,
    const structure::SylvesterInverseBound& proof,const Array& rhs,double rtol,double atol) {
    ContextTransaction transaction(*plan.output,map_expressions(plan.map));
    auto& rt=*plan.output->runtime;
    const LinearSolveAction action=[&](const Array& x){return plan.columns(x,plan.output);};
    const LinearSolveAction inverse=[&](const Array& x){return rt.sylvester_solve(factor,x);};
    IterativeSolveStats stats;
    auto result=flexible_linear_solve(rt,action,inverse,rhs,proof.inverse_norm,rtol,atol,&stats);
    auto& pool=cache(*plan.output);pool.iterations+=stats.iterations;
    pool.preconditioner_calls+=stats.preconditioner_calls;pool.iterative_actions+=stats.action_calls;
    return result;
}

}
MapCacheInfo map_cache_info(Context& context) {
    std::lock_guard lock(context.runtime->mutex);auto& pool=cache(context);pool.get("");
    MapCacheInfo out;out.bytes=pool.bytes;out.entries=pool.entries.size();
    out.byte_limit=pool.byte_limit;out.entry_limit=pool.entry_limit;
    out.factorizations=pool.factorizations;out.materializations=pool.materializations;
    out.iterations=pool.iterations;out.preconditioner_calls=pool.preconditioner_calls;out.iterative_actions=pool.iterative_actions;
    for(const auto& entry:pool.entries){out.matrices+=bool(entry.matrix);out.factors+=bool(entry.factor)||bool(entry.structured)||bool(entry.sylvester)||bool(entry.preconditioner);out.sylvester_factors+=bool(entry.sylvester);out.preconditioners+=bool(entry.preconditioner);}
    return out;
}
void map_cache_limits(Context& context,std::size_t bytes,std::size_t entries) {
    std::lock_guard lock(context.runtime->mutex);auto& pool=cache(context);
    pool.entries.clear();pool.bytes=0;pool.byte_limit=bytes;pool.entry_limit=entries;
    pool.materializations.clear();pool.factorizations=0;pool.iterations=0;pool.preconditioner_calls=0;pool.iterative_actions=0;
}
const std::string& MapPlan::key()const {
    std::lock_guard lock(output->runtime->mutex);
    if(cache_key_.empty()){std::ostringstream out;env_keys(*this,out);cache_key_=out.str();}
    return cache_key_;
}
std::shared_ptr<MapPlan> prepare_map(const MapPtr& map,const Contexts& owners,const EnvironmentResolver& resolve,const ExternalEvolution& external) {
    struct Input {
        std::uint64_t id;
        std::vector<const Context*> owners;
        bool operator==(const Input& other)const {return id==other.id&&owners==other.owners;}
    };
    struct Hash {
        std::size_t operator()(const Input& input)const {
            auto result=std::size_t(input.id);
            for(auto owner:input.owners)result^=reinterpret_cast<std::uintptr_t>(owner)+0x9e3779b9u+(result<<6)+(result>>2);
            return result;
        }
    };
    // Sharing a mathematical child is safe only with the same ordered input
    // environments. A composition may otherwise resolve that child after a
    // genuine precision/device transition. This memo lives for one preparation
    // request and never keeps a user state or Runtime in a permanent registry.
    std::unordered_map<Input,std::shared_ptr<MapPlan>,Hash> prepared;
    std::function<std::shared_ptr<MapPlan>(const MapPtr&,const Contexts&)> prepare;
    prepare=[&](const MapPtr& map,const Contexts& owners) {
        Input input{map->id,{}};for(const auto& owner:owners)input.owners.push_back(owner.get());
        if(auto known=prepared.find(input);known!=prepared.end())return known->second;
        if(!map->bound)throw std::invalid_argument("map execution requires resolved mathematical endpoints");
        auto plan=std::make_shared<MapPlan>();plan->map=map;
        const auto& kind=map->kind;
        if(kind=="compose") {
            auto right=prepare(map->children[1],owners);
            auto left=prepare(map->children[0],{right->output});
            plan->children={left,right};plan->output=left->output;
        } else if(kind=="add"||kind=="subtract") {
            for(const auto& child:map->children)plan->children.push_back(prepare(child,owners));
            plan->output=resolve({plan->children[0]->output,plan->children[1]->output},{});
        } else if(kind=="local"||kind=="scale") {
            plan->children={prepare(map->children[0],owners)};plan->output=plan->children[0]->output;
        } else {
            auto actual=owners;
            if(kind=="evolution"&&map->interval->duration) {
                for(const auto* group:{&map->interval->model->coherent,&map->interval->model->collapse})for(const auto& expr:*group){append(actual,storage_info(expr).owners);plan->has_callback=plan->has_callback||expr->has_callback;}
                plan->contains_evolution=true;
            } else if(kind=="kraus" || kind=="bilateral")for(const auto& amplitude:map->amplitudes){auto info=storage_info(amplitude);append(actual,info.owners);plan->single_history=plan->single_history||info.single_history;plan->has_callback=plan->has_callback||amplitude->has_callback;}
            plan->output=resolve(actual,map->selection);
        }
        plan->single_history=plan->single_history||plan->output->runtime->fp32;
        plan->requires_adapter=kind=="evolution"&&!native(*plan);
        if(plan->requires_adapter)plan->external=external;
        for(const auto& child:plan->children){plan->homogeneous=plan->homogeneous&&child->homogeneous&&child->output==plan->output;plan->has_callback=plan->has_callback||child->has_callback;plan->contains_evolution=plan->contains_evolution||child->contains_evolution;plan->single_history=plan->single_history||child->single_history;plan->requires_adapter|=child->requires_adapter;}
        // Consume one endpoint-scoped mathematical equality for application,
        // column actions, explicit export and solving. Native evolution itself
        // already uses these Hilbert tensor facts; a containing map sum needs the
        // lifted equality to keep its common spectators out of all work arrays.
        // Resolve environments first: an external adapter must retain its declared
        // system and a heterogeneous graph must retain its transfer boundaries.
        if(kind!="identity"&&kind!="local"&&kind!="evolution"&&plan->homogeneous&&!plan->has_callback&&!plan->requires_adapter)
            if(auto factor=structure::map_tensor_factor(map))
                plan=prepare(factor->factored,{plan->output});
        if(prepared.size()<4096)prepared.emplace(std::move(input),plan);
        return plan;
    };
    return prepare(map,owners);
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
    if(kind=="bilateral") {
        ContextTransaction transaction(*output,map->amplitudes,{},input);
        auto intermediate=algebra::make_expression("compose",{map->amplitudes[0],input},map->source,map->target);
        auto expression=algebra::make_expression("compose",{intermediate,algebra::adjoint_expression(map->amplitudes[1])},map->target,map->target);
        if(auto view=product_terms(expression);view&&view->groups.size()>1&&view->profitable(false))
            return resident_products(*output,*view);
        if(auto outer=structure::outer_products(expression);outer&&outer->profitable())
            return resident_outer(*output,*outer);
        return output->buffer(output->resident(expression),map->target,map->target,false,false,single_history,structure::expression_support(expression));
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
        Array grouped;
        {std::lock_guard lock(rt.mutex);grouped=grouped_density(output->runtime,values,map->source,map->input_axes);}
        auto acted=children[0]->columns(grouped,output);
        std::lock_guard lock(rt.mutex);
        return ungrouped_density(output->runtime,acted,map->target,map->output_axes,input.cols);
    }
    if(kind=="evolution") {
        if(!map->interval->duration)return values;
        auto silent=std::vector<Index>(map->silent.begin(),map->silent.end());
        if(!native(*this)){if(!external)throw std::runtime_error("external evolution adapter is unavailable");return external(map->interval,map->source,silent,output,values,false);}
        return evolve_columns(output,values,map->source,map->interval->model->coherent,map->interval->model->collapse,
                              interval_options(map->interval,*output),silent);
    }
    ContextTransaction lock(*output,map->amplitudes);
    if(kind=="coordinates") {
        auto prepared=matrix();return runtime_ops::product(rt,prepared,values,false,false);
    }
    if(kind=="kraus") {
        std::vector<OperatorAction> actions;for(const auto& expr:map->amplitudes)actions.push_back(output->action(expr,map->source.numeric_dim()*values.cols));
        return kraus_columns(rt,actions,values);
    }
    if(kind=="bilateral") {
        auto left=output->action(map->amplitudes[0],map->source.numeric_dim()*values.cols);
        auto right=output->action(map->amplitudes[1],map->source.numeric_dim()*values.cols);
        return bilateral_columns(rt,left,right,values);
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
        return evolve_columns(output,{},map->source,map->interval->model->coherent,map->interval->model->collapse,
                              interval_options(map->interval,*output),silent);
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
Expr MapPlan::solve(const Expr& rhs,const SolveOptions& options) {
    const auto from=checked_area(map->source.numeric_dim(),map->source.numeric_dim()),to=checked_area(map->target.numeric_dim(),map->target.numeric_dim());
    if(from!=to)throw std::invalid_argument("solve requires a square operator map");
    const auto rtol=options.rtol.value_or(output->runtime->fp32?3e-5:1e-9),atol=options.atol.value_or(0.);
    if(!std::isfinite(rtol)||!std::isfinite(atol)||rtol<0||atol<0||(!rtol&&!atol))
        throw std::invalid_argument("solve tolerances must be finite and nonnegative, with at least one positive");
    if(map->kind=="identity"&&!exported)return output->transfer(rhs);
    if(map->kind=="local"&&!exported)if(auto result=local_products(*this,rhs,true,options))return result;
    auto value=output->dense(rhs).view(to,1);auto result=solve_columns(value,output,options);auto n=map->source.numeric_dim();
    Resident data(result.view(n,n));
    if(!has_callback) {
        std::shared_ptr<SparseLinearSolve> structured;
        {std::lock_guard lock(output->runtime->mutex);if(auto entry=cache(*output).get(key()))structured=entry->structured;}
        if(structured) {
            auto support=structure::expression_support(rhs);
            if(!support->unknown&&support->entries.size()<from) {
                std::vector<Index> initial;initial.reserve(support->entries.size());
                for(const auto& [i,j]:support->entries)initial.push_back(Index(i+n*j));
                auto positions=structured->solution_support(initial);
                std::lock_guard lock(output->runtime->mutex);
                auto selected=gather(*output->runtime,data,positions,positions.size());
                data=retained(*output->runtime,std::move(selected),std::move(positions),n,n);
            }
        }
    }
    auto expression=output->buffer(data,map->source,map->source,false,false,single_history||storage_info(rhs).single_history);
    if(auto certificate=inverse_certificate(*this);certificate&&certificate->positive) {
        const auto original=structure::expression_properties(rhs);algebra::MathematicalProperties properties;
        properties.density=original.density;properties.positive=original.positive;properties.hermitian=original.hermitian;
        expression=algebra::with_properties(expression,properties);
    }
    return expression;
}
Array MapPlan::solve_columns(const Array& input,std::shared_ptr<Context> owner,const SolveOptions& options) {
    bool verify=bool(options.rtol)||bool(options.atol);
    auto result=inverse_columns(input,owner,options,verify);
    if(verify && options.verify_original) {
        // Verify the original staged action, not its assembled coefficients.
        // Their arithmetic can differ in the selected precision (notably
        // I - q I when q rounds to one). One outer check also captures error
        // amplification across inverse factors and spectator grouping.
        auto evaluated=columns(result,output);auto value=import_array(output,owner,input);
        auto& rt=*output->runtime;std::lock_guard lock(rt.mutex);
        auto residual=runtime_ops::combination(rt,{value,evaluated},{1.,-1.});
        const auto rtol=options.rtol.value_or(rt.fp32?3e-5:1e-9),atol=options.atol.value_or(0.);
        // Every independent input column is one complete matrix equation.
        // A maximum-entry test would permit sqrt(dimension) more absolute
        // error after spectator grouping or a generic preconditioned solve.
        Array scratch;
        for(std::size_t j=0;j<value.cols;++j) {
            const auto error=runtime_ops::balanced_norm(rt,residual.view(residual.rows,1,j*residual.rows),scratch);
            const auto scale=runtime_ops::balanced_norm(rt,value.view(value.rows,1,j*value.rows),scratch);
            if(!std::isfinite(error)||!std::isfinite(scale)||error>static_cast<long double>(rtol)*scale+atol)
                throw std::runtime_error("linear solve cannot meet the original map residual Frobenius tolerance in the selected precision; use higher precision or a better-conditioned map");
        }
    }
    return result;
}
Array MapPlan::inverse_columns(const Array& input,std::shared_ptr<Context> owner,const SolveOptions& options,bool& verify) {
    const auto from=checked_area(map->source.numeric_dim(),map->source.numeric_dim()),to=checked_area(map->target.numeric_dim(),map->target.numeric_dim());
    if(from!=to||input.rows!=to)throw std::invalid_argument("solve requires a square operator map and matching rhs");
    if(exported){verify=true;return import_array(output,children[0]->output,children[0]->inverse_columns(input,std::move(owner),options,verify));}
    auto value=import_array(output,owner,input);auto& rt=*output->runtime;
    const auto rtol=options.rtol.value_or(rt.fp32?3e-5:1e-9),atol=options.atol.value_or(0.);
    if(map->kind=="identity")return value;
    if(map->kind=="compose"&&children[0]->map->source.dim()==children[0]->map->target.dim()
       &&children[1]->map->source.dim()==children[1]->map->target.dim()) {
        // Invert the factors in reverse composition order. Both factors
        // must be square: a rectangular preparation/contraction pair can
        // have an invertible product without either factor being invertible.
        verify=true;auto intermediate=children[0]->inverse_columns(value,output,options,verify);
        return import_array(output,children[1]->output,
            children[1]->inverse_columns(intermediate,children[0]->output,options,verify));
    }
    if(map->kind=="local") {
        // L_local tensor identity is invertible exactly when L_local is.
        // Every spectator matrix coordinate becomes an ordinary RHS column.
        verify=true;
        Array grouped;
        {std::lock_guard lock(rt.mutex);grouped=grouped_density(output->runtime,value,map->target,map->output_axes);}
        auto local_options=options;
        // One original matrix RHS becomes spectator_dimension^2 local
        // columns. Allocate its absolute Frobenius budget across that group;
        // relative budgets already combine by the Euclidean triangle bound.
        const auto spectators=map->source.numeric_dim()/children[0]->map->source.numeric_dim();
        if(atol)local_options.atol=atol/static_cast<double>(spectators);
        auto solved=children[0]->inverse_columns(grouped,output,local_options,verify);
        std::lock_guard lock(rt.mutex);
        return ungrouped_density(output->runtime,solved,map->source,map->input_axes,value.cols);
    }
    std::optional<Factorization> factor;std::optional<SylvesterFactorization> sylvester,preconditioner;
    std::shared_ptr<const structure::SylvesterInverseBound> precondition_proof;
    std::shared_ptr<SparseLinearSolve> structured;bool iterative=false;
    if(!has_callback){std::lock_guard lock(rt.mutex);if(auto entry=cache(*output).get(key())){factor=entry->factor;sylvester=entry->sylvester;structured=entry->structured;iterative=entry->iterative;preconditioner=entry->preconditioner;precondition_proof=entry->precondition_proof;}}
    if(sylvester){verify=true;std::lock_guard lock(rt.mutex);return rt.sylvester_solve(*sylvester,value);}
    if(preconditioner&&precondition_proof){verify=true;return solve_preconditioned(*this,*preconditioner,*precondition_proof,value,rtol,atol);}
    if(structured){verify=true;std::lock_guard lock(rt.mutex);return structured->solve(rt,value,rtol,atol);}
    if(iterative)if(auto certificate=inverse_certificate(*this)) {
        verify=true;
        return solve_certified(*this,*certificate,value,rtol,atol);
    }
    // A complete bilateral proof, not an observed RHS support, establishes
    // AX+XB. GEES/TRSYL then work with two Hilbert matrices rather than d^4
    // coefficients. The numerical factor checks the full Sylvester operator
    // and its adjoint; every solve still passes the original staged action.
    const auto dimension=map->source.numeric_dim();
    constexpr std::size_t sylvester_budget=256u<<20;
    const auto scalar_bytes=rt.fp32?8u:16u;
    if(!factor&&homogeneous&&!has_callback&&!requires_adapter&&rt.supports_sylvester()&&dimension>=4&&
       from<=sylvester_budget/(8u*scalar_bytes)) {
        if(auto equation=structure::map_sylvester_form(map)) {
            ContextTransaction transaction(*output,{equation->left,equation->right});
            auto a=output->dense(equation->left),b=output->dense(equation->right);
            sylvester=rt.sylvester_factor(a,b);verify=true;
            auto& pool=cache(*output);++pool.factorizations;
            auto entry=cache_entry(*this);if(auto previous=pool.get(key()))entry=*previous;
            entry.sylvester=sylvester;entry.bytes+=sylvester->bytes;pool.put(std::move(entry));
            return rt.sylvester_solve(*sylvester,value);
        }
    }
    // A useful principal Sylvester operator can remain even when genuine
    // bilateral/recycling terms prevent an exact direct decomposition. The
    // complete-domain coercivity and perturbation proof precedes the first
    // RHS, including a zero RHS. It is never inferred from Krylov convergence.
    // Small maps retain their established direct route; q<=0.8 is a numerical
    // cost choice, stricter than the mathematical q<1 proof.
    if(!factor&&dimension>=16&&homogeneous&&!has_callback&&!requires_adapter&&
       rt.supports_sylvester()&&from<=sylvester_budget/(8u*scalar_bytes)) {
        precondition_proof=structure::map_sylvester_inverse_bound(map);
        if(precondition_proof&&precondition_proof->contraction<=.8) {
            const auto& principal=precondition_proof->split->principal;
            ContextTransaction transaction(*output,{principal.left,principal.right});
            preconditioner=rt.sylvester_factor(output->dense(principal.left),output->dense(principal.right));
            auto& pool=cache(*output);++pool.factorizations;
            auto entry=cache_entry(*this);if(auto previous=pool.get(key()))entry=*previous;
            entry.preconditioner=preconditioner;entry.precondition_proof=precondition_proof;
            entry.bytes+=preconditioner->bytes+sizeof(structure::SylvesterInverseBound);pool.put(std::move(entry));
            verify=true;
            return solve_preconditioned(*this,*preconditioner,*precondition_proof,value,rtol,atol);
        }
    }
    if(!factor&&from>=64&&homogeneous&&!has_callback&&!requires_adapter) {
        try {
            ContextTransaction transaction(*output,map_expressions(map));
            auto entries=SparseMapReader().read(*this);auto csr=structure::csr_entries(to,entries);
            structured=SparseLinearSolve::prepare(rt,from,csr.offsets,csr.columns,csr.values);
            if(structured) {
                verify=true;
                auto& pool=cache(*output);++pool.factorizations;
                auto entry=cache_entry(*this);if(auto previous=pool.get(key()))entry=*previous;
                entry.structured=structured;entry.bytes+=structured->storage_bytes();pool.put(std::move(entry));
                return structured->solve(rt,value,rtol,atol);
            }
        } catch(const algebra::Unproved&) { /* A bounded analysis can decline. */ }
    }
    if(!factor&&from>=64)if(auto certificate=inverse_certificate(*this)) {
        verify=true;
        return solve_certified(*this,*certificate,value,rtol,atol);
    }
    // A dense fallback is useful only while it fits a bounded complete
    // factorization. Never silently allocate d^4 storage for a large map.
    constexpr std::size_t dense_budget=256u<<20;
    if(!factor&&rt.factor_storage_bytes(from)>dense_budget)
        throw std::runtime_error("complete operator map exceeds the dense solve budget; structured factorization is unavailable or exceeds its resource budget, and no certified iterative route applies");
    if(!factor){auto dense=matrix(false);std::lock_guard lock(rt.mutex);factor=rt.factor(dense);
        auto& pool=cache(*output);++pool.factorizations;
        if(!has_callback){auto entry=cache_entry(*this);if(auto previous=pool.get(key()))entry=*previous;
            if(!entry.factor)entry.bytes+=factor->bytes?factor->bytes:rt.factor_storage_bytes(from);
            entry.factor=factor;pool.put(std::move(entry));}}
    Array solved;{std::lock_guard lock(rt.mutex);solved=rt.solve(*factor,value);}
    return solved;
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
    if(structure::expression_properties(state).density)validate_density_factors(*plan->output,state);
    return structure::map_result_properties(plan->apply(state),bound,state);
}
Expr solve_map(const MapPtr& mapping,const Expr& input,const Space& requested,
               const EnvironmentResolver& resolve,const ExternalEvolution& external,bool export_selected,const SolveOptions& options) {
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
    if(structure::expression_properties(state).density)validate_density_factors(*plan->output,state);
    return plan->solve(state,options);
}
} // namespace hb::execution
