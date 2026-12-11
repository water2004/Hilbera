#include "execution/context.hpp"
#include "structure/properties.hpp"
#include "algebra/placement.hpp"
#include "structure/relations.hpp"
#include "structure/sparse.hpp"
#include "structure/lindblad.hpp"
#include "execution/products.hpp"
#include "execution/spectral.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <unordered_set>

namespace hb::execution {
using algebra::Expr;
using algebra::Space;
using algebra::Coordinate;
using structure::SparseEntries;
namespace {
Array act(Runtime& rt,const OperatorAction& op,const Array& value,bool dual=false) {
    const auto expected=dual?op.rows():op.cols();
    if(value.rows!=expected) throw std::invalid_argument("linear action input has the wrong shape");
    auto out=rt.empty(dual?op.cols():op.rows(),value.cols);
    OperatorAction::Scratch scratch;
    op.apply(rt,out,value,dual,scratch);
    return out;
}
std::vector<Index> full_indices(std::size_t count) {
    std::vector<Index> result(count); std::iota(result.begin(),result.end(),0); return result;
}
std::vector<Index> positions(const algebra::CoordinateRelationPtr& proof,std::size_t rows) {
    std::vector<Index> result;
    for(const auto& p:proof->entries) result.push_back(p.first+rows*p.second);
    std::sort(result.begin(),result.end()); return result;
}
std::shared_ptr<CoordinateAction> prepare_coordinate_action(Runtime& rt,const Resident& data,const SparseEntries& entries,
                           std::vector<Index> output,std::size_t rows,std::size_t cols) {
    auto result=std::make_shared<CoordinateAction>();
    result->available=true;result->rows=rows;result->cols=cols;
    std::unordered_map<Index,std::size_t> lookup;
    for(std::size_t i=0;i<output.size();++i) lookup.emplace(output[i],i);
    SparseEntries mapped;
    for(const auto& entry:entries) mapped[{lookup.at(entry.first.first),entry.first.second}]+=entry.second;
    auto csr=structure::csr_entries(output.size(),mapped);
    if(!entries.empty())result->matrix=rt.sparse(output.size(),data.size(),csr.offsets,csr.columns,csr.values);
    result->bytes=entries.size()*((rt.fp32?8:16)+sizeof(Index))+(output.size()+1)*sizeof(Index);
    result->output=coordinate_set(std::move(output));
    result->output->geometry(rows,cols);
    return result;
}
bool coordinate_cacheable(const std::vector<Expr>& expressions){
    for(const auto& expr:expressions)if(expr->has_callback||expr->timed||expr->has_resident)return false;
    return true;
}
std::size_t coordinate_action_hash(unsigned kind,const Resident& input,const std::vector<Expr>& expressions,
                                 const std::vector<Space>& spaces){
    std::size_t h=input.coordinates->hash;
    auto mix=[&](std::size_t value){h^=value+0x9e3779b9u+(h<<6)+(h>>2);};
    mix(kind);mix(input.rows);mix(input.cols);
    for(const auto& expr:expressions)mix(expr->id);
    for(const auto& space:spaces)mix(space.hash());
    return h;
}
std::vector<Index> matrix_permutation(const Expr& expr,std::size_t rows,std::size_t cols) {
    auto a=combination_indices(expr->children[0]->target,expr->children[1]->target,expr->operation!="tensor");
    auto b=combination_indices(expr->children[0]->source,expr->children[1]->source,expr->operation!="tensor");
    if(a.empty()&&b.empty()) return {};
    if(a.empty()) a=full_indices(rows);
    if(b.empty()) b=full_indices(cols);
    std::vector<Index> indices; indices.reserve(checked_area(rows,cols));
    for(auto j:b) for(auto i:a) indices.push_back(i+rows*j);
    return indices;
}
} // namespace

Resident CoordinateAction::apply(Runtime& rt,const Resident& input) const {
    auto values=matrix.storage?runtime_ops::spmm(rt,matrix,input.values):runtime_ops::full(rt,output->positions.size(),1,0.);
    return retained(rt,std::move(values),output,rows,cols);
}

std::shared_ptr<CoordinateAction> Context::coordinate_action(unsigned kind,const Resident& input,
    const std::vector<Expr>& expressions,const std::vector<Space>& spaces) {
    if(!coordinate_cacheable(expressions))return {};
    auto hash=coordinate_action_hash(kind,input,expressions,spaces);
    for(auto it=coordinate_actions_.begin();it!=coordinate_actions_.end();){
        bool expired=false;for(const auto& owner:it->owners)expired|=owner.expired();
        if(expired){bytes_-=it->bytes;auto id=it->id;it=coordinate_actions_.erase(it);order_.remove({2,id});continue;}
        if(it->hash==hash&&it->kind==kind&&it->rows==input.rows&&it->cols==input.cols&&it->spaces==spaces&&it->expressions.size()==expressions.size()){
            bool same=true;for(std::size_t k=0;k<expressions.size();++k)same&=it->expressions[k]==expressions[k]->id;
            if(same&&(it->input==input.coordinates||(it->input->hash==input.coordinates->hash&&it->input->positions==input.coordinates->positions))){
                auto result=it->plan;
                const auto cost=it->storage_bytes();
                if(cost!=it->bytes){bytes_-=it->bytes;it->bytes=cost;bytes_+=cost;trim();}
                return result;
            }
        }
        ++it;
    }
    return {};
}
void Context::remember_coordinate_action(unsigned kind,const Resident& input,const std::vector<Expr>& expressions,
    const std::vector<Space>& spaces,const std::shared_ptr<CoordinateAction>& plan){
    if(!coordinate_cacheable(expressions))return;
    std::vector<std::uint64_t> ids;std::vector<std::weak_ptr<const algebra::Expression>> owners;
    for(const auto& expr:expressions){ids.push_back(expr->id);owners.emplace_back(expr);}
    auto id=++coordinate_serial_;
    CoordinateEntry entry{id,coordinate_action_hash(kind,input,expressions,spaces),0,input.rows,input.cols,
        kind,input.coordinates,std::move(ids),std::move(owners),spaces,plan};
    const auto bytes=entry.storage_bytes();
    if(bytes>16u*1024*1024)return;
    entry.bytes=bytes;coordinate_actions_.push_back(std::move(entry));
    bytes_+=bytes;order_.emplace_back(2,id);trim();
}

ResidentLeaf::ResidentLeaf(std::shared_ptr<Context> context,Resident data,bool normalized,
                           bool positive,bool single_history,algebra::CoordinateRelationPtr proof)
    : context(std::move(context)),data(std::move(data)),normalized(normalized),positive(positive),
      single_history(single_history),proof(this->data.compact()
          ?structure::intersect_relation(this->data.support(),proof):std::move(proof)) {}
Context::Context(std::shared_ptr<Runtime> runtime,std::string backend)
    :runtime(std::move(runtime)),backend(std::move(backend)) {
    if(!this->runtime) throw std::invalid_argument("execution requires a Runtime");
}
std::vector<Index> inverse_indices(const std::vector<Index>& indices) {
    std::vector<Index> result(indices.size(),-1);
    for(std::size_t i=0;i<indices.size();++i) {
        if(indices[i]<0||std::size_t(indices[i])>=indices.size()||result[indices[i]]!=-1)
            throw std::invalid_argument("invalid coordinate permutation");
        result[indices[i]]=i;
    }
    return result;
}
std::vector<Index> combination_indices(const Space& left,const Space& right,bool direct_sum) {
    if(left.is_unit()&&right.is_unit()) return {};
    if(!direct_sum) {
        auto raw=algebra::factors(left), tail=algebra::factors(right);
        raw.insert(raw.end(),tail.begin(),tail.end());
        auto joint=algebra::tensor_product({left,right});
        if(raw==algebra::factors(joint)) return {};
        auto index=algebra::tensor_indices(left,right,joint);
        return inverse_indices(std::vector<Index>(index.begin(),index.end()));
    }
    auto joint=algebra::direct_sum({left,right});
    auto a=algebra::inclusion_indices(left,joint),b=algebra::inclusion_indices(right,joint);
    a.insert(a.end(),b.begin(),b.end());
    bool identity=true;
    for(std::size_t i=0;i<a.size();++i) identity&=a[i]==i;
    return identity?std::vector<Index>{}:inverse_indices(std::vector<Index>(a.begin(),a.end()));
}
Geometry tensor_geometry(const Space& ambient,const Space& active) {
    auto rest=algebra::tensor_quotient(ambient,active);
    Geometry plan; plan.active=active.numeric_dim(); plan.spectators=rest.numeric_dim();
    checked_area(plan.active,plan.spectators);
    auto raw=algebra::tensor_indices(active,rest,ambient);
    plan.gather.reserve(raw.size());
    for(std::size_t j=0;j<plan.spectators;++j)
        for(std::size_t i=0;i<plan.active;++i) plan.gather.push_back(raw[i*plan.spectators+j]);
    plan.restore=inverse_indices(plan.gather); return plan;
}
StorageInfo storage_info(const Expr& expression) {
    if(!expression || !expression->has_resident)return {};
    if(auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expression->leaf))
        return {{leaf->context},leaf->single_history};
    return storage_info(std::vector<Expr>{expression});
}
StorageInfo storage_info(const std::vector<Expr>& expressions) {
    StorageInfo info;
    std::unordered_set<std::uint64_t> seen;
    std::vector<Expr> pending;
    for(const auto& expression:expressions)if(expression && expression->has_resident)pending.push_back(expression);
    while(!pending.empty()) {
        auto expr=pending.back(); pending.pop_back();
        if(!expr || !expr->has_resident || !seen.insert(expr->id).second) continue;
        if(auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expr->leaf)) {
            if(std::find(info.owners.begin(),info.owners.end(),leaf->context)==info.owners.end()) info.owners.push_back(leaf->context);
            info.single_history|=leaf->single_history;
        }
        pending.insert(pending.end(),expr->children.begin(),expr->children.end());
    }
    return info;
}
std::vector<std::shared_ptr<Runtime>> ContextTransaction::owners(const Context& context,const std::vector<Expr>& expressions) {
    std::vector<std::shared_ptr<Runtime>> result;
    for(const auto& owner:storage_info(expressions).owners)
        if(owner->runtime!=context.runtime && std::find(result.begin(),result.end(),owner->runtime)==result.end())result.push_back(owner->runtime);
    return result;
}
std::vector<std::shared_ptr<Runtime>> ContextTransaction::owners(const Context& context,const Expr& expression) {
    if(!expression || !expression->has_resident)return {};
    if(auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expression->leaf)) {
        if(leaf->context->runtime==context.runtime)return {};
        return {leaf->context->runtime};
    }
    return owners(context,std::vector<Expr>{expression});
}
std::vector<std::shared_ptr<Runtime>> ContextTransaction::owners(const Context& context,
    const std::vector<Expr>& coherent,const std::vector<Expr>& channels,const Expr& state) {
    std::vector<Expr> resident;
    if(state && state->has_resident)resident.push_back(state);
    for(const auto* group:{&coherent,&channels})for(const auto& term:*group)
        if(term && term->has_resident)resident.push_back(term);
    return owners(context,resident);
}
std::vector<RuntimeMutex*> ContextTransaction::mutexes(const std::vector<std::shared_ptr<Runtime>>& owners) {
    std::vector<RuntimeMutex*> result;
    result.reserve(owners.size());
    for(const auto& owner:owners)result.push_back(&owner->mutex);
    return result;
}
ContextTransaction::ContextTransaction(const Context& context,const std::vector<Expr>& expressions)
    :owners_(owners(context,expressions)),transaction_(context.runtime->mutex,mutexes(owners_)) {}
ContextTransaction::ContextTransaction(const Context& context,const Expr& expression)
    :owners_(owners(context,expression)),transaction_(context.runtime->mutex,mutexes(owners_)) {}
ContextTransaction::ContextTransaction(const Context& context,const std::vector<Expr>& coherent,
    const std::vector<Expr>& channels,const Expr& state)
    :owners_(owners(context,coherent,channels,state)),transaction_(context.runtime->mutex,mutexes(owners_)) {}
void Context::trim() {
    while(!order_.empty() && (bytes_>16*1024*1024 || order_.size()>512)) {
        auto item=order_.front(); order_.pop_front();
        if(item.first==3){
            auto found=outer_contractions_.find(item.second);
            if(found!=outer_contractions_.end()){bytes_-=found->second.bytes;outer_contractions_.erase(found);}
        } else if(item.first==2){
            auto found=std::find_if(coordinate_actions_.begin(),coordinate_actions_.end(),[&](const auto& entry){return entry.id==item.second;});
            if(found!=coordinate_actions_.end()){bytes_-=found->bytes;coordinate_actions_.erase(found);}
        } else if(item.first==1) {
            auto found=actions_.find(item.second);
            if(found!=actions_.end()) { bytes_-=found->second.bytes; actions_.erase(found); }
        } else {
            auto found=residents_.find(item.second);
            if(found!=residents_.end()) { bytes_-=found->second.bytes; residents_.erase(found); }
        }
    }
}
void Context::clear() { std::lock_guard lock(runtime->mutex); residents_.clear(); actions_.clear();coordinate_actions_.clear();outer_contractions_.clear();order_.clear();bytes_=0;traces_.clear();trace_bytes_=0;plans.reset();operations.reset();density_plans.reset();map_storage.reset();spectral_cache.reset();materializations_.clear();operator_materializations_.clear();runtime->clear_prepared_indices(); }
std::shared_ptr<const OuterContraction> Context::outer_contraction(const Expr& expression) {
    auto found=outer_contractions_.find(expression->id);
    if(found==outer_contractions_.end())return {};
    if(found->second.owner.lock()==expression)return found->second.value;
    bytes_-=found->second.bytes;outer_contractions_.erase(found);order_.remove({3,expression->id});return {};
}
void Context::remember_outer_contraction(const Expr& expression,std::shared_ptr<const OuterContraction> value,std::size_t bytes) {
    if(expression->owns_callback||expression->timed||bytes>8u*1024*1024)return;
    for(auto it=outer_contractions_.begin();it!=outer_contractions_.end();){
        if(it->second.owner.expired()){
            bytes_-=it->second.bytes;order_.remove({3,it->first});it=outer_contractions_.erase(it);
        }else ++it;
    }
    if(auto old=outer_contractions_.find(expression->id);old!=outer_contractions_.end()){
        bytes_-=old->second.bytes;outer_contractions_.erase(old);order_.remove({3,expression->id});
    }
    bytes+=sizeof(OuterEntry);
    outer_contractions_.emplace(expression->id,OuterEntry{expression,std::move(value),bytes});
    bytes_+=bytes;order_.emplace_back(3,expression->id);trim();
}
std::size_t Context::cache_bytes() const { std::lock_guard lock(runtime->mutex);return bytes_+trace_bytes_+runtime->prepared_index_bytes()+spectral_cache_bytes(spectral_cache); }
std::map<std::pair<std::size_t,std::size_t>,std::size_t> Context::materializations()const {std::lock_guard lock(runtime->mutex);return materializations_;}
std::map<std::pair<std::size_t,std::size_t>,std::size_t> Context::operator_materializations()const {std::lock_guard lock(runtime->mutex);return operator_materializations_;}
Expr Context::buffer(const Resident& data,const Space& source,const Space& target,bool normalized,
                     bool positive,bool single_history,algebra::CoordinateRelationPtr proof) {
    if(source.numeric_dim()!=data.cols || target.numeric_dim()!=data.rows)
        throw std::invalid_argument("numerical storage does not match mathematical endpoints");
    auto leaf=std::make_shared<ResidentLeaf>(shared_from_this(),data,normalized,positive,
                                           single_history||runtime->fp32,std::move(proof));
    auto result=algebra::make_expression("buffer",{},source,target,true,0,0,{},std::move(leaf));
    algebra::MathematicalProperties properties;
    if(normalized)properties.normalized=algebra::PropertyEvidence::validated;
    if(positive){properties.positive=properties.hermitian=algebra::PropertyEvidence::validated;properties.density=true;}
    if(normalized && source.is_unit())properties.isometry=algebra::PropertyEvidence::validated;
    return normalized || positive ? algebra::with_properties(result,properties) : result;
}
Resident Context::resident(const Expr& input) {
    auto expr=algebra::resolve_ambient(input);
    ContextTransaction lock(*this,expr);
    if(auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expr->leaf)) {
        if(leaf->context->runtime==runtime) return leaf->data;
        return imported(*runtime,*leaf->context->runtime,leaf->data);
    }
    auto found=residents_.find(expr->id);
    if(found!=residents_.end()) return found->second.data;
    auto result=evaluate(expr);
    if(!result.compact()) {
        auto shape=std::make_pair(result.rows,result.cols);
        if(materializations_.size()<64||materializations_.count(shape))++materializations_[shape];
    }
    auto bytes=result.size()*((runtime->fp32?8:16)+(result.compact()?8:0));
    if(!expr->has_callback && !expr->timed && bytes<=1024*1024 && !expr->has_resident) {
        residents_.emplace(expr->id,ResidentEntry{expr,result,bytes});
        bytes_+=bytes;order_.emplace_back(false,expr->id);trim();
    }
    return result;
}
Array Context::dense(const Expr& expression) {
    auto value=resident(expression);std::lock_guard lock(runtime->mutex);
    auto shape=std::make_pair(value.rows,value.cols);
    if(materializations_.size()<64||materializations_.count(shape))++materializations_[shape];
    return materialize(*runtime,value);
}
Complex Context::scalar(const Expr& expression,std::optional<double> time) {
    ContextTransaction transaction(*this,expression);
    if(!time) if(auto value=factor_scalar(*this,expression)) return *value;
    return algebra::evaluate_scalar(expression,time,[&](const Expr& expr) {
        auto data=resident(expr);std::lock_guard lock(runtime->mutex);
        return algebra::literal(trace(*runtime,data));
    });
}
Resident Context::evaluate(const Expr& expr) {
    auto& rt=*runtime;
    const auto rows=expr->target.numeric_dim(),cols=expr->source.numeric_dim();
    checked_area(rows,cols);
    const auto& op=expr->operation;
    const auto& args=expr->children;
    if(expr->scalar() && op!="array" && op!="csr" && op!="compose") return Resident(runtime_ops::full(rt,1,1,scalar(expr)));
    if(op=="scale") return scaled(rt,resident(args[1]),scalar(args[0]));
    if(op=="dag") return adjoint(rt,resident(args[0]));
    if(op=="add") return linear(rt,{resident(args[0]),resident(args[1])},{1,1});
    if(op=="compose") {
        if(args[1]->operation=="dag" && args[1]->children[0]==args[0] && args[0]->source.is_unit())
            return projector(rt,resident(args[0]));
        auto right=resident(args[1]);
        if(args[0]->source.is_unit() && args[1]->target.is_unit()) {
            auto left=resident(args[0]);
            if(left.compact()&&right.compact()&&left.size()<=structure::coordinate_capacity/std::max(std::size_t{1},right.size())) {
                auto out=runtime_ops::product(rt,left.values,right.values.view(1,right.size()),false,false);
                std::vector<Index> indices;
                for(auto j:right.coordinates->positions) for(auto i:left.coordinates->positions) indices.push_back(i+rows*j);
                return retained(rt,out.view(out.size(),1),std::move(indices),rows,cols);
            }
        }
        return apply_left(args[0],right);
    }
    if(op=="tensor") {
        auto left=resident(args[0]),right=resident(args[1]);
        if((left.compact()||right.compact()) && left.size()<=structure::coordinate_capacity/std::max(std::size_t{1},right.size())) {
            auto li=left.compact()?left.coordinates->positions:full_indices(left.size());
            auto ri=right.compact()?right.coordinates->positions:full_indices(right.size());
            std::vector<Index> selected;selected.reserve(li.size()*ri.size());
            std::map<std::pair<Index,Index>,Index> row_cache,col_cache;
            auto combine=[&](const Space& a,const Space& b,const Space& full,Index i,Index j,auto& cache) {
                auto key=std::make_pair(i,j);auto known=cache.find(key);if(known!=cache.end()) return known->second;
                auto labels=algebra::coordinate_at(a,i),tail=algebra::coordinate_at(b,j);labels.insert(labels.end(),tail.begin(),tail.end());
                auto value=algebra::checked_size(algebra::coordinate_index(full,std::move(labels)),"tensor coordinate");
                cache.emplace(key,value);return Index(value);
            };
            for(auto i:li) for(auto j:ri) {
                auto row=combine(args[0]->target,args[1]->target,expr->target,i%left.rows,j%right.rows,row_cache);
                auto col=combine(args[0]->source,args[1]->source,expr->source,i/left.rows,j/right.rows,col_cache);
                selected.push_back(row+rows*col);
            }
            auto out=runtime_ops::kron(rt,left.values.view(left.size(),1),right.values.view(right.size(),1));
            return retained(rt,std::move(out),std::move(selected),rows,cols);
        }
        auto out=runtime_ops::kron(rt,materialize(rt,left),materialize(rt,right));
        auto ix=matrix_permutation(expr,rows,cols);
        return Resident(ix.empty()?out:runtime_ops::gather(rt,out,rt.indices(ix),rows,cols));
    }
    auto proof=structure::expression_support(expr);
    if(proof && !proof->unknown && proof->entries.size()<checked_area(rows,cols)) {
        auto entries=structure::sparse_coordinates(expr,[&](const Expr& x){return scalar(x);});
        if(entries) {
            auto selected=positions(proof,rows);std::vector<Complex> numbers;numbers.reserve(selected.size());
            for(auto p:selected) {auto found=entries->find({p%rows,p/rows});numbers.push_back(found==entries->end()?Complex{}:found->second);}
            return retained(rt,rt.upload(numbers.size(),1,numbers.data()),std::move(selected),rows,cols);
        }
    }
    if(op=="array") {
        auto leaf=std::dynamic_pointer_cast<const algebra::DenseLeaf>(expr->leaf);
        if(!leaf) throw std::invalid_argument("array has no native coordinate owner");
        return Resident(rt.upload(rows,cols,leaf->values.data()));
    }
    if(op=="zero") return Resident(rt.zeros(rows,cols));
    if(op=="identity") return Resident(runtime_ops::identity(rt,rows));
    return Resident(act(rt,action(expr,cols),runtime_ops::identity(rt,cols)));
}
OperatorAction sparse_action(Runtime& rt,std::size_t rows,std::size_t cols,const SparseEntries& entries,bool drift) {
    auto forward=structure::csr_entries(rows,entries);
    SparseEntries reverse;
    std::vector<Complex> diagonal(rows);
    bool is_diagonal=rows==cols;
    std::vector<double> row_sums(rows),col_sums(cols);
    for(const auto& e:entries) {
        reverse[{e.first.second,e.first.first}]=std::conj(e.second);
        if(e.first.first==e.first.second) diagonal[e.first.first]=e.second;else is_diagonal=false;
        row_sums[e.first.first]+=std::abs(e.second);col_sums[e.first.second]+=std::abs(e.second);
    }
    auto backward=structure::csr_entries(cols,reverse);
    auto a=rt.sparse(rows,cols,forward.offsets,forward.columns,forward.values);
    auto b=rt.sparse(cols,rows,backward.offsets,backward.columns,backward.values);
    Array rates;
    if(is_diagonal) rates=(drift&&rt.fp32)?rt.registers(rows,diagonal.data()):rt.upload(rows,1,diagonal.data());
    double bound=std::numeric_limits<double>::infinity();
    if(drift&&!row_sums.empty()&&!col_sums.empty())
        bound=std::sqrt(*std::max_element(row_sums.begin(),row_sums.end()))*
              std::sqrt(*std::max_element(col_sums.begin(),col_sums.end()))*(1+8*runtime_ops::storage_epsilon(rt));
    return OperatorAction(std::move(a),std::move(b),std::move(rates),bound);
}
OperatorAction Context::action(const Expr& input,std::size_t columns) {
    auto expr=algebra::resolve_ambient(input);ContextTransaction lock(*this,expr);
    auto found=actions_.find(expr->id);if(found!=actions_.end()) return found->second.action;
    auto out=prepare_action(expr,columns);
    auto area=checked_area(expr->target.numeric_dim(),expr->source.numeric_dim());
    auto cost=std::min(area,structure::coordinate_capacity)*(runtime->fp32?8:16);
    if(!expr->has_callback && !expr->timed && cost<=1024*1024 && !expr->has_resident) {
        actions_.emplace(expr->id,ActionEntry{expr,out,cost});bytes_+=cost;order_.emplace_back(true,expr->id);trim();
    }
    return out;
}
OperatorAction Context::prepare_action(const Expr& expr,std::size_t columns) {
    auto& rt=*runtime;const auto rows=expr->target.numeric_dim(),cols=expr->source.numeric_dim();
    const auto& op=expr->operation;const auto& args=expr->children;
    auto record_dense=[&] {
        auto shape=std::make_pair(rows,cols);
        if(operator_materializations_.size()<64||operator_materializations_.count(shape))
            ++operator_materializations_[shape];
    };
    if(op=="identity"||(op=="power"&&expr->integer==0)) return OperatorAction::identity(rows);
    if(op=="zero") return OperatorAction::zero(rows,cols);
    if(op=="array"||op=="buffer") {record_dense();return OperatorAction(dense(expr));}
    if(op=="csr") {
        // Explicit sparse arrays already own their numerical coordinates. A
        // symbolic analysis budget must not prevent their general execution.
        auto leaf=std::dynamic_pointer_cast<const algebra::SparseLeaf>(expr->leaf);
        if(!leaf)throw std::invalid_argument("sparse array has no native coordinate owner");
        std::vector<Index> offsets(leaf->offsets.begin(),leaf->offsets.end());
        std::vector<Index> indices(leaf->columns.begin(),leaf->columns.end());
        std::vector<Index> reverse_offsets(cols+1),reverse_indices(indices.size());
        std::vector<Complex> reverse_values(indices.size()),diagonal(rows);
        for(auto column:indices)++reverse_offsets[column+1];
        std::partial_sum(reverse_offsets.begin(),reverse_offsets.end(),reverse_offsets.begin());
        auto cursor=reverse_offsets;bool is_diagonal=rows==cols;
        for(std::size_t row=0;row<rows;++row)for(auto j=offsets[row];j<offsets[row+1];++j) {
            auto column=indices[j],slot=cursor[column]++;
            reverse_indices[slot]=row;reverse_values[slot]=std::conj(leaf->values[j]);
            if(row==std::size_t(column))diagonal[row]+=leaf->values[j];else is_diagonal=false;
        }
        auto forward=rt.sparse(rows,cols,offsets,indices,leaf->values);
        auto backward=rt.sparse(cols,rows,reverse_offsets,reverse_indices,reverse_values);
        return OperatorAction(std::move(forward),std::move(backward),is_diagonal?rt.upload(rows,1,diagonal.data()):Array{});
    }
    if(op=="dag") return action(args[0],columns).dual();
    if(op=="scale") return action(args[1],columns).scaled(scalar(args[0]));
    if(op=="lift") {
        auto geometry=tensor_geometry(expr->source,args[0]->source);
        return OperatorAction(action(args[0],columns*geometry.spectators),geometry.spectators,
                              rt.indices(geometry.gather),rt.indices(geometry.restore));
    }
    if(expr->endomorphism()) {
        auto local=structure::local_terms(expr->source,{expr},{});
        if(local && !local->coherent.empty() && local->space!=expr->source) {
            auto geometry=tensor_geometry(expr->source,local->space);
            return OperatorAction(action(local->coherent.front(),columns*geometry.spectators),geometry.spectators,
                rt.indices(geometry.gather),rt.indices(geometry.restore));
        }
    }
    if(columns>1&&(op=="tensor"||op=="sum"||op=="stack_kets"||op=="stack_bras")) {
        const auto item=rt.fp32?8:16;
        auto coords=structure::sparse_coordinates(expr,[&](const Expr& e){return scalar(e);},4096/item);
        if(coords) {
            auto ar=args[0]->target.numeric_dim(),ac=args[0]->source.numeric_dim();
            auto br=args[1]->target.numeric_dim(),bc=args[1]->source.numeric_dim();
            auto intermediate=static_cast<long double>(ac)*br;
            long double structured=op=="tensor"?intermediate*(ar+bc)+2*(intermediate+rows):
                static_cast<long double>(ar)*ac+static_cast<long double>(br)*bc+2.L*(rows+cols);
            long double dense=static_cast<long double>(rows)*cols;
            long double sparse=coords->size()+(coords->size()+rows+1)*8.L/item+rows+cols;
            auto fused=std::min(dense,sparse);
            if(columns*(structured-fused)>=fused) {
                bool diagonal=rows==cols&&std::all_of(coords->begin(),coords->end(),[](const auto& e){return e.first.first==e.first.second;});
                if(dense<=sparse&&!diagonal) {
                    std::vector<Complex> values(checked_area(rows,cols));
                    for(const auto& e:*coords)values[e.first.first+rows*e.first.second]=e.second;
                    record_dense();
                    return OperatorAction(rt.upload(rows,cols,values.data()));
                }
                return sparse_action(rt,rows,cols,*coords);
            }
        }
    }
    if(op=="tensor"||op=="sum"||op=="stack_kets"||op=="stack_bras") {
        auto left=action(args[0],columns),right=action(args[1],columns);
        auto out=op=="tensor"?OperatorAction(left,right):OperatorAction::blocks(left,right,op!="stack_bras",op!="stack_kets");
        auto row=combination_indices(args[0]->target,args[1]->target,op!="tensor");
        auto col=combination_indices(args[0]->source,args[1]->source,op!="tensor");
        if(!col.empty()) {SparseEntries entries;for(std::size_t i=0;i<col.size();++i) entries[{col[i],i}]=1.;out=OperatorAction::compose(out,sparse_action(rt,cols,cols,entries));}
        if(!row.empty()) {SparseEntries entries;for(std::size_t i=0;i<row.size();++i) entries[{i,row[i]}]=1.;out=OperatorAction::compose(sparse_action(rt,rows,rows,entries),out);}
        return out;
    }
    auto entries=structure::sparse_coordinates(expr,[&](const Expr& x){return scalar(x);});
    if(entries) {
        bool diagonal=rows==cols&&std::all_of(entries->begin(),entries->end(),[](const auto& e){return e.first.first==e.first.second;});
        auto item=runtime->fp32?8:16;
        long double dense_bytes=static_cast<long double>(rows)*cols*item;
        long double sparse_bytes=2*entries->size()*(item+8)+(rows+cols+2)*8;
        if(!diagonal && dense_bytes<=std::max<long double>(4096,sparse_bytes)) {
            std::vector<Complex> data(checked_area(rows,cols));
            for(const auto& e:*entries) data[e.first.first+rows*e.first.second]=e.second;
            record_dense();
            return OperatorAction(rt.upload(rows,cols,data.data()));
        }
        return sparse_action(rt,rows,cols,*entries);
    }
    if(op=="add") return OperatorAction::add(action(args[0],columns),action(args[1],columns));
    if(op=="compose") return OperatorAction::compose(action(args[0],columns),action(args[1],columns));
    if(op=="power") {
        auto exponent=expr->integer;
        auto base=action(args[0],columns),out=OperatorAction::identity(rows);
        while(exponent>0) {if((exponent&1)!=0) out=OperatorAction::compose(out,base);exponent>>=1;if(exponent>0) base=OperatorAction::compose(base,base);}return out;
    }
    if(rows==1&&cols==1) return OperatorAction(runtime_ops::full(rt,1,1,scalar(expr)));
    throw std::invalid_argument("unsupported native linear expression: "+op);
}
Resident Context::apply_left(const Expr& expression,const Resident& value) {
    auto& rt=*runtime;ContextTransaction lock(*this,expression);
    if(expression->operation=="identity") return value;
    if(value.compact()) {
        const std::vector<Expr> expressions{expression};
        auto plan=coordinate_action(0,value,expressions);
        if(!plan){
            auto prepare=[&]() -> std::shared_ptr<CoordinateAction> {
                auto proof=structure::compose_relation(structure::expression_support(expression),value.support(),
                             expression->target.numeric_dim(),expression->source.numeric_dim(),value.cols);
                if(!proof||proof->unknown)return {};
                auto coordinates=structure::sparse_coordinates(expression,[&](const Expr& x){return scalar(x);});
                if(!coordinates)return {};
                std::map<std::size_t,std::vector<std::pair<std::size_t,Complex>>> columns;
                for(const auto& e:*coordinates)columns[e.first.second].emplace_back(e.first.first,e.second);
                SparseEntries entries;auto out_rows=expression->target.numeric_dim();
                for(std::size_t k=0;k<value.size();++k){
                    auto p=value.coordinates->positions[k];
                    for(const auto& e:columns[p%value.rows])entries[{e.first+out_rows*(p/value.rows),k}]=e.second;
                    if(entries.size()>4*structure::coordinate_capacity)return {};
                }
                return prepare_coordinate_action(rt,value,entries,positions(proof,out_rows),out_rows,value.cols);
            };
            plan=prepare();if(!plan)plan=std::make_shared<CoordinateAction>();
            remember_coordinate_action(0,value,expressions,{},plan);
        }
        if(plan->available)return plan->apply(rt,value);
    }
    return Resident(act(rt,action(expression,value.cols),materialize(rt,value)));
}
Resident Context::kraus(const std::vector<Expr>& expressions,const Resident& value) {
    if(expressions.empty())throw std::invalid_argument("empty Kraus group");
    ContextTransaction lock(*this,expressions);auto& rt=*runtime;
    const auto target=expressions.front()->target.numeric_dim();
    if(value.compact()){
        auto plan=coordinate_action(1,value,expressions);
        if(!plan){
            auto prepare=[&]() -> std::shared_ptr<CoordinateAction> {
                auto proof=structure::kraus_relation(expressions,value.support());
                if(!proof||proof->unknown)return {};
                SparseEntries entries;
                for(const auto& expr:expressions){
                    auto coords=structure::sparse_coordinates(expr,[&](const Expr& x){return scalar(x);});
                    if(!coords)return {};
                    std::map<std::size_t,std::vector<std::pair<std::size_t,Complex>>> columns;
                    for(const auto& e:*coords)columns[e.first.second].emplace_back(e.first.first,e.second);
                    for(std::size_t k=0;k<value.size();++k){
                        auto p=value.coordinates->positions[k];auto& left=columns[p%value.rows];auto& right=columns[p/value.rows];
                        if(left.size()*right.size()+entries.size()>4*structure::coordinate_capacity)return {};
                        for(const auto& a:left)for(const auto& b:right)entries[{a.first+target*b.first,k}]+=a.second*std::conj(b.second);
                    }
                }
                return prepare_coordinate_action(rt,value,entries,positions(proof,target),target,target);
            };
            plan=prepare();if(!plan)plan=std::make_shared<CoordinateAction>();
            remember_coordinate_action(1,value,expressions,{},plan);
        }
        if(plan->available)return plan->apply(rt,value);
    }
    std::vector<Resident> contributions;
    auto full=materialize(rt,value);
    for(const auto& expr:expressions){
        auto a=act(rt,action(expr,full.cols),full);
        auto b=runtime_ops::transform(rt,a,true,true);
        auto c=act(rt,action(expr,b.cols),b);
        contributions.emplace_back(runtime_ops::transform(rt,c,true,true));
    }
    return linear(rt,contributions,std::vector<Complex>(contributions.size(),1));
}
Context::TraceIndices Context::trace_indices(const Space& space,const Space& kept,const Space& discarded,bool pure) {
    // This cache contains only mathematical endpoint views and Runtime index
    // buffers. It never anchors an input state, expression or prepared model.
    auto found=std::find_if(traces_.begin(),traces_.end(),[&](const auto& entry) {
        return entry.space==space && entry.kept==kept && entry.discarded==discarded;
    });
    if(found!=traces_.end()) {
        const auto& selected=pure ? found->pure : found->mixed;
        if(selected.count) {
            const auto result=selected;
            traces_.splice(traces_.begin(),traces_,found);
            return result;
        }
    }
    auto geometry=tensor_geometry(space,kept);
    std::vector<Index> indices;
    if(pure)indices=std::move(geometry.gather);
    else {
        const auto out=kept.numeric_dim(),dimension=space.numeric_dim(),count=discarded.numeric_dim();
        indices.reserve(checked_area(checked_area(out,out),count));
        for(std::size_t j=0;j<out;++j)for(std::size_t i=0;i<out;++i)for(std::size_t r=0;r<count;++r)
            indices.push_back(geometry.gather[i+out*r]+dimension*geometry.gather[j+out*r]);
    }
    bool identity=pure;
    for(std::size_t i=0;identity && i<indices.size();++i)identity=indices[i]==static_cast<Index>(i);
    TraceIndices result{identity ? Indices{} : runtime->indices(indices),indices.size(),identity};
    constexpr std::size_t budget=8*1024*1024;
    const auto bytes=result.values.size*sizeof(Index);
    if(bytes>budget)return result;
    if(found==traces_.end()) {
        traces_.push_front({space,kept,discarded,{},{}});
        found=traces_.begin();
    }
    (pure ? found->pure : found->mixed)=result;
    trace_bytes_+=bytes;
    traces_.splice(traces_.begin(),traces_,found);
    while(traces_.size()>32 || trace_bytes_>budget) {
        trace_bytes_-=(traces_.back().pure.values.size+traces_.back().mixed.values.size)*sizeof(Index);
        traces_.pop_back();
    }
    return result;
}
Resident Context::partial_trace(const Resident& input,const Space& space,const Space& kept,const Space& discarded,bool pure) {
    std::lock_guard lock(runtime->mutex);auto& rt=*runtime;
    if(discarded.is_unit())return pure ? projector(rt,input) : input;
    const auto dimension=space.numeric_dim(),out=kept.numeric_dim();
    if(pure && !input.compact()) {
        const auto plan=trace_indices(space,kept,discarded,true);
        const auto amplitudes=plan.identity ? input.values.view(out,discarded.numeric_dim()) :
            runtime_ops::gather(rt,input.values,plan.values,out,discarded.numeric_dim());
        return Resident(runtime_ops::product(rt,amplitudes,amplitudes,false,true));
    }
    auto data=pure?projector(rt,input):input;
    std::map<std::size_t,std::pair<std::size_t,std::size_t>> cache;
    auto split=[&](std::size_t index) {
        auto found=cache.find(index);if(found!=cache.end()) return found->second;
        algebra::Coordinates a,b;
        for(const auto& label:algebra::coordinate_at(space,index))
            (std::binary_search(kept.identities().begin(),kept.identities().end(),label.first)?a:b).push_back(label);
        auto pair=std::make_pair(algebra::checked_size(algebra::coordinate_index(kept,a),"partial trace coordinate"),
                                 algebra::checked_size(algebra::coordinate_index(discarded,b),"partial trace coordinate"));
        cache.emplace(index,pair);return pair;
    };
    if(data.compact()) {
        const std::vector<Space> spaces{space,kept,discarded};
        if(auto plan=coordinate_action(2,data,{},spaces))return plan->apply(rt,data);
        SparseEntries entries;std::set<Index> selected;
        for(std::size_t k=0;k<data.size();++k) {
            auto p=data.coordinates->positions[k];auto a=split(p%dimension),b=split(p/dimension);
            if(a.second==b.second) {auto q=a.first+out*b.first;entries[{q,k}]=1.;selected.insert(q);}
        }
        auto plan=prepare_coordinate_action(rt,data,entries,std::vector<Index>(selected.begin(),selected.end()),out,out);
        remember_coordinate_action(2,data,{},spaces,plan);
        return plan->apply(rt,data);
    }
    const auto plan=trace_indices(space,kept,discarded,false);
    return Resident(runtime_ops::partial_sum(rt,data.values,plan.values,out,out,discarded.numeric_dim()));
}
Expr Context::transfer(const Expr& expression,bool realize_leaves) {
    ContextTransaction transaction(*this,expression);
    std::unordered_map<std::uint64_t,Expr> memo;
    std::function<Expr(const Expr&)> visit=[&](const Expr& expr)->Expr {
        auto found=memo.find(expr->id);if(found!=memo.end()) return found->second;
        if(auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expr->leaf)) {
            if(leaf->context.get()==this) return expr;
            auto out=buffer(resident(expr),expr->source,expr->target,
                            leaf->normalized&&leaf->context->runtime->fp32==runtime->fp32,
                            leaf->positive&&leaf->context->runtime->fp32==runtime->fp32,leaf->single_history,leaf->proof);
            auto facts=structure::expression_properties(expr);
            if(leaf->context->runtime->fp32!=runtime->fp32) {
                facts.normalized=facts.isometry=facts.unitary=facts.projection=facts.positive_definite=algebra::PropertyEvidence::unknown;
                if(facts.positive!=algebra::PropertyEvidence::unknown)facts.positive=algebra::PropertyEvidence::declared;
                if(facts.hermitian!=algebra::PropertyEvidence::unknown)facts.hermitian=algebra::PropertyEvidence::declared;
            }
            out=algebra::with_properties(out,facts);
            out=algebra::with_operand(out,expr->operand);memo.emplace(expr->id,out);return out;
        }
        if(realize_leaves && !expr->scalar() && expr->children.empty()) {
            // Reuse the ordinary immutable-leaf cache for uploads. Completing
            // a spectator outer product needs its vector leaves, not a dense
            // spectator density or a complete joint state. Existing compact
            // coordinate proofs and the chosen Runtime remain authoritative.
            auto out=buffer(resident(expr),expr->source,expr->target,false,false,
                            storage_info(expr).single_history,structure::expression_support(expr));
            out=structure::evaluated_properties(out,expr);
            out=algebra::with_operand(out,expr->operand);memo.emplace(expr->id,out);return out;
        }
        std::vector<Expr> children;for(const auto& child:expr->children) children.push_back(visit(child));
        auto out=children==expr->children?expr:algebra::make_expression(expr->operation,std::move(children),expr->source,expr->target,
                    expr->scoped,expr->value,expr->integer,expr->indices,expr->leaf,expr->frequency);
        if(out!=expr) {
            bool cast=false;for(const auto& owner:storage_info(expr).owners)cast=cast||owner->runtime->fp32!=runtime->fp32;
            if(cast) {
                // Re-prove algebraic identities from the new children. Old
                // numerical validation is tied to their original precision.
                auto facts=expr->facts;
                facts.normalized=facts.isometry=facts.unitary=facts.projection=facts.positive_definite=algebra::PropertyEvidence::unknown;
                if(facts.positive!=algebra::PropertyEvidence::unknown)facts.positive=algebra::PropertyEvidence::declared;
                if(facts.hermitian!=algebra::PropertyEvidence::unknown)facts.hermitian=algebra::PropertyEvidence::declared;
                out=algebra::with_properties(out,facts);
            } else out=structure::evaluated_properties(out,expr);
        }
        out=algebra::with_operand(out,expr->operand);memo.emplace(expr->id,out);return out;
    };
    return visit(expression);
}
StateStorageInfo state_storage_info(const Expr& expression) {
    StateStorageInfo info;std::vector<Expr> pending{expression};
    std::unordered_set<std::uint64_t> seen;
    std::unordered_set<const void*> leaves,coordinates,proofs;
    std::unordered_map<const void*,std::size_t> array_extents;
    while(!pending.empty()) {
        auto expr=pending.back();pending.pop_back();if(!seen.insert(expr->id).second)continue;
        ++info.nodes;info.metadata_bytes+=sizeof(algebra::Expression)+expr->children.capacity()*sizeof(Expr)+expr->indices.capacity()*sizeof(std::size_t);
        pending.insert(pending.end(),expr->children.begin(),expr->children.end());
        if(!expr->leaf||!leaves.insert(expr->leaf.get()).second)continue;
        if(auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expr->leaf)) {
            info.metadata_bytes+=sizeof(ResidentLeaf);
            // Distinct immutable vector leaves may be column views of one
            // factor batch. Even one column keeps the entire owner alive.
            // Array::view carries that allocation's logical capacity; charge
            // it once rather than just the exposed prefix or slice length.
            const auto extent=leaf->data.values.allocation_size();
            auto& previous=array_extents[leaf->data.values.storage.get()];
            if(extent>previous) {
                const auto added=extent-previous;previous=extent;
                info.resident_elements+=added;info.resident_bytes+=added*(leaf->context->runtime->fp32?8:16);
            }
            if(leaf->data.coordinates) {
                if(coordinates.insert(leaf->data.coordinates.get()).second)
                    info.coordinate_bytes+=leaf->data.coordinates->storage_bytes();
                // Its prepared shape geometry already owns this relation.
                proofs.insert(leaf->data.support().get());
            }
            if(leaf->proof&&proofs.insert(leaf->proof.get()).second)
                info.coordinate_bytes+=sizeof(algebra::CoordinateRelation)+leaf->proof->entries.capacity()*sizeof(algebra::Coordinate);
        } else if(auto leaf=std::dynamic_pointer_cast<const algebra::DenseLeaf>(expr->leaf))
            info.host_bytes+=sizeof(algebra::DenseLeaf)+leaf->values.capacity()*sizeof(Complex);
        else if(auto leaf=std::dynamic_pointer_cast<const algebra::SparseLeaf>(expr->leaf))
            info.host_bytes+=sizeof(algebra::SparseLeaf)+leaf->values.capacity()*sizeof(Complex)+
                (leaf->columns.capacity()+leaf->offsets.capacity())*sizeof(std::size_t);
    }
    return info;
}
CompiledScalars compile_scalars(Context& context,const std::vector<Expr>& expressions) {
    auto program=algebra::scalar_programs(expressions,[&](const Expr& x){return algebra::literal(context.scalar(x));});
    static const std::map<std::string,Op> operations={{"const",Op::constant},{"time",Op::time},{"callback",Op::callback},
        {"add",Op::add},{"mul",Op::multiply},{"div",Op::divide},{"neg",Op::negate},{"pow",Op::power},
        {"conj",Op::conjugate},{"exp",Op::exp},{"sin",Op::sin},{"cos",Op::cos},{"sqrt",Op::sqrt},{"log",Op::log},{"abs",Op::abs},
        {"select_interval",Op::select_interval}};
    CompiledScalars out;
    for(const auto& ins:program.instructions) {
        Instruction instruction{operations.at(ins.operation),0,0,ins.value.real(),ins.value.imag()};
        if(ins.operation=="callback") {
            if(context.runtime->device>=0) throw std::invalid_argument("CUDA does not evaluate Python time callbacks; use symbolic t");
            auto leaf=std::dynamic_pointer_cast<const algebra::CallbackLeaf>(ins.callback->leaf);
            if(!leaf) throw std::invalid_argument("coefficient callback has no native adapter");
            instruction.a=static_cast<std::int32_t>(out.callbacks.size());out.callbacks.push_back(leaf->function);
        } else {
            if(!ins.operands.empty()) instruction.a=static_cast<std::int32_t>(ins.operands[0]);
            if(ins.operands.size()>1) instruction.b=static_cast<std::int32_t>(ins.operands[1]);
        }
        out.instructions.push_back(instruction);
    }
    out.roots.assign(program.roots.begin(),program.roots.end());return out;
}
} // namespace hb::execution
