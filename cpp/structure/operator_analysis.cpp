#include "structure/lindblad.hpp"
#include "algebra/placement.hpp"
#include <algorithm>
#include <cstring>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace hb::structure {
using namespace algebra;
namespace {
bool same_value(std::complex<double>a,std::complex<double>b){
    const double left[]{a.real(),a.imag()},right[]{b.real(),b.imag()};
    return std::memcmp(left,right,sizeof(left))==0;
}
bool same_values(const std::vector<std::complex<double>>&a,const std::vector<std::complex<double>>&b){
    return a.size()==b.size()&&std::equal(a.begin(),a.end(),b.begin(),same_value);
}
bool same_expression(const Expr&a,const Expr&b,ProofBudget*budget=nullptr){
    if(budget)budget->spend();
    if(a==b)return true;
    std::optional<ProofFrame>frame;if(budget)frame.emplace(*budget);
    // Rounded runtime values carry no proof that independently produced
    // mathematical coefficients are equal. Signed zero also distinguishes
    // the two complex branches in functions such as sqrt and log.
    if(a->operation=="numeric_scalar"||b->operation=="numeric_scalar")return false;
    if(a->operation!=b->operation||a->source!=b->source||a->target!=b->target||!same_value(a->value,b->value)||a->integer!=b->integer||a->indices!=b->indices||a->frequency!=b->frequency||a->children.size()!=b->children.size())return false;
    if(a->leaf!=b->leaf){
        auto ad=std::dynamic_pointer_cast<const DenseLeaf>(a->leaf),bd=std::dynamic_pointer_cast<const DenseLeaf>(b->leaf);
        if(ad&&bd){if(!same_values(ad->values,bd->values))return false;}
        else{auto as=std::dynamic_pointer_cast<const SparseLeaf>(a->leaf),bs=std::dynamic_pointer_cast<const SparseLeaf>(b->leaf);if(!as||!bs||!same_values(as->values,bs->values)||as->columns!=bs->columns||as->offsets!=bs->offsets)return false;}
    }
    for(Index i=0;i<a->children.size();++i)if(!same_expression(a->children[i],b->children[i],budget))return false;
    return true;
}
bool scalar_unit(const Expr&e){
    if(e->timed)return false;
    if(e->operation=="scalar")return e->value==std::complex<double>(1);
    if(e->operation=="dag"||e->operation=="conj")return scalar_unit(e->children[0]);
    return false;
}
Expr scalar_product(const Expr&a,const Expr&b){if(scalar_unit(a))return b;if(scalar_unit(b))return a;return make_expression("mul",{a,b},Space::unit(),Space::unit());}
Expr plus(const Expr&a,const Expr&b){return make_expression("add",{a,b},a->source,a->target);}
OperatorTerms grouped_terms(const OperatorTerms&terms,bool by_action,ProofBudget&budget){
    OperatorTerms result;
    for(const auto&term:terms){bool inserted=false;for(auto&other:result)if(same_expression(by_action?term.action:term.coefficient,by_action?other.action:other.coefficient,&budget)){if(by_action)other.coefficient=plus(other.coefficient,term.coefficient);else other.action=plus(other.action,term.action);inserted=true;break;}if(!inserted)result.push_back(term);}
    return result;
}
class TermReader {
    bool split,time;
    ProofBudget budget;
    std::unordered_map<std::uint64_t,OperatorTerms> saved;
    Index retained=0;
    Expr one=literal(1.);
    OperatorTerms combine(const OperatorTerms&a,const OperatorTerms&b,const Expr&node){
        if(a.size()&&b.size()>8192/a.size())throw Unproved("operator expansion budget exceeded");
        OperatorTerms result;
        for(const auto&left:a)for(const auto&right:b){budget.spend();result.push_back({scalar_product(left.coefficient,right.coefficient),make_expression(node->operation,{left.action,right.action},node->source,node->target)});}
        return grouped_terms(result,false,budget);
    }
    OperatorTerms visit(const Expr&node){
        budget.spend();const auto&op=node->operation;const auto&args=node->children;
        if(op=="zero")return {};
        if(op=="scale"){
            // Support already treats a strictly zero coefficient as an
            // annihilator. Keep the operator-term program consistent, so an
            // inactive action cannot later reject an invariant coordinate set.
            if(!args[0]->timed){
                try{if(!exact_constant(args[0],budget))return {};}
                catch(const Unproved&){}
                catch(const std::domain_error&){}
            }
            auto terms=read(args[1]);for(auto&term:terms)term.coefficient=scalar_product(args[0],term.coefficient);return terms;
        }
        bool separate=split&&(op=="add"||op=="dag"||op=="lift");
        if(!separate&&(!time||!node->timed))return {{one,node}};
        if(op=="add"){
            // Read a shared additive child once. Flattening the written tree
            // would exponentially repeat a compact DAG such as (H+X)+(H+Y).
            auto terms=read(args[0]),right=read(args[1]);
            if(terms.size()>8192-right.size())throw Unproved("operator expansion budget exceeded");
            terms.insert(terms.end(),right.begin(),right.end());
            return grouped_terms(terms,separate,budget);
        }
        if(op=="dag"){auto result=read(args[0]);for(auto&term:result){term.coefficient=adjoint_expression(term.coefficient);term.action=adjoint_expression(term.action);}return result;}
        if(op=="compose"||op=="tensor")return combine(read(args[0]),read(args[1]),node);
        if(op=="lift"){auto result=read(args[0]);for(auto&term:result)term.action=make_expression("lift",{term.action},node->source,node->target,false,0.,0,node->indices);return result;}
        if(op=="sum"||op=="stack_kets"||op=="stack_bras"){
            auto left=read(args[0]),right=read(args[1]);OperatorTerms result;
            auto za=make_expression("zero",{},args[0]->source,args[0]->target),zb=make_expression("zero",{},args[1]->source,args[1]->target);
            for(const auto&t:left)result.push_back({t.coefficient,make_expression(op,{t.action,zb},node->source,node->target)});
            for(const auto&t:right)result.push_back({t.coefficient,make_expression(op,{za,t.action},node->source,node->target)});
            return grouped_terms(result,false,budget);
        }
        if(op=="power"){
            if(node->integer<0||node->integer>4096)throw Unproved("operator power expansion budget exceeded");
            auto power=node->integer.convert_to<unsigned>();if(!power)return {{one,identity_expression(node->source)}};
            auto base=read(args[0]);std::optional<OperatorTerms> result;auto product=make_expression("compose",{},node->source,node->target);
            while(power){if(power&1)result=result?combine(*result,base,product):base;power>>=1;if(power)base=combine(base,base,product);}return *result;
        }
        throw Unproved("cannot separate this time dependent operator");
    }
public:
    TermReader(bool s,bool t):split(s),time(t){}
    OperatorTerms read(const Expr&e){
        auto known=saved.find(e->id);if(known!=saved.end()){budget.spend(known->second.size());return known->second;}
        ProofFrame frame(budget);auto result=visit(e);budget.spend(result.size());
        const auto cost=std::max<Index>(1,result.size());
        if(cost<=32768-retained&&saved.size()<1024){saved.emplace(e->id,result);retained+=cost;}
        return result;
    }
};
std::vector<Index> axis_union(const std::vector<TensorAction>&actions){std::set<Index> axes;for(const auto&a:actions)axes.insert(a.axes.begin(),a.axes.end());return {axes.begin(),axes.end()};}
Space axes_space(const std::vector<Space>&leaves,const std::vector<Index>&axes){std::vector<Space> parts;for(auto i:axes)parts.push_back(leaves[i]);return tensor_product(parts);}
Expr on_axes(const TensorAction&action,const Space&space,const std::vector<Index>&axes){if(action.axes.empty())return identity_expression(space);std::vector<Index> positions;for(auto i:action.axes){auto found=std::find(axes.begin(),axes.end(),i);if(found==axes.end())throw AlgebraError("incompatible local support");positions.push_back(found-axes.begin());}return tensor_lift(action.expression,space,positions);}

// Tensor support is a fact of the immutable, already placed expression, not
// of an eigenproblem, a Lindblad model, or a solve. Those consumers share this
// bounded pool. Null `reduced` means the original expression is still needed;
// keeping the original root strongly here would defeat the weak-key lifetime.
struct TensorCacheEntry {
    std::weak_ptr<const Expression> root;
    std::vector<Index> axes;
    Expr reduced;
    std::size_t bytes;
};
std::mutex tensor_cache_mutex;
std::unordered_map<std::uint64_t,TensorCacheEntry> tensor_cache;
std::size_t tensor_cache_bytes=0;
std::uint64_t tensor_cache_hits=0,tensor_cache_misses=0;
constexpr std::size_t tensor_byte_limit=16u<<20,tensor_entry_limit=512;

std::optional<TensorAction> known_tensor_action(const Expr& expression) {
    std::lock_guard lock(tensor_cache_mutex);
    auto found=tensor_cache.find(expression->id);
    if(found!=tensor_cache.end()) {
        if(found->second.root.expired()) {
            tensor_cache_bytes-=found->second.bytes;tensor_cache.erase(found);
        } else {
            ++tensor_cache_hits;
            return TensorAction{found->second.axes,found->second.reduced?found->second.reduced:expression};
        }
    }
    ++tensor_cache_misses;return {};
}

void remember_tensor_action(const Expr& root,const TensorAction& action) {
    // Resident and foreign owners keep their existing execution/language
    // lifetimes. No mathematical cache extends them for a cheap support fact.
    if(root->has_resident||root->owns_callback)return;
    auto reduced=action.expression==root?Expr{}:action.expression;
    std::size_t bytes=sizeof(TensorCacheEntry)+4*sizeof(void*)+action.axes.size()*sizeof(Index);
    std::vector<Expr> pending;if(reduced)pending.push_back(reduced);
    std::unordered_set<std::uint64_t> visited;
    while(!pending.empty()) {
        auto node=std::move(pending.back());pending.pop_back();
        if(node==root)return;
        if(!visited.insert(node->id).second)continue;
        if(visited.size()>4096)return;
        bytes+=sizeof(Expression)+node->operation.capacity()+node->children.capacity()*sizeof(Expr)+node->indices.capacity()*sizeof(Index);
        bytes+=(integer_bits(node->integer)+node->frequency.bit_size()+7)/8;
        if(auto dense=std::dynamic_pointer_cast<const DenseLeaf>(node->leaf))bytes+=sizeof(DenseLeaf)+dense->values.capacity()*sizeof(ScalarValue);
        if(auto sparse=std::dynamic_pointer_cast<const SparseLeaf>(node->leaf))
            bytes+=sizeof(SparseLeaf)+sparse->values.capacity()*sizeof(ScalarValue)+(sparse->columns.capacity()+sparse->offsets.capacity())*sizeof(Index);
        if(bytes>tensor_byte_limit)return;
        pending.insert(pending.end(),node->children.begin(),node->children.end());
    }
    if(bytes>tensor_byte_limit)return;
    std::lock_guard lock(tensor_cache_mutex);
    if(tensor_cache.count(root->id))return;
    // As with support proofs, a full bounded pool can be dropped at once:
    // callers own their current proof and all mathematical results survive.
    if(tensor_cache.size()>=tensor_entry_limit||bytes>tensor_byte_limit-tensor_cache_bytes){tensor_cache.clear();tensor_cache_bytes=0;}
    tensor_cache.emplace(root->id,TensorCacheEntry{root,action.axes,std::move(reduced),bytes});tensor_cache_bytes+=bytes;
}

class TensorReader {
    ProofBudget budget;
    std::unordered_map<std::uint64_t,TensorAction> saved;
    TensorAction visit(const Expr&e){
        const auto&space=e->source;auto leaves=factors(space);const auto&op=e->operation;const auto&args=e->children;
        if(op=="identity")return {{},e};
        if(op=="lift"){auto inner=read(args[0]);for(auto&axis:inner.axes)axis=e->indices[axis];return inner;}
        if(op=="tensor"&&args[0]->endomorphism()&&args[1]->endomorphism()){
            auto a=read(args[0]),b=read(args[1]);auto left=factors(args[0]->source),right=factors(args[1]->source);
            for(auto&i:a.axes)i=std::find(leaves.begin(),leaves.end(),left[i])-leaves.begin();for(auto&i:b.axes)i=std::find(leaves.begin(),leaves.end(),right[i])-leaves.begin();
            if(a.axes.empty())return b;if(b.axes.empty())return a;auto axes=axis_union({a,b});if(a.expression==args[0]&&b.expression==args[1])return {axes,e};return {axes,tensor_expression(a.expression,b.expression)};
        }
        if(op=="add"||op=="compose"||op=="scale"||op=="dag"||op=="power"){
            std::vector<Index> positions;std::vector<TensorAction> actions;bool valid=true;
            for(Index i=0;i<args.size();++i)if(!args[i]->source.is_unit()){if(args[i]->source!=space||args[i]->target!=space){valid=false;break;}positions.push_back(i);actions.push_back(read(args[i]));}
            if(valid&&!actions.empty()){
                auto axes=axis_union(actions);if(axes.empty()&&!leaves.empty())axes.push_back(0);
                if(axes.size()<leaves.size()){auto local=axes_space(leaves,axes);auto children=args;for(Index i=0;i<positions.size();++i)children[positions[i]]=on_axes(actions[i],local,axes);return {axes,make_expression(op,children,local,local,false,e->value,e->integer,e->indices,e->leaf,e->frequency)};}
            }
        }
        std::vector<Index> axes(leaves.size());for(Index i=0;i<axes.size();++i)axes[i]=i;return {axes,e};
    }
public:
    TensorAction read(const Expr&e){
        auto known=saved.find(e->id);if(known!=saved.end())return known->second;
        if(auto shared=known_tensor_action(e)){if(saved.size()<1024)saved.emplace(e->id,*shared);return *shared;}
        ProofFrame frame(budget);budget.spend();auto result=visit(e);
        if(saved.size()<1024)saved.emplace(e->id,result);
        remember_tensor_action(e,result);return result;
    }
};
} // namespace
TensorAnalysisCacheInfo tensor_analysis_cache_info() {
    std::lock_guard lock(tensor_cache_mutex);
    for(auto it=tensor_cache.begin();it!=tensor_cache.end();) {
        if(it->second.root.expired()){tensor_cache_bytes-=it->second.bytes;it=tensor_cache.erase(it);}
        else ++it;
    }
    return {tensor_cache_bytes,tensor_cache.size(),tensor_byte_limit,tensor_entry_limit,tensor_cache_hits,tensor_cache_misses};
}
bool equal_expression(const Expr& a,const Expr& b,ProofBudget& budget){return same_expression(a,b,&budget);}
OperatorTerms operator_terms(const Expr&expression,bool separate_summands,bool separate_time){return TermReader(separate_summands,separate_time).read(resolve_ambient(expression));}
std::vector<Expr> linear_summands(const Expr&expression){std::vector<Expr> result;for(const auto&t:operator_terms(expression,true,false)){if(t.coefficient->operation=="scalar"&&t.coefficient->value==std::complex<double>(1))result.push_back(t.action);else result.push_back(make_expression("scale",{t.coefficient,t.action},t.action->source,t.action->target));}return result;}
TensorAction tensor_action(const Expr&expression){try{return TensorReader{}.read(expression);}catch(const Unproved&){auto leaves=factors(expression->source);std::vector<Index>axes;for(Index i=0;i<leaves.size();++i)axes.push_back(i);return {std::move(axes),expression};}}
std::optional<LocalTerms> local_terms(const Space&space,const std::vector<Expr>&coherent,const std::vector<Expr>&channels){
    try{
    auto leaves=factors(space);if(leaves.size()<2||coherent.empty()&&channels.empty())return {};
    TensorReader reader;std::vector<TensorAction> h,l,all;for(const auto&e:coherent)h.push_back(reader.read(e));for(const auto&e:channels)l.push_back(reader.read(e));all=h;all.insert(all.end(),l.begin(),l.end());auto axes=axis_union(all);if(axes.empty())axes.push_back(0);if(axes.size()==leaves.size())return {};LocalTerms result;result.axes=axes;result.space=axes_space(leaves,axes);for(const auto&a:h)result.coherent.push_back(on_axes(a,result.space,axes));for(const auto&a:l)result.channels.push_back(on_axes(a,result.space,axes));return result;
    }catch(const Unproved&){return {};}
}
std::vector<IndependentTerms> independent_terms(const Space&space,const std::vector<Expr>&coherent,const std::vector<Expr>&channels){
    try{
    auto leaves=factors(space);if(leaves.size()<2)return {};TensorReader reader;std::vector<TensorAction> h,l;for(const auto&e:coherent)for(const auto&part:linear_summands(e))h.push_back(reader.read(part));for(const auto&e:channels)l.push_back(reader.read(e));std::vector<std::vector<Index>> supports;for(const auto&a:h)supports.push_back(a.axes);for(const auto&a:l)supports.push_back(a.axes);auto groups=support_components(supports);if(groups.size()<2)return {};std::vector<IndependentTerms> result;
    for(Index k=0;k<groups.size();++k){IndependentTerms part;part.axes=groups[k];part.space=axes_space(leaves,part.axes);auto contains=[&](const TensorAction&a){return a.axes.empty()?k==0:std::includes(part.axes.begin(),part.axes.end(),a.axes.begin(),a.axes.end());};for(const auto&a:h)if(contains(a))part.coherent.push_back(on_axes(a,part.space,part.axes));for(Index i=0;i<l.size();++i)if(contains(l[i])){part.channel_ids.push_back(i);part.channels.push_back(on_axes(l[i],part.space,part.axes));}result.push_back(std::move(part));}return result;
    }catch(const Unproved&){return {};}
}

// Exact local symbolic loss cancellation. The structural key includes physical
// endpoints and full noncommuting factors, and equality follows every hash/key
// shortcut. It never combines different output channels as amplitudes.
std::optional<ExactOperatorModes> LindbladAnalysis::exact_drift_terms() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);if(drift_read_)return drift_;drift_read_=true;
    AnalysisTimer timer{mutex_,counters_,"exact_local_proof_ns",&retained_bytes_};
    try {
        ProofBudget budget;budget.entries=coordinate_capacity/4;
        ExactOperatorModes result;
        for(const auto&term:groups[0]){
            auto modes=exact_scalar_modes(term.coefficient,budget);if(!modes)return {};
            for(const auto&[w,z]:*modes)if(z)result[w].push_back({ExactComplex(std::complex<double>(0,-1))*z,term.action});
        }
        std::vector<Expr> actions;
        std::vector<TensorAction> local_actions;
        std::vector<RelationPtr> outputs;
        std::vector<bool> output_read;
        const auto leaves=factors(space);
        auto action_id=[&](const Expr&e){
            for(Index i=0;i<actions.size();++i)if(same_expression(actions[i],e,&budget))return i;
            actions.push_back(e);local_actions.push_back(tensor_action(e));outputs.emplace_back();output_read.push_back(false);
            return actions.size()-1;
        };
        auto orthogonal_outputs=[&](Index a,Index b){
            if(a==b)return false;
            const auto&left=local_actions[a];const auto&right=local_actions[b];
            const bool same_axes=left.axes==right.axes;
            std::vector<Index> shared;
            if(same_axes){
                if(left.axes.empty()||left.expression->target!=right.expression->target)return false;
            }else{
                std::set_intersection(left.axes.begin(),left.axes.end(),right.axes.begin(),right.axes.end(),std::back_inserter(shared));
                if(shared.empty())return false;
            }
            for(auto index:{a,b})if(!output_read[index]){outputs[index]=expression_support(local_actions[index].expression,coordinate_capacity/4);output_read[index]=true;}
            const auto&p=outputs[a];const auto&q=outputs[b];
            if(!p->unknown&&p->entries.empty()||!q->unknown&&q->entries.empty())return true;
            if(p->unknown||q->unknown)return false;
            if(!same_axes){
                // Identity on an untouched axis cannot connect disjoint
                // output coordinates on the axes both terms act on.
                const auto project=[&](Index row,const TensorAction& action){
                    Index key=0,stride=1;
                    for(auto axis=action.axes.rbegin();axis!=action.axes.rend();++axis){
                        budget.spend();
                        const auto dim=leaves[*axis].numeric_dim();
                        if(std::binary_search(shared.begin(),shared.end(),*axis)){
                            key+=(row%dim)*stride;stride*=dim;
                        }
                        row/=dim;
                    }
                    return key;
                };
                std::set<Index> occupied;
                for(const auto& row:p->entries)occupied.insert(project(row.first,left));
                for(const auto& row:q->entries)if(occupied.count(project(row.first,right)))return false;
                return true;
            }
            Index i=0,j=0;
            while(i<p->entries.size()&&j<q->entries.size()){
                budget.spend();
                if(p->entries[i].first==q->entries[j].first)return false;
                if(p->entries[i].first<q->entries[j].first)++i;else ++j;
            }
            return true;
        };
        using LossKey=std::tuple<Rational,Index,Index>;
        std::map<LossKey,ExactComplex> loss;
        for(Index channel=1;channel<groups.size();++channel){
            struct ModeAction{Rational frequency;ExactComplex coefficient;Index action;};std::vector<ModeAction> terms;
            for(const auto&term:groups[channel]){auto modes=exact_scalar_modes(term.coefficient,budget);if(!modes)return {};Index id=action_id(term.action);for(const auto&[w,z]:*modes)if(z)terms.push_back({w,z,id});}
            if(terms.size()&&terms.size()>8192/terms.size())return {};
            for(const auto&left:terms)for(const auto&right:terms){
                budget.spend(1+(left.coefficient.bit_size()+right.coefficient.bit_size())/64);
                // Disjoint local output support proves B†A=0 without
                // expanding the spectator identity or sampling a coefficient.
                // The original complete channel amplitude is untouched.
                if(orthogonal_outputs(left.action,right.action))continue;
                LossKey key{left.frequency-right.frequency,right.action,left.action};ExactComplex coefficient=right.coefficient.conjugate()*left.coefficient*ExactComplex(Rational(-1,2));auto found=loss.find(key);if(found!=loss.end())coefficient+=found->second;budget.coefficient(coefficient.bit_size());if(coefficient)loss[key]=std::move(coefficient);else if(found!=loss.end())loss.erase(found);
            }
            budget.storage(loss.size());
        }
        for(const auto&[key,z]:loss){const auto&[w,right,left]=key;auto action=binary_expression("compose",adjoint_expression(actions[right]),actions[left]);result[w].push_back({z,action});}
        for(auto it=result.begin();it!=result.end();)if(it->second.empty())it=result.erase(it);else ++it;
        drift_=std::move(result);account_drift_storage();return drift_;
    }catch(const Unproved&){return {};}catch(const UnsupportedScalar&){return {};}
}
} // namespace hb::structure
