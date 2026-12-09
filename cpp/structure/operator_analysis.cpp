#include "structure/lindblad.hpp"
#include "algebra/placement.hpp"
#include <algorithm>
#include <set>
#include <unordered_map>

namespace hb::structure {
using namespace algebra;
namespace {
bool same_expression(const Expr&a,const Expr&b){
    if(a==b)return true;
    if(a->operation!=b->operation||a->source!=b->source||a->target!=b->target||a->value!=b->value||a->integer!=b->integer||a->indices!=b->indices||a->frequency!=b->frequency||a->children.size()!=b->children.size())return false;
    if(a->leaf!=b->leaf){
        auto ad=std::dynamic_pointer_cast<const DenseLeaf>(a->leaf),bd=std::dynamic_pointer_cast<const DenseLeaf>(b->leaf);
        if(ad&&bd){if(ad->values!=bd->values)return false;}
        else{auto as=std::dynamic_pointer_cast<const SparseLeaf>(a->leaf),bs=std::dynamic_pointer_cast<const SparseLeaf>(b->leaf);if(!as||!bs||as->values!=bs->values||as->columns!=bs->columns||as->offsets!=bs->offsets)return false;}
    }
    for(Index i=0;i<a->children.size();++i)if(!same_expression(a->children[i],b->children[i]))return false;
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
OperatorTerms grouped_terms(const OperatorTerms&terms,bool by_action){
    OperatorTerms result;
    for(const auto&term:terms){bool inserted=false;for(auto&other:result)if(same_expression(by_action?term.action:term.coefficient,by_action?other.action:other.coefficient)){if(by_action)other.coefficient=plus(other.coefficient,term.coefficient);else other.action=plus(other.action,term.action);inserted=true;break;}if(!inserted)result.push_back(term);}
    return result;
}
class TermReader {
    bool split,time;
    ProofBudget budget;
    std::unordered_map<std::uint64_t,OperatorTerms> saved;
    Expr one=literal(1.);
    OperatorTerms combine(const OperatorTerms&a,const OperatorTerms&b,const Expr&node){
        if(a.size()&&b.size()>8192/a.size())throw Unproved("operator expansion budget exceeded");
        OperatorTerms result;
        for(const auto&left:a)for(const auto&right:b){budget.spend();result.push_back({scalar_product(left.coefficient,right.coefficient),make_expression(node->operation,{left.action,right.action},node->source,node->target)});}
        return grouped_terms(result,false);
    }
    OperatorTerms visit(const Expr&node){
        budget.spend();const auto&op=node->operation;const auto&args=node->children;
        if(op=="zero")return {};
        if(op=="scale"){auto terms=read(args[1]);for(auto&term:terms)term.coefficient=scalar_product(args[0],term.coefficient);return terms;}
        bool separate=split&&(op=="add"||op=="dag"||op=="lift");
        if(!separate&&(!time||!node->timed))return {{one,node}};
        if(op=="add"){auto a=read(args[0]),b=read(args[1]);a.insert(a.end(),b.begin(),b.end());return grouped_terms(a,separate);}
        if(op=="dag"){auto result=read(args[0]);for(auto&term:result){term.coefficient=adjoint_expression(term.coefficient);term.action=adjoint_expression(term.action);}return result;}
        if(op=="compose"||op=="tensor")return combine(read(args[0]),read(args[1]),node);
        if(op=="lift"){auto result=read(args[0]);for(auto&term:result)term.action=make_expression("lift",{term.action},node->source,node->target,false,0.,0,node->indices);return result;}
        if(op=="sum"||op=="stack_kets"||op=="stack_bras"){
            auto left=read(args[0]),right=read(args[1]);OperatorTerms result;
            auto za=make_expression("zero",{},args[0]->source,args[0]->target),zb=make_expression("zero",{},args[1]->source,args[1]->target);
            for(const auto&t:left)result.push_back({t.coefficient,make_expression(op,{t.action,zb},node->source,node->target)});
            for(const auto&t:right)result.push_back({t.coefficient,make_expression(op,{za,t.action},node->source,node->target)});
            return grouped_terms(result,false);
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
    OperatorTerms read(const Expr&e){auto known=saved.find(e->id);if(known!=saved.end())return known->second;auto result=visit(e);saved.emplace(e->id,result);return result;}
};
std::vector<Index> axis_union(const std::vector<TensorAction>&actions){std::set<Index> axes;for(const auto&a:actions)axes.insert(a.axes.begin(),a.axes.end());return {axes.begin(),axes.end()};}
Space axes_space(const std::vector<Space>&leaves,const std::vector<Index>&axes){std::vector<Space> parts;for(auto i:axes)parts.push_back(leaves[i]);return tensor_product(parts);}
Expr on_axes(const TensorAction&action,const Space&space,const std::vector<Index>&axes){if(action.axes.empty())return identity_expression(space);std::vector<Index> positions;for(auto i:action.axes){auto found=std::find(axes.begin(),axes.end(),i);if(found==axes.end())throw AlgebraError("incompatible local support");positions.push_back(found-axes.begin());}return tensor_lift(action.expression,space,positions);}
class TensorReader {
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
    TensorAction read(const Expr&e){auto known=saved.find(e->id);if(known!=saved.end())return known->second;auto result=visit(e);saved.emplace(e->id,result);return result;}
};
} // namespace
OperatorTerms operator_terms(const Expr&expression,bool separate_summands,bool separate_time){return TermReader(separate_summands,separate_time).read(resolve_ambient(expression));}
std::vector<Expr> linear_summands(const Expr&expression){std::vector<Expr> result;for(const auto&t:operator_terms(expression,true,false)){if(t.coefficient->operation=="scalar"&&t.coefficient->value==std::complex<double>(1))result.push_back(t.action);else result.push_back(make_expression("scale",{t.coefficient,t.action},t.action->source,t.action->target));}return result;}
TensorAction tensor_action(const Expr&expression){return TensorReader{}.read(expression);}
std::optional<LocalTerms> local_terms(const Space&space,const std::vector<Expr>&coherent,const std::vector<Expr>&channels){
    auto leaves=factors(space);if(leaves.size()<2||coherent.empty()&&channels.empty())return {};
    TensorReader reader;std::vector<TensorAction> h,l,all;for(const auto&e:coherent)h.push_back(reader.read(e));for(const auto&e:channels)l.push_back(reader.read(e));all=h;all.insert(all.end(),l.begin(),l.end());auto axes=axis_union(all);if(axes.empty())axes.push_back(0);if(axes.size()==leaves.size())return {};LocalTerms result;result.axes=axes;result.space=axes_space(leaves,axes);for(const auto&a:h)result.coherent.push_back(on_axes(a,result.space,axes));for(const auto&a:l)result.channels.push_back(on_axes(a,result.space,axes));return result;
}
std::vector<IndependentTerms> independent_terms(const Space&space,const std::vector<Expr>&coherent,const std::vector<Expr>&channels){
    auto leaves=factors(space);if(leaves.size()<2)return {};TensorReader reader;std::vector<TensorAction> h,l;for(const auto&e:coherent)for(const auto&part:linear_summands(e))h.push_back(reader.read(part));for(const auto&e:channels)l.push_back(reader.read(e));std::vector<std::vector<Index>> supports;for(const auto&a:h)supports.push_back(a.axes);for(const auto&a:l)supports.push_back(a.axes);auto groups=support_components(supports);if(groups.size()<2)return {};std::vector<IndependentTerms> result;
    for(Index k=0;k<groups.size();++k){IndependentTerms part;part.axes=groups[k];part.space=axes_space(leaves,part.axes);auto contains=[&](const TensorAction&a){return a.axes.empty()?k==0:std::includes(part.axes.begin(),part.axes.end(),a.axes.begin(),a.axes.end());};for(const auto&a:h)if(contains(a))part.coherent.push_back(on_axes(a,part.space,part.axes));for(Index i=0;i<l.size();++i)if(contains(l[i])){part.channel_ids.push_back(i);part.channels.push_back(on_axes(l[i],part.space,part.axes));}result.push_back(std::move(part));}return result;
}

// Exact local symbolic loss cancellation. The structural key includes physical
// endpoints and full noncommuting factors, and equality follows every hash/key
// shortcut. It never combines different output channels as amplitudes.
std::optional<ExactOperatorModes> LindbladAnalysis::exact_drift_terms() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);if(drift_read_)return drift_;drift_read_=true;
    AnalysisTimer timer{mutex_,counters_,"exact_local_proof_ns"};
    try {
        ProofBudget budget;budget.entries=coordinate_capacity/4;
        ExactOperatorModes result;
        for(const auto&term:groups[0]){
            auto modes=exact_scalar_modes(term.coefficient,budget);if(!modes)return {};
            for(const auto&[w,z]:*modes)if(z)result[w].push_back({ExactComplex(std::complex<double>(0,-1))*z,term.action});
        }
        std::vector<Expr> actions;
        auto action_id=[&](const Expr&e){for(Index i=0;i<actions.size();++i)if(same_expression(actions[i],e))return i;actions.push_back(e);return actions.size()-1;};
        using LossKey=std::tuple<Rational,Index,Index>;
        std::map<LossKey,ExactComplex> loss;
        for(Index channel=1;channel<groups.size();++channel){
            struct ModeAction{Rational frequency;ExactComplex coefficient;Index action;};std::vector<ModeAction> terms;
            for(const auto&term:groups[channel]){auto modes=exact_scalar_modes(term.coefficient,budget);if(!modes)return {};Index id=action_id(term.action);for(const auto&[w,z]:*modes)if(z)terms.push_back({w,z,id});}
            if(terms.size()&&terms.size()>8192/terms.size())return {};
            for(const auto&left:terms)for(const auto&right:terms){budget.spend(1+(left.coefficient.bit_size()+right.coefficient.bit_size())/64);LossKey key{left.frequency-right.frequency,right.action,left.action};ExactComplex coefficient=right.coefficient.conjugate()*left.coefficient*ExactComplex(Rational(-1,2));auto found=loss.find(key);if(found!=loss.end())coefficient+=found->second;budget.coefficient(coefficient.bit_size());if(coefficient)loss[key]=std::move(coefficient);else if(found!=loss.end())loss.erase(found);}
            budget.storage(loss.size());
        }
        for(const auto&[key,z]:loss){const auto&[w,right,left]=key;auto action=binary_expression("compose",adjoint_expression(actions[right]),actions[left]);result[w].push_back({z,action});}
        for(auto it=result.begin();it!=result.end();)if(it->second.empty())it=result.erase(it);else ++it;
        drift_=std::move(result);return drift_;
    }catch(const Unproved&){return {};}catch(const UnsupportedScalar&){return {};}
}
} // namespace hb::structure
