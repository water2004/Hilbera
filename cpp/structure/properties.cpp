#include "structure/properties.hpp"
#include "structure/scalar_proof.hpp"
#include <atomic>
#include <cmath>
#include <limits>

namespace hb::structure {
using namespace algebra;
namespace {
using E=PropertyEvidence;
bool same(const Expr& a,const Expr& b,std::size_t& work,std::size_t depth=0) {
    if(a==b)return true;
    // Channel identity survives rounded transfers, so it cannot certify exact
    // adjoint equality. Shared leaves and identical DAG coefficients can.
    if(!work || depth>=256 || a->source!=b->source || a->target!=b->target ||
       a->operation!=b->operation || a->leaf!=b->leaf || a->value!=b->value ||
       a->integer!=b->integer || a->indices!=b->indices || a->frequency!=b->frequency ||
       a->children.size()!=b->children.size())return false;
    --work;
    for(std::size_t i=0;i<a->children.size();++i)if(!same(a->children[i],b->children[i],work,depth+1))return false;
    return true;
}
bool dual(const Expr& a,const Expr& b,std::size_t& work) {
    if(!work)return false;--work;
    if(a->operation=="dag")return same(a->children[0],b,work);
    if(b->operation=="dag")return same(a,b->children[0],work);
    if(a->operation=="compose" && b->operation=="compose")
        return dual(a->children[0],b->children[1],work) && dual(a->children[1],b->children[0],work);
    if(a->operation==b->operation && (a->operation=="lift" || a->operation=="tensor" || a->operation=="sum") &&
       a->source==b->target && a->target==b->source && a->indices==b->indices && a->children.size()==b->children.size()) {
        for(std::size_t i=0;i<a->children.size();++i)if(!dual(a->children[i],b->children[i],work))return false;
        return true;
    }
    return same(a,b,work) && expression_properties(a).hermitian==E::proved;
}
bool dual(const Expr& a,const Expr& b){std::size_t work=4096;return dual(a,b,work);}
E normalized_congruence(const Expr& action,const Expr& state) {
    const auto normalized=expression_properties(state).normalized;
    if(normalized==E::unknown || state->open() || !state->endomorphism())return E::unknown;
    try {
        // A local isometry may extend over existing spectators. It cannot
        // certify the trace of a state expanded onto newly invented ones.
        const auto bound=place(action,state->target);
        return conjunction(normalized,expression_properties(bound).isometry);
    } catch(const AlgebraError&) {return E::unknown;}
}
bool factors(const Expr& node,std::vector<Expr>& output,std::size_t& work,bool root=false,std::size_t depth=0) {
    if(!work || depth>=256)return false;--work;
    if(node->operation=="compose" && (root || !expression_properties(node).density)) {
        return factors(node->children[0],output,work,false,depth+1) && factors(node->children[1],output,work,false,depth+1);
    } else output.push_back(node);
    return true;
}
MathematicalProperties congruence(const Expr& node) {
    MathematicalProperties p;
    const auto& left=node->children[0];const auto& right=node->children[1];
    if(dual(left,right)) {
        p.hermitian=p.positive=E::proved;p.projection=expression_properties(left).isometry;
        if(left->source.is_unit())p.normalized=expression_properties(left).normalized;
        return p;
    }
    if(left->operation=="compose" && dual(left->children[0],right)) {
        const auto middle=expression_properties(left->children[1]);
        p.hermitian=middle.hermitian;p.positive=middle.positive;p.density=middle.density;
        p.normalized=normalized_congruence(left->children[0],left->children[1]);
        return p;
    }
    std::vector<Expr> terms;std::size_t work=4096;
    if(!factors(node,terms,work,true))return p;
    std::size_t first=0,last=terms.size();
    while(last>first+1 && dual(terms[first],terms[last-1])) {
        ++first;--last;
    }
    if(first==0)return p;
    if(first==last) {
        p.hermitian=p.positive=E::proved;
        if(terms.size()==2) {
            const auto& a=terms[0];
            // AA† is a projection for an isometry; A†A for a coisometry.
            p.projection=expression_properties(a).isometry;
            if(a->source.is_unit())p.normalized=expression_properties(a).normalized;
        }
    } else if(last==first+1) {
        const auto inner=expression_properties(terms[first]);
        p.hermitian=inner.hermitian;p.positive=inner.positive;
        p.density=inner.density && p.positive!=E::unknown;
        p.normalized=inner.normalized;
        auto space=terms[first]->target;
        if(terms[first]->open())p.normalized=E::unknown;
        for(std::size_t i=first;i>0 && p.normalized!=E::unknown;--i)try {
            const auto bound=place(terms[i-1],space);
            p.normalized=conjunction(p.normalized,expression_properties(bound).isometry);
            space=bound->target;
        } catch(const AlgebraError&) {p.normalized=E::unknown;}
    }
    return p;
}
E all(const std::vector<MathematicalProperties>& parts,E MathematicalProperties::*field) {
    E result=E::proved;for(const auto& p:parts)result=conjunction(result,p.*field);return result;
}
MathematicalProperties infer(const Expr& node) {
    MathematicalProperties p=node->facts;
    const auto& op=node->operation;
    const auto& args=node->children;
    if(op=="basis")p.normalized=p.isometry=E::proved;
    else if(op=="identity") {
        p.hermitian=p.positive=p.positive_definite=p.projection=p.isometry=p.unitary=E::proved;
        if(node->source.dim()==1)p.normalized=E::proved;
    } else if(op=="zero" && node->endomorphism())p.hermitian=p.positive=p.projection=E::proved;
    else if(op=="include" || op=="indices")p.isometry=E::proved;
    else if(op=="dag") {
        const auto child=expression_properties(args[0]);
        p.hermitian=child.hermitian;p.positive=child.positive;p.positive_definite=child.positive_definite;
        p.unitary=child.unitary;p.projection=child.projection;
        p.density=child.density;p.normalized=child.normalized;
    } else if(op=="tensor" || op=="sum") {
        std::vector<MathematicalProperties> parts;for(const auto& child:args)parts.push_back(expression_properties(child));
        p.hermitian=all(parts,&MathematicalProperties::hermitian);
        p.positive=all(parts,&MathematicalProperties::positive);
        p.positive_definite=all(parts,&MathematicalProperties::positive_definite);
        p.isometry=all(parts,&MathematicalProperties::isometry);
        p.unitary=all(parts,&MathematicalProperties::unitary);
        p.projection=all(parts,&MathematicalProperties::projection);
        p.density=!parts.empty() && std::all_of(parts.begin(),parts.end(),[](const auto& item){return item.density;});
        if(op=="tensor")p.normalized=all(parts,&MathematicalProperties::normalized);
    } else if(op=="lift") {
        p=merge_properties(p,expression_properties(args[0]));
        // Identity spectators multiply a density's trace, but preserve vector
        // norms/isometries. A local density is not a state on the larger system.
        if(node->endomorphism() && node->source!=args[0]->source){p.normalized=E::unknown;p.density=false;}
    } else if(op=="add") {
        const auto a=expression_properties(args[0]),b=expression_properties(args[1]);
        p.hermitian=conjunction(a.hermitian,b.hermitian);
        p.positive=conjunction(a.positive,b.positive);
        p.positive_definite=std::max(conjunction(a.positive_definite,b.positive),conjunction(b.positive_definite,a.positive));
        p.density=(a.density||b.density) && p.positive!=E::unknown;
        if(dual(args[0],args[1]))p.hermitian=E::proved;
    } else if(op=="scale") {
        const auto child=expression_properties(args[1]);
        // A computed scalar deliberately has no exact coefficient certificate.
        // Do not enter an exception-driven rational proof for every newly
        // normalized product. This preserves the same unknown conclusion;
        // numerical validation is attached by the operation that checked it.
        if(args[0]->operation!="numeric_scalar")try {
            const auto coefficient=exact_constant(args[0]);
            if(!coefficient.imag) {
                p.hermitian=child.hermitian;
                if(coefficient.real>=Rational{})p.positive=child.positive;
                if(coefficient.real>Rational{})p.positive_definite=child.positive_definite;
                if(!coefficient && node->endomorphism())p.hermitian=p.positive=p.projection=E::proved;
            }
            if(coefficient==ExactComplex(1))p=merge_properties(p,child);
            if(coefficient*coefficient.conjugate()==ExactComplex(1)) {
                p.isometry=child.isometry;p.unitary=child.unitary;
                if(node->source.is_unit() || node->target.is_unit())p.normalized=child.normalized;
            }
        } catch(const Unproved&) { if(scalar_is_real(args[0]))p.hermitian=child.hermitian; }
        p.density=child.density && p.positive!=E::unknown;
    } else if(op=="compose") {
        p=merge_properties(p,congruence(node));
        const auto a=expression_properties(args[0]),b=expression_properties(args[1]);
        if(!node->open() && args[0]->source==args[1]->target) {
            p.isometry=std::max(p.isometry,conjunction(a.isometry,b.isometry));
            p.unitary=std::max(p.unitary,conjunction(a.unitary,b.unitary));
            if(node->source.is_unit())p.normalized=std::max(p.normalized,conjunction(a.isometry,b.normalized));
        }
    } else if(op=="power") {
        const auto child=expression_properties(args[0]);
        if(node->integer==0) {
            p.hermitian=p.positive=p.positive_definite=p.isometry=p.unitary=p.projection=E::proved;
            if(!node->open() && node->source.dim()==1)p.normalized=E::proved;
        } else {
            p.hermitian=child.hermitian;p.unitary=child.unitary;p.isometry=child.isometry;
            p.projection=child.projection;p.positive=child.positive;p.positive_definite=child.positive_definite;
            if((node->integer%2)==0)p.positive=std::max(p.positive,child.hermitian);
            if(node->integer==1)p.normalized=child.normalized;
            p.density=child.density && p.positive!=E::unknown;
        }
    } else if(op=="array" && node->endomorphism()) {
        const auto data=std::dynamic_pointer_cast<const DenseLeaf>(node->leaf);
        if(data && data->values.size()<=65536) {
            const auto n=node->source.numeric_dim();bool hermitian=true,diagonal=true,nonnegative=true,positive=true;
            for(std::size_t col=0;col<n;++col)for(std::size_t row=0;row<n;++row) {
                const auto value=data->values[row+col*n];
                if(!std::isfinite(value.real()) || !std::isfinite(value.imag()) || value!=std::conj(data->values[col+row*n]))hermitian=false;
                if(row!=col && value!=ScalarValue{})diagonal=false;
                if(row==col){nonnegative=nonnegative&&value.imag()==0&&value.real()>=0;positive=positive&&value.imag()==0&&value.real()>0;}
            }
            if(hermitian)p.hermitian=E::proved;
            if(hermitian&&diagonal&&nonnegative)p.positive=E::proved;
            if(hermitian&&diagonal&&positive)p.positive_definite=E::proved;
        }
    }
    return property_implications(merge_properties(p,node->facts));
}
}
MathematicalProperties expression_properties(const Expr& expression) {
    if(!expression)return {};
    auto known=expression->property_proof.bits.load(std::memory_order_acquire);
    if(known)return properties_from_bits(known);
    const auto result=infer(expression);
    expression->property_proof.bits.store(property_bits(result),std::memory_order_release);
    return result;
}
MapProperties map_properties(const MapPtr& map) {
    MapProperties result;
    const auto known=map->property_proof.bits.load(std::memory_order_acquire);
    if(known) {
        result.completely_positive=E(known&3);
        result.trace_preserving=E((known>>2)&3);
        result.trace_nonincreasing=E((known>>4)&3);
        return result;
    }
    const auto& kind=map->kind;
    if(kind=="identity")result.completely_positive=result.trace_preserving=result.trace_nonincreasing=E::proved;
    else if(kind=="bilateral") {
        try {
            ProofBudget budget;
            if(equal_expression(map->amplitudes[0],map->amplitudes[1],budget)) {
                result.completely_positive=E::proved;
                const auto p=expression_properties(map->amplitudes[0]);
                result.trace_preserving=p.isometry;
                result.trace_nonincreasing=std::max(p.isometry,p.projection);
            }
        }catch(const Unproved&){}
    } else if(kind=="kraus" || kind=="instrument") {
        result.completely_positive=E::proved;
        const auto& amplitudes=kind=="kraus" ? map->amplitudes : map->instrument->groups.at(map->outcome);
        if(amplitudes.size()==1) {
            const auto p=expression_properties(amplitudes[0]);
            result.trace_preserving=p.isometry;
            result.trace_nonincreasing=std::max(p.isometry,p.projection);
        }
    } else if(kind=="compose" || kind=="add") {
        const auto a=map_properties(map->children[0]),b=map_properties(map->children[1]);
        result.completely_positive=conjunction(a.completely_positive,b.completely_positive);
        if(kind=="compose") {
            result.trace_preserving=conjunction(a.trace_preserving,b.trace_preserving);
            result.trace_nonincreasing=conjunction(a.trace_nonincreasing,b.trace_nonincreasing);
        }
    } else if(kind=="scale") {
        const auto a=map_properties(map->children[0]);const auto c=map->coefficient;
        if(c.imag()==0 && c.real()>=0) {
            result.completely_positive=a.completely_positive;
            if(c.real()<=1)result.trace_nonincreasing=a.trace_nonincreasing;
            if(c.real()==1)result.trace_preserving=a.trace_preserving;
        }
    } else if(kind=="local") {
        result=map_properties(map->children[0]);
        // A true tensor extension preserves TP. Zero extension in a sum does
        // not act as identity on the unused sectors.
        if(map->spectator.is_empty() || tensor_product({map->local_source,map->spectator})!=map->source)
            result.trace_preserving=E::unknown;
    } else if(kind=="evolution") {
        E hermitian=E::proved;
        for(const auto& term:map->interval->model->coherent)
            hermitian=conjunction(hermitian,expression_properties(term).hermitian);
        result.completely_positive=hermitian;
        result.trace_nonincreasing=hermitian;
        if(map->interval->no_jump.empty())result.trace_preserving=hermitian;
    }
    const auto bits=(1u<<31)|unsigned(result.completely_positive)|
        (unsigned(result.trace_preserving)<<2)|(unsigned(result.trace_nonincreasing)<<4);
    map->property_proof.bits.store(bits,std::memory_order_release);
    return result;
}
Expr resolve_state_expression(const Expr& original) {
    if(!original->open() || !expression_properties(original).density)return original;
    try {
        // The physical state already supplies its ambient system. Re-prove
        // properties after placement, because a zero/spectator extension can
        // change isometry, trace and physical state role.
        return with_scope(resolve_ambient(original));
    } catch(const AlgebraError&) {return original;}
}
Expr declare_density(const Expr& original) {
    const auto expression=resolve_ambient(original);
    if(!expression->endomorphism())throw AlgebraError("a density requires an endomorphism on one declared space");
    if(expression->scalar())return expression;
    // State execution already records the physical role on the final root.
    // Asking only for that role must not prove unrelated spectral/isometry
    // facts (or inspect a computed normalization coefficient) again.
    if(expression->facts.density)return with_scope(expression);
    const auto known=expression_properties(expression);
    if(known.density)return with_scope(expression);
    MathematicalProperties p;p.density=true;
    if(known.positive==E::unknown)p.positive=p.hermitian=E::declared;
    return with_properties(with_scope(expression),p);
}
Expr joint_states(const std::vector<Expr>& states) {
    if(states.empty())throw std::invalid_argument("joint requires at least one quantum state");
    const auto kind=states.front()->linear_kind();
    if(kind==3)throw std::invalid_argument("joint requires kets, bras, or density operators");
    for(const auto& state:states) {
        if(state->open())throw AlgebraError("joint requires states with complete physical spaces");
        if(state->linear_kind()!=kind || (kind==0 && (!state->endomorphism() || !expression_properties(state).density)))
            throw std::invalid_argument("joint requires only kets, only bras, or only density operators; convert pure states with density()");
    }
    auto result=states[0];
    for(std::size_t i=1;i<states.size();++i)result=tensor_expression(result,states[i]);
    return with_scope(result);
}
Expr evaluated_properties(const Expr& result,const Expr& original) {
    if(result==original)return result;
    return with_properties(result,expression_properties(original));
}
Expr map_result_properties(const Expr& result,const MapPtr& map,const Expr& input) {
    const auto m=map_properties(map);const auto p=expression_properties(input);
    MathematicalProperties output;
    output.positive=conjunction(m.completely_positive,p.positive);
    output.hermitian=conjunction(m.completely_positive,p.hermitian);
    output.normalized=conjunction(m.trace_preserving,p.normalized);
    output.density=p.density && output.positive!=E::unknown;
    if(output.positive==E::unknown && output.hermitian==E::unknown && output.normalized==E::unknown)return result;
    return with_properties(result,output);
}
} // namespace hb::structure
