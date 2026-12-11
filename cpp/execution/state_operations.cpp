#include "execution/operations.hpp"
#include "execution/products.hpp"
#include "structure/properties.hpp"
#include "structure/relations.hpp"
#include <cmath>
#include <limits>
#include <unordered_map>

namespace hb::execution {
using namespace algebra;
namespace {
using E=PropertyEvidence;
struct Polar { double logarithm=0;Complex phase=1.;bool zero=false; };
Polar scalar_scale(Context& context,const Expr& expr) {
    const auto& op=expr->operation;
    if(op=="mul" || op=="scale" || op=="div") {
        auto a=scalar_scale(context,expr->children[0]),b=scalar_scale(context,expr->children[1]);
        if(op=="div") {
            if(b.zero)throw std::invalid_argument("normalization coefficient divides by zero");
            a.logarithm-=b.logarithm;a.phase/=b.phase;
        } else {a.logarithm+=b.logarithm;a.phase*=b.phase;a.zero=a.zero||b.zero;}
        return a;
    }
    if(op=="reciprocal") {
        auto a=scalar_scale(context,expr->children[0]);
        if(a.zero)throw std::invalid_argument("normalization coefficient divides by zero");
        return {-a.logarithm,1./a.phase,false};
    }
    if(op=="neg" || op=="conj" || op=="dag") {
        auto a=scalar_scale(context,expr->children[0]);
        a.phase=op=="neg" ? -a.phase : std::conj(a.phase);return a;
    }
    const auto value=context.scalar(expr);const auto magnitude=std::abs(value);
    if(!std::isfinite(magnitude))throw std::invalid_argument("state coefficient must be finite");
    if(magnitude==0)return {0,0,true};
    return {std::log(magnitude),value/magnitude,false};
}
Resident divided(Runtime& runtime,const Resident& value,double divisor) {
    const double maximum=runtime.fp32 ? std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
    if(divisor<1/maximum) {
        const double step=1/std::sqrt(divisor);
        return scaled(runtime,scaled(runtime,value,step),step);
    }
    return scaled(runtime,value,1/divisor);
}
struct Balanced { Expr expression;double logarithm=0;bool zero=false; };
Balanced balance_leaf(Context& context,const Expr& part) {
    auto value=context.resident(part);auto& runtime=*context.runtime;
    const double maximum=runtime.max_abs(value.values);
    if(!std::isfinite(maximum))throw std::invalid_argument("state entries must be finite");
    if(maximum==0)return {context.transfer(part),0,true};
    value=divided(runtime,value,maximum);
    const double length=std::sqrt(std::max(0.,inner(runtime,value,value).real()));
    if(!std::isfinite(length) || length==0)throw std::invalid_argument("state norm cannot be represented");
    value=divided(runtime,value,length);
    const bool vector=part->source.is_unit() || part->target.is_unit();
    auto result=context.buffer(value,part->source,part->target,false,false,storage_info(part).single_history,
                               value.compact() ? CoordinateRelationPtr{} : structure::expression_support(part));
    const auto original=structure::expression_properties(part);
    MathematicalProperties properties;
    properties.hermitian=original.hermitian;properties.positive=original.positive;
    properties.density=original.density;
    properties.positive_definite=original.positive_definite;
    if(vector)properties.normalized=E::validated;
    result=with_properties(result,properties);
    return {std::move(result),std::log(maximum)+std::log(length),false};
}
Balanced balance(Context& context,const Expr& expression) {
    auto view=product_terms(expression);
    if(!view)return balance_leaf(context,expression);
    std::unordered_map<std::uint64_t,Balanced> local;
    std::vector<ProductTerm> rows;std::vector<Polar> scales;
    double largest=-std::numeric_limits<double>::infinity();
    for(const auto& term:view->terms) {
        auto scale=scalar_scale(context,term.coefficient);std::vector<Expr> parts;
        for(const auto& part:term.parts) {
            auto found=local.find(part->id);
            if(found==local.end())found=local.emplace(part->id,balance_leaf(context,part)).first;
            scale.logarithm+=found->second.logarithm;scale.zero=scale.zero||found->second.zero;
            parts.push_back(found->second.expression);
        }
        if(!scale.zero)largest=std::max(largest,scale.logarithm);
        scales.push_back(scale);rows.push_back({{},std::move(parts)});
    }
    if(!std::isfinite(largest))return {expression,0,true};
    for(std::size_t i=0;i<rows.size();++i)
        rows[i].coefficient=numeric_scalar(scales[i].zero ? Complex{} : scales[i].phase*std::exp(scales[i].logarithm-largest));
    auto output=product_expression({view->source,view->target,view->groups,std::move(rows)});
    // Positive scaling of the whole expression preserves positivity, including
    // a congruence whose individual product-sum terms are not themselves PSD.
    MathematicalProperties p;const auto old=structure::expression_properties(expression);
    p.hermitian=old.hermitian;p.positive=old.positive;p.positive_definite=old.positive_definite;
    p.density=old.density;
    return {with_properties(output,p),largest,false};
}
Complex weight(Context& context,const Expr& expression,bool pure) {
    if(auto view=product_terms(expression))
        return pure ? inner_products(context,*view,*view,true) : trace_products(context,*view);
    const auto resident=context.resident(expression);
    return pure ? inner(*context.runtime,resident,resident) : trace(*context.runtime,resident);
}
double positive_weight(Context& context,const Expr& expression,bool pure) {
    const auto value=weight(context,expression,pure);
    const auto tolerance=operation_tolerance(context,expression->target,storage_info(expression).single_history);
    if(!std::isfinite(value.real()) || !std::isfinite(value.imag()) ||
       std::abs(value.imag())>tolerance*std::abs(value.real()) || value.real()<=0)
        throw std::invalid_argument(pure ? "cannot normalize a zero or nonfinite norm" : "density normalization requires a finite positive real trace");
    return value.real();
}
}
double norm_expression(Context& context,const Expr& original) {
    auto expression=resolve_ambient(original);
    if(expression->linear_kind()!=1 && expression->linear_kind()!=2)
        throw std::invalid_argument("norm is the Hilbert norm of a Ket or Bra");
    ContextTransaction transaction(context,expression);
    if(expression->linear_kind()==2)expression=adjoint_expression(expression);
    const auto balanced=balance(context,expression);
    if(balanced.zero)return 0;
    const auto square=weight(context,balanced.expression,true);
    if(!std::isfinite(square.real()) || !std::isfinite(square.imag()) || square.real()<0)
        throw std::invalid_argument("state norm is nonfinite or numerically unresolved");
    if(square.real()==0)return 0;
    const double logarithm=balanced.logarithm+.5*std::log(square.real());
    if(logarithm>std::log(std::numeric_limits<double>::max()))throw std::overflow_error("state norm exceeds floating point range");
    return std::exp(logarithm);
}
Expr normalize_expression(Context& context,const Expr& original) {
    auto expression=resolve_ambient(original);
    const auto kind=expression->linear_kind();const bool bra=kind==2,pure=kind==1||bra;
    if(!pure && (kind!=0 || !expression->endomorphism() || !structure::expression_properties(expression).density))
        throw std::invalid_argument("normalize requires a Ket, Bra, or declared density operator");
    ContextTransaction transaction(context,expression);
    if(bra)expression=adjoint_expression(expression);
    const auto balanced=balance(context,expression);
    if(balanced.zero)throw std::invalid_argument("cannot normalize a zero state");
    const double total=positive_weight(context,balanced.expression,pure);
    auto result=factor_normalized(context,balanced.expression,total,pure);
    if(!result) {
        const auto data=divided(*context.runtime,context.resident(balanced.expression),pure ? std::sqrt(total) : total);
        result=context.buffer(data,expression->source,expression->target,false,false,storage_info(expression).single_history,
                              data.compact() ? CoordinateRelationPtr{} : structure::expression_support(expression));
    }
    const auto source_properties=structure::expression_properties(expression);
    const bool positive=!pure && established(source_properties.positive);
    validate_expression(context,result,pure,positive);
    MathematicalProperties properties;
    properties.normalized=E::validated;
    if(!pure) {
        properties.density=true;
        properties.positive=std::max(E::validated,source_properties.positive);
        properties.hermitian=properties.positive;
    } else properties.isometry=E::validated;
    result=with_properties(result,properties);
    remember_valid_state(context,result,pure);
    return bra ? dagger_expression(result) : result;
}
} // namespace hb::execution
