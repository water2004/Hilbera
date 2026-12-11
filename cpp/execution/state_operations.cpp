#include "execution/operations.hpp"
#include "execution/products.hpp"
#include "execution/contractions.hpp"
#include "structure/properties.hpp"
#include "structure/sparse.hpp"
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace hb::execution {
using namespace algebra;
namespace {
using E=PropertyEvidence;
struct Polar { double logarithm=0;Complex phase=1.;bool zero=false; };
struct Balanced { Expr expression;double logarithm=0;bool zero=false;std::optional<Complex> weight;double error=0; };
bool finite(Complex value) {return std::isfinite(value.real())&&std::isfinite(value.imag());}

// Only the positive magnitude is removed. In particular, a negative or complex
// density declaration must retain its sign/phase for physical validation.
Expr scaled_properties(const Expr& result,const Expr& original) {
    MathematicalProperties p;const auto old=structure::expression_properties(original);
    p.hermitian=old.hermitian;p.positive=old.positive;p.positive_definite=old.positive_definite;
    p.density=old.density;
    return with_properties(result,p);
}
double logarithm(const Rational& value) {
    auto numerator=value.numerator();if(numerator<0)numerator=-numerator;
    const auto n=integer_bits(numerator),d=integer_bits(value.denominator());
    const auto ns=n>53?n-53:0,ds=d>53?d-53:0;
    const double a=(numerator>>ns).convert_to<double>();
    const double b=(value.denominator()>>ds).convert_to<double>();
    return std::log(a/b)+(static_cast<double>(ns)-static_cast<double>(ds))*std::log(2.);
}
Polar polar(Complex value) {
    if(!finite(value))throw std::invalid_argument("state coefficient must be finite");
    const double maximum=std::max(std::abs(value.real()),std::abs(value.imag()));
    if(maximum==0)return {0,0,true};
    const auto unit=value/maximum;const double magnitude=std::abs(unit);
    return {std::log(maximum)+std::log(magnitude),unit/magnitude,false};
}
Polar polar(const ExactComplex& value) {
    const auto re=value.real<Rational{}?-value.real:value.real;
    const auto im=value.imag<Rational{}?-value.imag:value.imag;
    const auto maximum=std::max(re,im);
    if(!maximum)return {0,0,true};
    const Complex unit{(value.real/maximum).real64(),(value.imag/maximum).real64()};
    const double magnitude=std::abs(unit);
    return {logarithm(maximum)+std::log(magnitude),unit/magnitude,false};
}
Resident divided(Runtime& runtime,const Resident& value,double divisor) {
    const double maximum=runtime.fp32 ? std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
    if(divisor<1/maximum) {
        const double step=1/std::sqrt(divisor);
        return scaled(runtime,scaled(runtime,value,step),step);
    }
    return scaled(runtime,value,1/divisor);
}

class StateBalance {
    Context& context_;
    std::unordered_map<std::uint64_t,Polar> scalars_;
    std::unordered_map<std::uint64_t,Balanced> expressions_;
    std::unordered_map<std::uint64_t,Balanced> scalar_parts_;
    Polar scalar(const Expr& expr) {
        if(auto found=scalars_.find(expr->id);found!=scalars_.end())return found->second;
        const auto& op=expr->operation;Polar result;
        if(op=="mul" || op=="scale" || op=="div") {
            auto a=scalar(expr->children[0]),b=scalar(expr->children[1]);
            if(op=="div") {
                if(b.zero)throw std::invalid_argument("normalization coefficient divides by zero");
                a.logarithm-=b.logarithm;a.phase/=b.phase;
            } else {a.logarithm+=b.logarithm;a.phase*=b.phase;a.zero=a.zero||b.zero;}
            result=a;
        } else if(op=="reciprocal") {
            auto a=scalar(expr->children[0]);
            if(a.zero)throw std::invalid_argument("normalization coefficient divides by zero");
            result={-a.logarithm,1./a.phase,false};
        } else if(op=="neg" || op=="conj" || op=="dag") {
            result=scalar(expr->children[0]);
            result.phase=op=="neg" ? -result.phase : std::conj(result.phase);
        } else if(op=="add") {
            // Coefficients merged by ProductReader can cancel outside the
            // floating exponent range. Reuse its exact scalar proof first.
            try {result=polar(structure::exact_constant(expr));}
            catch(const Unproved&) {
                auto a=scalar(expr->children[0]),b=scalar(expr->children[1]);
                if(a.zero)result=b;
                else if(b.zero)result=a;
                else {
                    const double largest=std::max(a.logarithm,b.logarithm);
                    result=polar(a.phase*std::exp(a.logarithm-largest)+b.phase*std::exp(b.logarithm-largest));
                    result.logarithm+=largest;
                }
            }
        } else result=polar(context_.scalar(expr));
        scalars_.emplace(expr->id,result);return result;
    }
    Balanced scalar_part(const Expr& expression) {
        if(auto found=scalar_parts_.find(expression->id);found!=scalar_parts_.end())return found->second;
        const auto& op=expression->operation;const auto& args=expression->children;
        Balanced result{expression};
        if(op=="scale") {
            auto coefficient=scalar(args[0]);result=scalar_part(args[1]);
            if(coefficient.zero || coefficient.phase!=Complex{1})
                result.expression=scale_expression(result.expression,numeric_scalar(coefficient.zero?Complex{}:coefficient.phase));
            result.logarithm+=coefficient.logarithm;result.zero=result.zero||coefficient.zero;
        } else if(op=="dag") {
            result=scalar_part(args[0]);
            result.expression=result.expression==args[0] ? expression : adjoint_expression(result.expression);
        } else if(op=="compose" || op=="tensor" || op=="add") {
            auto a=scalar_part(args[0]),b=scalar_part(args[1]);
            if(op=="add") {
                const double largest=a.zero ? b.logarithm : b.zero ? a.logarithm : std::max(a.logarithm,b.logarithm);
                if(a.logarithm!=largest || a.zero)a.expression=scale_expression(a.expression,numeric_scalar(a.zero?Complex{}:std::exp(a.logarithm-largest)));
                if(b.logarithm!=largest || b.zero)b.expression=scale_expression(b.expression,numeric_scalar(b.zero?Complex{}:std::exp(b.logarithm-largest)));
                result.logarithm=largest;result.zero=a.zero&&b.zero;
            } else {result.logarithm=a.logarithm+b.logarithm;result.zero=a.zero||b.zero;}
            if(a.expression!=args[0] || b.expression!=args[1])
                result.expression=make_expression(op,{a.expression,b.expression},expression->source,expression->target,expression->scoped);
        }
        if(result.expression!=expression)result.expression=scaled_properties(result.expression,expression);
        scalar_parts_.emplace(expression->id,result);return result;
    }
    Balanced resident(const Expr& original,Resident value,double offset=0,
                      std::optional<double> known_maximum={}) {
        auto& runtime=*context_.runtime;
        double maximum=known_maximum.value_or(-1.);
        if(maximum<0)maximum=runtime.max_abs(value.values);
        if(!std::isfinite(maximum)) {
            // Finite complex components may have an unrepresentable modulus.
            // Halving once makes that modulus finite; infinities/NaNs remain
            // nonfinite. No host download or Runtime-specific kernel is needed.
            value=scaled(runtime,value,.5);maximum=runtime.max_abs(value.values);offset+=std::log(2.);
            if(!std::isfinite(maximum))throw std::invalid_argument("state entries must be finite");
        }
        if(maximum==0)return {context_.buffer(value,original->source,original->target,false,false,
            storage_info(original).single_history,structure::expression_support(original)),0,true};
        value=divided(runtime,value,maximum);
        const double length=std::sqrt(std::max(0.,inner(runtime,value,value).real()));
        if(!std::isfinite(length) || length==0)throw std::invalid_argument("state norm cannot be represented");
        value=divided(runtime,value,length);
        auto result=context_.buffer(value,original->source,original->target,false,false,
                                   storage_info(original).single_history,
                                   value.compact() ? CoordinateRelationPtr{} : structure::expression_support(original));
        result=scaled_properties(result,original);
        if(original->source.is_unit() || original->target.is_unit()) {
            MathematicalProperties properties;properties.normalized=E::validated;
            result=with_properties(result,properties);
        }
        return {std::move(result),offset+std::log(maximum)+std::log(length),false};
    }
    Balanced leaf(const Expr& expression) {
        const auto value=context_.resident(expression);
        if(context_.runtime->fp32 && !expression->has_resident) {
            const double maximum=context_.runtime->max_abs(value.values);
            // A host declaration may lie outside the selected storage range.
            // Scale its existing exact coordinates before the precision cast,
            // rather than normalize a zero/infinite rounded import.
            if(!std::isfinite(maximum) || maximum<std::numeric_limits<float>::min() ||
               maximum>std::numeric_limits<float>::max()/2)
                if(auto recovered=exact(expression))return *recovered;
        }
        return resident(expression,value);
    }
    std::optional<Balanced> exact(const Expr& original) {
        ProofBudget budget;
        auto entries=structure::exact_coordinates(original,budget);if(!entries)return {};
        Rational maximum;
        for(const auto& [coordinate,value]:*entries) {
            const auto re=value.real<Rational{}?-value.real:value.real;
            const auto im=value.imag<Rational{}?-value.imag:value.imag;
            maximum=std::max(maximum,std::max(re,im));
        }
        const auto rows=original->target.numeric_dim(),cols=original->source.numeric_dim();
        checked_area(rows,cols);
        std::vector<Index> positions;std::vector<Complex> numbers;
        std::vector<Coordinate> proof;
        for(const auto& [coordinate,value]:*entries) {
            positions.push_back(coordinate.first+rows*coordinate.second);
            numbers.push_back({(value.real/maximum).real64(),(value.imag/maximum).real64()});
            proof.push_back(coordinate);
        }
        auto values=retained(*context_.runtime,context_.runtime->upload(numbers.size(),1,numbers.data()),std::move(positions),rows,cols);
        auto result=resident(original,std::move(values),maximum ? logarithm(maximum) : 0);
        // The existing exact reader, not a floating comparison, removed these
        // coordinates. Keep its stronger support when recovering cancellation.
        auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(result.expression->leaf);
        if(leaf)result.expression=scaled_properties(context_.buffer(leaf->data,original->source,original->target,
            false,false,storage_info(original).single_history,std::make_shared<const CoordinateRelation>(std::move(proof))),original);
        return result;
    }
    Balanced visit(const Expr& expression) {
        const auto& op=expression->operation;const auto& args=expression->children;
        if(op=="scale") {
            const auto coefficient=scalar(args[0]);auto result=read(args[1]);
            result.expression=scaled_properties(scale_expression(result.expression,numeric_scalar(coefficient.zero?Complex{}:coefficient.phase)),expression);
            result.logarithm+=coefficient.logarithm;result.zero=result.zero||coefficient.zero;return result;
        }
        if(op=="dag") {
            auto result=read(args[0]);result.expression=scaled_properties(adjoint_expression(result.expression),expression);return result;
        }
        if(auto view=product_terms(expression);view&&view->groups.size()>1) {
            std::vector<ProductTerm> rows;std::vector<Polar> scales;
            double largest=-std::numeric_limits<double>::infinity();
            for(const auto& term:view->terms) {
                auto scale=scalar(term.coefficient);std::vector<Expr> parts;
                for(const auto& part:term.parts) {
                    const auto value=part==expression ? leaf(part) : read(part);
                    scale.logarithm+=value.logarithm;scale.zero=scale.zero||value.zero;
                    parts.push_back(value.expression);
                }
                if(!scale.zero)largest=std::max(largest,scale.logarithm);
                scales.push_back(scale);rows.push_back({{},std::move(parts)});
            }
            if(!std::isfinite(largest))return {expression,0,true};
            for(std::size_t i=0;i<rows.size();++i)
                rows[i].coefficient=numeric_scalar(scales[i].zero ? Complex{} : scales[i].phase*std::exp(scales[i].logarithm-largest));
            auto output=product_expression({view->source,view->target,view->groups,std::move(rows)});
            return {scaled_properties(output,expression),largest,false};
        }
        if(auto view=structure::outer_products(expression);view&&view->profitable(true)) {
            // Balance u and v before any squaring. Retain the exact outer
            // relation; forming a local density merely to obtain its scale
            // would destroy the same advantage as forming a joint density.
            std::vector<structure::OuterTerm> rows;std::vector<Polar> scales;
            double largest=-std::numeric_limits<double>::infinity();
            for(const auto& term:view->terms) {
                auto scale=scalar(term.coefficient);
                const auto left=read(term.left),right=read(term.right);
                scale.logarithm+=left.logarithm+right.logarithm;
                scale.zero=scale.zero||left.zero||right.zero;
                if(!scale.zero)largest=std::max(largest,scale.logarithm);
                scales.push_back(scale);rows.push_back({{},left.expression,right.expression});
            }
            if(!std::isfinite(largest))return {expression,0,true};
            for(std::size_t i=0;i<rows.size();++i)
                rows[i].coefficient=numeric_scalar(scales[i].zero?Complex{}:
                    scales[i].phase*std::exp(scales[i].logarithm-largest));
            const auto output=structure::outer_expression({view->source,view->target,std::move(rows)});
            return {scaled_properties(output,expression),largest,false};
        }
        if(op=="compose") {
            // Reuse the ordinary expression's immutable resident cache when
            // its computed values are already safely representable. Rebuilding
            // every local product would discard that existing hot-call reuse.
            if(!expression->has_resident) {
                const auto value=context_.resident(expression);
                const double maximum=context_.runtime->max_abs(value.values);
                const double minimum=context_.runtime->fp32 ? std::numeric_limits<float>::min() : std::numeric_limits<double>::min();
                if(std::isfinite(maximum) && maximum>=minimum)
                    return resident(expression,value,0,maximum);
            }
            // Retain ordinary operator actions (CSR, local sums, and exact
            // supports). Frobenius-balancing them would turn an efficient
            // action into a prepared complete matrix just to normalize a ket.
            const bool outer=args[0]->source.is_unit()&&args[1]->target.is_unit();
            auto a=outer ? read(args[0]) : scalar_part(args[0]);
            auto b=outer || args[1]->source.is_unit() ? read(args[1]) : scalar_part(args[1]);
            auto combined=make_expression(op,{a.expression,b.expression},expression->source,expression->target,expression->scoped);
            auto result=leaf(combined);
            if(result.zero)if(auto recovered=exact(expression))return *recovered;
            result.logarithm+=a.logarithm+b.logarithm;
            result.expression=scaled_properties(result.expression,expression);return result;
        }
        if(op=="add") {
            auto a=read(args[0]),b=read(args[1]);
            const double largest=a.zero ? b.logarithm : b.zero ? a.logarithm : std::max(a.logarithm,b.logarithm);
            auto left=scale_expression(a.expression,numeric_scalar(a.zero?Complex{}:std::exp(a.logarithm-largest)));
            auto right=scale_expression(b.expression,numeric_scalar(b.zero?Complex{}:std::exp(b.logarithm-largest)));
            auto combined=make_expression(op,{left,right},expression->source,expression->target,expression->scoped);
            auto result=leaf(combined);
            if(result.zero || result.logarithm<std::log(64*std::ldexp(1.,context_.runtime->fp32?-23:-52)))
                if(auto recovered=exact(expression))return *recovered;
            result.logarithm+=largest;result.expression=scaled_properties(result.expression,expression);return result;
        }
        return leaf(expression);
    }
public:
    explicit StateBalance(Context& context):context_(context){}
    Balanced read(const Expr& expression) {
        if(auto found=expressions_.find(expression->id);found!=expressions_.end())return found->second;
        auto result=visit(expression);expressions_.emplace(expression->id,result);return result;
    }
    Balanced stable(const Expr& original,bool pure,
                    std::size_t fallback_bytes=std::numeric_limits<std::size_t>::max()) {
        auto result=read(original);if(result.zero)return result;
        const auto view=product_terms(result.expression);
        bool reliable;
        if(pure) {
            if(view) {
                const auto checked=checked_inner_products(context_,*view,*view,true);
                reliable=checked.reliable;result.weight=checked.value;result.error=checked.error;
            } else if(auto checked=checked_outer_inner(context_,result.expression,result.expression,true)) {
                reliable=checked->reliable;result.weight=checked->value;result.error=checked->error;
            } else return result;
        }
        else {
            if(view) {
                const auto checked=checked_trace_products(context_,*view);
                result.weight=checked.value;
                reliable=checked.reliable&&std::abs(checked.value)>std::max(checked.error,64*std::ldexp(1.,context_.runtime->fp32?-23:-52));
            } else if(auto checked=checked_outer_trace(context_,result.expression)) {
                result.weight=checked->value;
                reliable=checked->reliable&&std::abs(checked->value)>checked->error;
            } else return result;
        }
        if(reliable)return result;
        if(auto recovered=exact(original))return *recovered;
        // A poorly conditioned Gram reduction may need complete coordinates.
        // Diagnostics may explicitly bound that fallback: exact recovery above
        // still has its own proof budget, but a large joint array is not an
        // acceptable hidden cost of checking a structured linear solve.
        const BigInt required=result.expression->source.dim()*result.expression->target.dim()
            *(context_.runtime->fp32 ? 8 : 16);
        if(required>fallback_bytes)
            throw std::length_error("structured Frobenius norm is numerically unresolved within the materialization budget");
        // Rebalance the residual before squaring it. A rounded zero has no
        // authority to certify exact cancellation of unrelated resident leaves.
        auto recovered=leaf(result.expression);
        if(recovered.zero)throw std::invalid_argument("state cancellation is numerically unresolved; exact coordinates are unavailable");
        recovered.logarithm+=result.logarithm;return recovered;
    }
};

Complex weight(Context& context,const Expr& expression,bool pure) {
    auto factored=pure?factor_inner(context,expression,expression):factor_trace(context,expression);
    if(factored)return *factored;
    const auto resident=context.resident(expression);
    return pure ? inner(*context.runtime,resident,resident) : trace(*context.runtime,resident);
}
double positive_weight(Context& context,const Expr& expression,bool pure,std::optional<Complex> known={}) {
    const auto value=known?*known:weight(context,expression,pure);
    const auto tolerance=operation_tolerance(context,expression->target,storage_info(expression).single_history);
    if(!finite(value) || std::abs(value.imag())>tolerance*std::abs(value.real()) || value.real()<=0)
        throw std::invalid_argument(pure ? "cannot normalize a zero or nonfinite norm" : "density normalization requires a finite positive real trace");
    return value.real();
}
Expr normalized_value(Context& context,const Expr& expression,bool pure,std::optional<Complex> known={}) {
    const double total=positive_weight(context,expression,pure,known);
    if(auto result=factor_normalized(context,expression,total,pure))return scaled_properties(result,expression);
    const auto data=divided(*context.runtime,context.resident(expression),pure?std::sqrt(total):total);
    return context.buffer(data,expression->source,expression->target,false,false,storage_info(expression).single_history,
                          data.compact()?CoordinateRelationPtr{}:structure::expression_support(expression));
}
} // namespace

void validate_density_factors(Context& context,const Expr& original) {
    ContextTransaction transaction(context,original);
    if(known_valid_density_factors(context,original))return;
    std::unordered_set<std::uint64_t> visited,validated;
    std::vector<Expr> pending{original};
    while(!pending.empty()) {
        const auto node=pending.back();pending.pop_back();
        if(!visited.insert(node->id).second)continue;
        pending.insert(pending.end(),node->children.begin(),node->children.end());
        if(node->operation!="tensor" || !structure::expression_properties(node).density)continue;
        for(const auto& child:node->children) {
            const auto p=structure::expression_properties(child);
            if(!p.density || established(p.positive) || !validated.insert(child->id).second)continue;
            StateBalance balance(context);const auto value=balance.stable(child,false);
            if(value.zero)continue; // A zero PSD input remains a legal zero term.
            auto normalized=normalized_value(context,value.expression,false,value.weight);
            validate_expression(context,normalized,false,false);
        }
    }
    // The expression and all of its numerical leaves are immutable. Retain
    // this successful obligation check only in this Runtime/precision Context;
    // a failure, callback, changed expression or changed precision is not reused.
    remember_valid_density_factors(context,original);
}
double norm_expression(Context& context,const Expr& original) {
    auto expression=resolve_ambient(original);
    if(expression->linear_kind()!=1 && expression->linear_kind()!=2)
        throw std::invalid_argument("norm is the Hilbert norm of a Ket or Bra");
    ContextTransaction transaction(context,expression);
    if(expression->linear_kind()==2)expression=adjoint_expression(expression);
    StateBalance balance(context);const auto balanced=balance.stable(expression,true);
    if(balanced.zero)return 0;
    const auto square=balanced.weight?*balanced.weight:weight(context,balanced.expression,true);
    if(!finite(square) || square.real()<0)throw std::invalid_argument("state norm is nonfinite or numerically unresolved");
    if(square.real()==0)return 0;
    const double logarithm=balanced.logarithm+.5*std::log(square.real());
    if(logarithm>std::log(std::numeric_limits<double>::max()))throw std::overflow_error("state norm exceeds floating point range");
    const double result=std::exp(logarithm);
    if(result==0)throw std::overflow_error("nonzero state norm is below floating point range");
    return result;
}
double log_frobenius_norm(Context& context,const Expr& original,std::size_t fallback_bytes,NormBound bound) {
    const auto expression=resolve_ambient(original);
    ContextTransaction transaction(context,expression);
    // A single exact tensor term has a product norm. Its factors still use
    // complete local contractions, including every outer cross term. Avoid
    // rebuilding a balanced copy of a large immutable spectator DAG merely
    // to multiply that same norm into a new local residual.
    if(auto view=product_terms(expression);view&&view->groups.size()>1&&view->terms.size()==1){
        const auto& row=view->terms.front();Polar coefficient;
        try{coefficient=polar(structure::exact_constant(row.coefficient));}
        catch(const Unproved&){coefficient=polar(context.scalar(row.coefficient));}
        if(coefficient.zero)return -std::numeric_limits<double>::infinity();
        double result=coefficient.logarithm;
        for(const auto& factor:row.parts){
            const auto local=log_frobenius_norm(context,factor,fallback_bytes,bound);
            if(local==-std::numeric_limits<double>::infinity())return local;
            result+=local;
        }
        return result;
    }
    if(auto result=checked_outer_log_norm(context,expression,bound))return *result;
    StateBalance balance(context);const auto balanced=balance.stable(expression,true,fallback_bytes);
    if(balanced.zero)return -std::numeric_limits<double>::infinity();
    const auto square=balanced.weight?*balanced.weight:weight(context,balanced.expression,true);
    const auto epsilon=std::ldexp(1.,context.runtime->fp32 ? -23 : -52);
    if(!finite(square) || square.real()<0 || std::abs(square.imag())>128*epsilon*std::abs(square.real()))
        throw std::runtime_error("structured Frobenius norm is nonfinite or numerically unresolved");
    double magnitude=square.real();
    if(bound==NormBound::upper)magnitude+=balanced.error;
    if(bound==NormBound::lower)magnitude=std::max(0.,magnitude-balanced.error);
    if(magnitude==0)return -std::numeric_limits<double>::infinity();
    const auto result=balanced.logarithm+.5*std::log(magnitude);
    if(!std::isfinite(result))throw std::runtime_error("structured Frobenius norm scale is nonfinite");
    return result;
}
Expr normalize_expression(Context& context,const Expr& original) {
    auto expression=resolve_ambient(original);
    const auto kind=expression->linear_kind();const bool bra=kind==2,pure=kind==1||bra;
    if(!pure && (kind!=0 || !expression->endomorphism() || !structure::expression_properties(expression).density))
        throw std::invalid_argument("normalize requires a Ket, Bra, or declared density operator");
    ContextTransaction transaction(context,expression);
    if(bra)expression=adjoint_expression(expression);
    if(!pure)validate_density_factors(context,expression);
    StateBalance balance(context);const auto balanced=balance.stable(expression,pure);
    if(balanced.zero)throw std::invalid_argument("cannot normalize a zero state");
    auto result=normalized_value(context,balanced.expression,pure,balanced.weight);
    const auto source_properties=structure::expression_properties(expression);
    const bool positive=!pure && established(source_properties.positive);
    validate_expression(context,result,pure,positive);
    MathematicalProperties properties;properties.normalized=E::validated;
    if(!pure) {
        properties.density=true;properties.positive=std::max(E::validated,source_properties.positive);
        properties.hermitian=properties.positive;
    } else properties.isometry=E::validated;
    result=with_properties(result,properties);remember_valid_state(context,result,pure);
    return bra ? dagger_expression(result) : result;
}
} // namespace hb::execution
