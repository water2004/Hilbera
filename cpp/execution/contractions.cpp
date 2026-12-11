#include "execution/contractions.hpp"
#include "execution/products.hpp"
#include "structure/properties.hpp"
#include "runtime/runtime_ops.hpp"
#include "runtime/orthogonalization.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>

namespace hb::execution {
using namespace algebra;
namespace {
bool finite(Complex value){return std::isfinite(value.real())&&std::isfinite(value.imag());}
double dot_epsilon(const Runtime& runtime) {
    // The native CPU Runtime explicitly widens FP32 multiplicands and
    // accumulates dot/trace in double. GEMM has a different storage-precision
    // contract and keeps its own allowance below. No CUDA result is assumed
    // to have this CPU reduction precision.
    return runtime.device<0?std::numeric_limits<double>::epsilon():runtime_ops::storage_epsilon(runtime);
}
// Compensated scalar accumulation supplements the Runtime vector/Gram work.
// It does not attempt to infer cancellation from the rounded result.
class Sum {
    Complex value_{},correction_{};
public:
    double absolute=0,error=0;
    void add(Complex value,double allowance=0) {
        const auto adjusted=value-correction_,next=value_+adjusted;
        correction_=(next-value_)-adjusted;value_=next;
        absolute+=std::abs(value);error+=allowance;
    }
    ContractionResult result(bool same,double epsilon) const {
        const auto allowance=error+32*epsilon*absolute;
        return {value_,allowance,finite(value_)&&std::isfinite(allowance)&&
            (!same || (!absolute&&value_==Complex{}) ||
             (value_.real()>allowance&&std::abs(value_.imag())<=allowance))};
    }
};
class Factors {
    Context& context_;
    std::unordered_map<std::uint64_t,Resident> values_;
    std::map<std::pair<std::uint64_t,std::uint64_t>,ContractionResult> dots_;
    std::unordered_map<std::uint64_t,double> norms_;
public:
    explicit Factors(Context& context):context_(context){}
    const Resident& value(const Expr& expression) {
        auto found=values_.find(expression->id);
        if(found==values_.end())found=values_.emplace(expression->id,context_.resident(expression)).first;
        return found->second;
    }
    double norm(const Expr& expression) {
        auto found=norms_.find(expression->id);
        if(found==norms_.end()) {
            const auto factored=factor_inner(context_,expression,expression);
            const auto square=factored?*factored:inner(*context_.runtime,value(expression),value(expression));
            found=norms_.emplace(expression->id,std::sqrt(std::max(0.,square.real()))).first;
        }
        return found->second;
    }
    ContractionResult dot(const Expr& left,const Expr& right) {
        const auto key=std::make_pair(left->id,right->id);auto found=dots_.find(key);
        if(found!=dots_.end())return found->second;
        Complex result;
        if(auto product=factor_inner(context_,left,right))result=*product;
        else result=inner(*context_.runtime,value(left),value(right));
        const auto dimension=left->target.numeric_dim();
        const auto epsilon=dot_epsilon(*context_.runtime);
        const double allowance=(8.+4.*dimension)*epsilon*norm(left)*norm(right);
        ContractionResult out{result,allowance,finite(result)&&std::isfinite(allowance)};
        dots_.emplace(key,out);dots_.emplace(std::make_pair(right->id,left->id),
            ContractionResult{std::conj(result),allowance,out.reliable});return out;
    }
    // The selected Runtime does the full Gram product. Only its small scalar
    // result is read back. Compact vectors keep the indexed dot path.
    void gram(const std::vector<Expr>& left,const std::vector<Expr>& right) {
        if(left.size()<8||right.size()<8)return;
        const auto rows=left.front()->target.numeric_dim();
        const auto width=context_.runtime->fp32?8u:16u;
        if(rows<32||rows*left.size()*right.size()<32768 ||
           BigInt(rows)*(left.size()+right.size())*width+BigInt(left.size())*right.size()*width>8u*1024*1024)return;
        std::vector<Array> a,b;
        for(const auto& expr:left){const auto& data=value(expr);if(data.compact())return;a.push_back(data.values);}
        for(const auto& expr:right){const auto& data=value(expr);if(data.compact())return;b.push_back(data.values);}
        auto& rt=*context_.runtime;
        auto aa=runtime_ops::join_columns(rt,rows,a),bb=runtime_ops::join_columns(rt,rows,b);
        const auto gram=runtime_ops::product(rt,aa,bb,true,false);
        const auto entries=rt.download(gram);
        const auto epsilon=runtime_ops::storage_epsilon(rt);
        for(std::size_t j=0;j<right.size();++j)for(std::size_t i=0;i<left.size();++i) {
            const auto result=entries[i+left.size()*j];
            const double allowance=(8.+4.*rows)*epsilon*norm(left[i])*norm(right[j]);
            dots_[{left[i]->id,right[j]->id}]={result,allowance,finite(result)&&std::isfinite(allowance)};
        }
    }
};

std::shared_ptr<OuterContraction> orthogonal_contraction(Context& context,
    const structure::OuterView& view) {
    auto& rt=*context.runtime;
    if(!rt.supports_qr()||view.terms.empty())return {};
    const auto m=view.target.numeric_dim(),n=view.source.numeric_dim(),r=view.terms.size();
    const std::size_t ku=std::min(m,r),kv=std::min(n,r),item=rt.fp32?8u:16u;
    // Include packed inputs, economy factors, reconstruction diagnostics and
    // the small core. This is an admission estimate, not a process RSS cap.
    if((BigInt(4)*(m+n)*r+BigInt(4)*r*r+BigInt(ku)*kv)*item>8u*1024*1024)return {};
    struct Vector {Array value;double logarithm,absolute_logarithms;};
    std::unordered_map<std::uint64_t,Vector> vectors;
    auto vector=[&](const Expr& expression)->const Vector* {
        if(auto found=vectors.find(expression->id);found!=vectors.end())return &found->second;
        auto input=context.resident(expression);
        // Existing indexed contractions remain the selected representation
        // for compact vectors; QR never expands a sparse support implicitly.
        if(input.compact())return nullptr;
        const double maximum=rt.max_abs(input.values);
        if(!std::isfinite(maximum)||maximum==0)return nullptr;
        const double limit=rt.fp32?std::numeric_limits<float>::max():std::numeric_limits<double>::max();
        Array scaled;
        if(maximum<1/limit){
            const auto step=1/std::sqrt(maximum);
            scaled=runtime_ops::combination(rt,{input.values},{step});
            rt.linear(scaled,{scaled},{step});
        }else scaled=runtime_ops::combination(rt,{input.values},{1/maximum});
        const double length=std::sqrt(rt.dot(scaled,scaled).real());
        if(!std::isfinite(length)||length==0)return nullptr;
        rt.linear(scaled,{scaled},{1/length});
        const double a=std::log(maximum),b=std::log(length);
        return &vectors.emplace(expression->id,Vector{scaled,a+b,std::abs(a)+std::abs(b)}).first->second;
    };
    std::vector<Array> u,v;std::vector<double> scales;std::vector<Complex> phases;
    double largest=-std::numeric_limits<double>::infinity(),logarithm_size=0;
    for(const auto& term:view.terms){
        const auto c=context.scalar(term.coefficient);
        if(!finite(c)||c==Complex{})return {}; // A rounded zero is not a rank proof.
        const auto a=vector(term.left);if(!a)return {};
        const auto av=*a; // a later insertion may rehash the lookup.
        const auto b=vector(term.right);if(!b)return {};
        const double magnitude=std::max(std::abs(c.real()),std::abs(c.imag()));
        const auto unit=c/magnitude;const double length=std::abs(unit);
        const double scale=std::log(magnitude)+std::log(length)+av.logarithm+b->logarithm;
        if(!std::isfinite(scale))return {};
        largest=std::max(largest,scale);scales.push_back(scale);phases.push_back(unit/length);
        logarithm_size=std::max(logarithm_size,std::abs(std::log(magnitude))+std::abs(std::log(length))+
            av.absolute_logarithms+b->absolute_logarithms+std::abs(scale));
        u.push_back(av.value);v.push_back(b->value);
    }
    for(std::size_t j=0;j<r;++j){
        const double amplitude=std::exp((scales[j]-largest)/2);
        if(!std::isfinite(amplitude)||amplitude==0)return {};
        // Splitting the magnitude between the factors avoids squaring tiny
        // weights before the small core is assembled. No column is deleted.
        u[j]=runtime_ops::combination(rt,{u[j]},{amplitude*phases[j]});
        v[j]=runtime_ops::combination(rt,{v[j]},{amplitude});
        if(rt.max_abs(u[j])==0||rt.max_abs(v[j])==0)return {};
    }
    const auto packed_u=runtime_ops::join_columns(rt,m,u),packed_v=runtime_ops::join_columns(rt,n,v);
    const auto qu=rt.qr(packed_u),qv=rt.qr(packed_v);
    auto result=std::make_shared<OuterContraction>();result->item_bytes=item;
    result->left_basis=qu.orthogonal;result->right_basis=qv.orthogonal;
    result->core=runtime_ops::product(rt,qu.triangular,qv.triangular,false,true);
    Array scratch;
    const double norm=runtime_ops::balanced_norm(rt,result->core,scratch);
    const double nu=runtime_ops::balanced_norm(rt,packed_u,scratch),nv=runtime_ops::balanced_norm(rt,packed_v,scratch);
    const auto eps=runtime_ops::storage_epsilon(rt);
    const double eu=qu.relative_residual+qu.rounding_allowance,
                 ev=qv.relative_residual+qv.rounding_allowance;
    // Backward errors of two large cancelling factors must be compared with
    // the FINAL object, not with either factor alone. Include core GEMM and
    // weighting roundoff as well as the measured loss of orthogonality.
    // Logarithmic balancing itself is numerical. Large opposite exponents
    // can cancel in their SUM even while the final coefficients are ordinary.
    // Charge that preparation error before testing the final-object norm.
    const double scale_error=64*std::numeric_limits<double>::epsilon()*(1+logarithm_size+std::abs(largest));
    const double defect=(eu+ev+eu*ev+(16.+4.*r)*eps+scale_error)*nu*nv;
    const double basis=qu.orthogonality_error+qv.orthogonality_error+
        qu.orthogonality_error*qv.orthogonality_error;
    const double error=defect+(basis+16*eps)*norm;
    if(!std::isfinite(norm)||!std::isfinite(error)||norm<=error)return {};
    // A stable factorization can still lose relative accuracy after severe
    // cancellation. Keep the existing coordinate evaluation when it is small
    // enough and the factor error would consume many digits. Large objects
    // retain the explicitly bounded norm instead of being expanded merely for
    // this check. This is a numerical route choice, never a rank decision.
    if(error/norm>32*std::sqrt(eps) && BigInt(m)*n*item<=8u*1024*1024)return {};
    result->log_scale=largest;
    result->relative_norm_error=error/norm;
    result->log_norm=largest+std::log(norm);
    const double square=std::exp(2*(*result->log_norm));
    const double square_error=square*(2*result->relative_norm_error+
        result->relative_norm_error*result->relative_norm_error);
    result->square={Complex{square},square_error,std::isfinite(square)&&square>square_error&&square>0};
    return result;
}

void remember(Context& context,const Expr& expression,const ContractionResult& result) {
    if(!result.reliable)return;
    auto record=std::make_shared<OuterContraction>();record->square=result;
    if(result.value.real()>0){
        record->log_norm=.5*std::log(result.value.real());
        const double fraction=result.error/result.value.real();
        record->relative_norm_error=fraction<1?fraction/(1+std::sqrt(1-fraction)):1.;
    }
    context.remember_outer_contraction(expression,record,record->bytes());
}
}
std::optional<ContractionResult> checked_outer_inner(Context& context,const Expr& left,const Expr& right,bool same) {
    if(left->source!=right->source||left->target!=right->target)
        throw std::invalid_argument("outer-product inner contraction requires equal physical endpoints");
    ContextTransaction transaction(context,std::vector<Expr>{left,right});
    if(same)if(auto saved=context.outer_contraction(left))return saved->square;
    auto a=structure::outer_products(left),b=same?a:structure::outer_products(right);
    if(a&&!a->profitable(true))a.reset();if(b&&!b->profitable(true))b.reset();
    if(!a&&!b)return {};
    if(!a){auto result=checked_outer_inner(context,right,left,false);if(result)result->value=std::conj(result->value);return result;}
    if(!b){
        Factors factors(context);Sum sum;
        for(const auto& row:a->terms) {
            const auto acted=make_expression("compose",{right,row.right},Space::unit(),right->target);
            const auto overlap=factors.dot(row.left,acted);const auto coefficient=std::conj(context.scalar(row.coefficient));
            sum.add(coefficient*overlap.value,std::abs(coefficient)*overlap.error);
        }
        return sum.result(false,std::numeric_limits<double>::epsilon());
    }
    Factors factors(context);std::vector<Expr> au,av,bu,bv;std::vector<Complex> ca,cb;
    for(const auto& row:a->terms){au.push_back(row.left);av.push_back(row.right);ca.push_back(context.scalar(row.coefficient));}
    for(const auto& row:b->terms){bu.push_back(row.left);bv.push_back(row.right);if(!same)cb.push_back(context.scalar(row.coefficient));}
    if(same)cb=ca;
    if(!au.empty()&&!bu.empty()){factors.gram(au,bu);factors.gram(bv,av);}
    Sum sum;
    for(std::size_t i=0;i<a->terms.size();++i)for(std::size_t j=0;j<b->terms.size();++j) {
        const auto& x=a->terms[i];const auto& y=b->terms[j];
        const auto coefficient=std::conj(ca[i])*cb[j];
        const auto first=factors.dot(x.left,y.left),second=factors.dot(y.right,x.right);
        sum.add(coefficient*first.value*second.value,std::abs(coefficient)*
            (first.error*(std::abs(second.value)+second.error)+second.error*std::abs(first.value)));
    }
    auto result=sum.result(same,std::numeric_limits<double>::epsilon());
    if(same){
        if(!result.reliable||result.value==Complex{})if(auto stable=orthogonal_contraction(context,*a)){
            context.remember_outer_contraction(left,stable,stable->bytes());return stable->square;
        }
        remember(context,left,result);
    }
    return result;
}
std::optional<double> checked_outer_log_norm(Context& context,const Expr& expression,NormBound bound) {
    auto saved=context.outer_contraction(expression);
    if(!saved){checked_outer_inner(context,expression,expression,true);saved=context.outer_contraction(expression);}
    if(!saved||!saved->log_norm)return {};
    const double fraction=saved->relative_norm_error;
    if(bound==NormBound::upper)return *saved->log_norm+std::log1p(fraction);
    if(bound==NormBound::lower)return fraction<1?*saved->log_norm+std::log1p(-fraction):-std::numeric_limits<double>::infinity();
    return saved->log_norm;
}
std::optional<ContractionResult> checked_outer_trace(Context& context,const Expr& expression) {
    if(expression->source!=expression->target)return {};
    const auto view=structure::outer_products(expression);if(!view||!view->profitable())return {};
    ContextTransaction transaction(context,expression);Factors factors(context);Sum sum;
    for(const auto& row:view->terms){const auto c=context.scalar(row.coefficient);const auto overlap=factors.dot(row.right,row.left);
        sum.add(c*overlap.value,std::abs(c)*overlap.error);}
    return sum.result(false,std::numeric_limits<double>::epsilon());
}
Expr resident_outer(Context& context,const structure::OuterView& view,const Expr& original) {
    std::vector<Expr> roots;if(original)roots.push_back(original);
    for(const auto& row:view.terms){roots.push_back(row.coefficient);roots.push_back(row.left);roots.push_back(row.right);}
    ContextTransaction transaction(context,roots);
    std::unordered_map<std::uint64_t,Expr> prepared;
    auto realize=[&](const Expr& expr) {
        auto found=prepared.find(expr->id);if(found!=prepared.end())return found->second;
        Expr result;
        if(expr->source.is_unit()&&expr->target.is_unit())result=context.transfer(expr);
        else if(expr->operation=="buffer")result=context.transfer(expr);
        else if(auto product=product_terms(expr);product&&product->groups.size()>1)result=resident_products(context,*product);
        else {
            if(expr->source.is_unit()&&expr->operation=="compose")
                result=factor_action(context,expr->children[0],expr->children[1]);
            if(!result){
            const auto values=context.resident(expr);
            result=context.buffer(values,expr->source,expr->target,false,false,
                storage_info(expr).single_history,structure::expression_support(expr));
            result=structure::evaluated_properties(result,expr);
            }
        }
        prepared.emplace(expr->id,result);return result;
    };
    std::vector<structure::OuterTerm> rows;bool unchanged=bool(original);
    for(const auto& row:view.terms){rows.push_back({context.transfer(row.coefficient),realize(row.left),realize(row.right)});
        const auto& result=rows.back();unchanged=unchanged&&result.coefficient==row.coefficient&&result.left==row.left&&result.right==row.right;}
    if(unchanged)return original;
    return structure::outer_expression({view.source,view.target,std::move(rows)});
}
Expr outer_action(Context& context,const structure::OuterView& view,const Expr& ket) {
    if(!ket->source.is_unit()||ket->target!=view.source)return {};
    std::vector<Expr> roots{ket};for(const auto& row:view.terms){roots.push_back(row.left);roots.push_back(row.right);roots.push_back(row.coefficient);}
    ContextTransaction transaction(context,roots);Factors factors(context);Expr result;
    for(const auto& row:view.terms) {
        // A disjoint proved coordinate relation establishes an exact zero
        // inner product. A rounded (or underflowed) numerical dot does not.
        // Keep the original compact action's support instead of introducing
        // every left factor through a numeric_scalar(0) term.
        const auto overlap=structure::intersect_relation(
            structure::expression_support(row.right),structure::expression_support(ket));
        if(overlap&&!overlap->unknown&&overlap->entries.empty())continue;
        const auto coefficient=context.scalar(row.coefficient)*factors.dot(row.right,ket).value;
        const auto term=scale_expression(row.left,numeric_scalar(coefficient));
        result=result?make_expression("add",{result,term},Space::unit(),view.target):term;
    }
    if(!result)return make_expression("zero",{},Space::unit(),view.target,true);
    if(auto products=product_terms(result);products&&products->groups.size()>1&&products->profitable(false))
        return resident_products(context,*products);
    const auto values=context.resident(result);
    return context.buffer(values,Space::unit(),view.target,false,false,storage_info(roots).single_history,
        structure::expression_support(result));
}
Expr outer_partial_trace(Context& context,const structure::OuterView& view,const Space& kept,const Space& discarded) {
    if(view.source!=view.target||tensor_product({kept,discarded})!=view.source)return {};
    const auto columns=discarded.numeric_dim(),rows=kept.numeric_dim();
    // Each discarded basis index produces an actual outer term. Never keep
    // an entangled pure state's reduced density artificially at rank one.
    if(BigInt(view.terms.size())*columns>4096 ||
       BigInt(view.terms.size())*columns*2*rows>=BigInt(rows)*rows)return {};
    std::vector<Expr> roots;for(const auto& row:view.terms){roots.push_back(row.coefficient);roots.push_back(row.left);roots.push_back(row.right);}
    ContextTransaction transaction(context,roots);
    const auto geometry=tensor_geometry(view.source,kept);
    std::unordered_map<std::uint64_t,std::vector<Expr>> prepared;
    auto slices=[&](const Expr& vector)->const std::vector<Expr>& {
        auto found=prepared.find(vector->id);if(found!=prepared.end())return found->second;
        const auto values=context.resident(vector);
        const auto amplitudes=geometry.gather.empty()?materialize(*context.runtime,values).view(rows,columns):
            gather(*context.runtime,values,geometry.gather,rows,columns);
        std::vector<Expr> factors;factors.reserve(columns);
        for(std::size_t column=0;column<columns;++column)
            factors.push_back(context.buffer(Resident(amplitudes.view(rows,1,column*rows)),Space::unit(),kept,
                false,false,storage_info(vector).single_history));
        return prepared.emplace(vector->id,std::move(factors)).first->second;
    };
    std::vector<structure::OuterTerm> terms;
    for(const auto& term:view.terms) {
        const auto& left=slices(term.left);const auto& right=slices(term.right);
        for(std::size_t column=0;column<columns;++column)
            terms.push_back({context.transfer(term.coefficient),left[column],right[column]});
    }
    return structure::outer_expression({kept,kept,std::move(terms)});
}
} // namespace hb::execution
