#include "execution/contractions.hpp"
#include "execution/products.hpp"
#include "structure/properties.hpp"
#include "runtime/runtime_ops.hpp"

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
}
std::optional<ContractionResult> checked_outer_inner(Context& context,const Expr& left,const Expr& right,bool same) {
    if(left->source!=right->source||left->target!=right->target)
        throw std::invalid_argument("outer-product inner contraction requires equal physical endpoints");
    auto a=structure::outer_products(left),b=same?a:structure::outer_products(right);
    if(a&&!a->profitable(true))a.reset();if(b&&!b->profitable(true))b.reset();
    if(!a&&!b)return {};
    ContextTransaction transaction(context,std::vector<Expr>{left,right});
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
    Factors factors(context);std::vector<Expr> au,av,bu,bv;
    for(const auto& row:a->terms){au.push_back(row.left);av.push_back(row.right);}
    for(const auto& row:b->terms){bu.push_back(row.left);bv.push_back(row.right);}
    if(!au.empty()&&!bu.empty()){factors.gram(au,bu);factors.gram(bv,av);}
    Sum sum;
    for(const auto& x:a->terms)for(const auto& y:b->terms) {
        const auto coefficient=std::conj(context.scalar(x.coefficient))*context.scalar(y.coefficient);
        const auto first=factors.dot(x.left,y.left),second=factors.dot(y.right,x.right);
        sum.add(coefficient*first.value*second.value,std::abs(coefficient)*
            (first.error*(std::abs(second.value)+second.error)+second.error*std::abs(first.value)));
    }
    return sum.result(same,std::numeric_limits<double>::epsilon());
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
