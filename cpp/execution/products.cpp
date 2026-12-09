#include "execution/products.hpp"
#include "algebra/placement.hpp"
#include "structure/relations.hpp"
#include "runtime/runtime_ops.hpp"
#include "operators/density_ops.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

namespace hb::execution {
using namespace algebra;
namespace {
constexpr std::size_t reference_budget=65536;
struct Unfactored {};
const Expr& one(){static const Expr value=literal(1.);return value;}
bool subset(const Identities& a,const Identities& b){return std::includes(b.begin(),b.end(),a.begin(),a.end());}
bool disjoint(const Identities& a,const Identities& b){
    auto i=a.begin(),j=b.begin();while(i!=a.end()&&j!=b.end()){if(*i==*j)return false;if(*i<*j)++i;else ++j;}return true;
}
Identities combined(Identities a,const Identities& b){a.insert(a.end(),b.begin(),b.end());std::sort(a.begin(),a.end());a.erase(std::unique(a.begin(),a.end()),a.end());return a;}
Identities active(const Expr& expr){return combined(expr->source.identities(),expr->target.identities());}
std::vector<Identities> components(const std::vector<Identities>& supports){
    std::vector<Identities> groups;
    for(const auto& support:supports){
        if(support.empty())continue;
        auto current=support;
        std::vector<Identities> kept;
        for(const auto& group:groups){if(disjoint(current,group))kept.push_back(group);else current=combined(std::move(current),group);}
        kept.push_back(std::move(current));groups=std::move(kept);
    }
    std::sort(groups.begin(),groups.end());return groups;
}
Expr product(const std::vector<Expr>& terms){
    Expr result;
    for(const auto& term:terms)result=result ? tensor_expression(result,term) : term;
    return result ? result : one();
}
ProductTerm composed(const std::vector<Expr>& left,const std::vector<Expr>& right){
    std::vector<Identities> supports;
    for(const auto& part:left)supports.push_back(active(part));
    for(const auto& part:right)supports.push_back(active(part));
    ProductTerm result{one(),{}};
    for(const auto& group:components(supports)){
        std::vector<Expr> a,b;
        for(const auto& part:left)if(subset(active(part),group))a.push_back(part);
        for(const auto& part:right)if(subset(active(part),group))b.push_back(part);
        const auto x=product(a),y=product(b);
        if(x->source!=y->target)throw Unfactored{};
        auto value=x==one()||x->operation=="identity" ? y : y==one()||y->operation=="identity" ? x : make_expression("compose",{x,y},y->source,x->target);
        if(value->scalar())result.coefficient=product_coefficient(result.coefficient,value);
        else result.parts.push_back(value);
    }
    return result;
}
class ProductReader{
    std::size_t limit_;
    std::vector<Identities> local_groups_;
    std::unordered_map<std::uint64_t,std::vector<ProductTerm>> memo_;
    void bounded(const std::vector<ProductTerm>& rows){
        std::size_t count=0;for(const auto& row:rows)count+=1+row.parts.size();
        if(rows.size()>limit_||count>reference_budget)throw Unfactored{};
    }
    std::vector<ProductTerm> cross(const std::vector<ProductTerm>& a,const std::vector<ProductTerm>& b,bool compose){
        if(b.size()&&a.size()>limit_/b.size())throw Unfactored{};
        std::vector<ProductTerm> result;result.reserve(a.size()*b.size());
        for(const auto& left:a)for(const auto& right:b){
            auto coefficient=product_coefficient(left.coefficient,right.coefficient);
            if(compose){auto term=composed(left.parts,right.parts);term.coefficient=product_coefficient(coefficient,term.coefficient);result.push_back(std::move(term));}
            else{auto parts=left.parts;parts.insert(parts.end(),right.parts.begin(),right.parts.end());result.push_back({coefficient,std::move(parts)});}
        }
        bounded(result);return result;
    }
public:
    ProductReader(const Expr& expr,const ProductPartition& partition){
        BigInt size=expr->source.dim()*expr->target.dim();
        limit_=size>reference_budget ? reference_budget : std::max<std::size_t>(1,size.convert_to<std::size_t>());
        if(partition.empty()){
            std::vector<Identities> supports;
            for(const auto& part:factors(expr->source))supports.push_back(part.identities());
            for(const auto& part:factors(expr->target))supports.push_back(part.identities());
            local_groups_=components(supports);
        }else for(const auto& [source,target]:partition)local_groups_.push_back(combined(source.identities(),target.identities()));
    }
    std::vector<ProductTerm> read(const Expr& node){
        if(auto it=memo_.find(node->id);it!=memo_.end())return it->second;
        std::vector<ProductTerm> result;
        const auto& op=node->operation;const auto& args=node->children;
        if(node->scalar())result={{node,{}}};
        else if(op=="scale"){
            result=read(args[1]);for(auto& row:result)row.coefficient=product_coefficient(args[0],row.coefficient);
        }else if(std::any_of(local_groups_.begin(),local_groups_.end(),[&](const auto& group){return subset(active(node),group);}))result={{one(),{node}}};
        else if(op=="tensor")result=cross(read(args[0]),read(args[1]),false);
        else if(op=="add"){
            result=read(args[0]);auto right=read(args[1]);result.insert(result.end(),right.begin(),right.end());bounded(result);
        }else if(op=="dag"){
            result=read(args[0]);for(auto& row:result){row.coefficient=adjoint_expression(row.coefficient);for(auto& part:row.parts)part=adjoint_expression(part);}
        }else if(op=="compose")result=cross(read(args[0]),read(args[1]),true);
        else if(op=="identity"&&factors(node->source).size()>1){
            ProductTerm term{one(),{}};for(const auto& part:factors(node->source))term.parts.push_back(identity_expression(part));result.push_back(std::move(term));
        }else if(op=="lift"){
            result=read(args[0]);const auto leaves=factors(node->source);
            for(auto& row:result)for(std::size_t i=0;i<leaves.size();++i)
                if(std::find(node->indices.begin(),node->indices.end(),i)==node->indices.end())row.parts.push_back(identity_expression(leaves[i]));
        }else if(op!="zero")result={{one(),{node}}};
        bounded(result);memo_.emplace(node->id,result);return result;
    }
};
ProductPtr aligned(const Space& source,const Space& target,const std::vector<ProductTerm>& raw,const ProductPartition& partition={}){
    std::vector<Identities> groups;
    if(partition.empty()){
        std::vector<Identities> supports;for(const auto& row:raw)for(const auto& part:row.parts)supports.push_back(active(part));
        groups=components(supports);
    }else for(const auto& [s,t]:partition)groups.push_back(combined(s.identities(),t.identities()));
    std::vector<ProductTerm> rows;ProductPartition endpoints;
    for(const auto& row:raw){
        std::vector<Expr> grouped;
        for(const auto& group:groups){
            std::vector<Expr> included;
            for(const auto& part:row.parts){const auto ids=active(part);if(subset(ids,group))included.push_back(part);else if(!disjoint(ids,group))throw Unfactored{};}
            grouped.push_back(product(included));
        }
        ProductPartition actual;for(const auto& part:grouped)actual.emplace_back(part->source,part->target);
        if(!rows.empty()&&endpoints!=actual)throw Unfactored{};
        endpoints=std::move(actual);rows.push_back({row.coefficient,std::move(grouped)});
    }
    if(rows.empty())return {};
    std::vector<Space> sources,targets;for(const auto& [s,t]:endpoints){sources.push_back(s);targets.push_back(t);}
    if(tensor_product(sources)!=source||tensor_product(targets)!=target)throw Unfactored{};
    std::map<std::vector<std::uint64_t>,std::size_t> merged;
    std::vector<ProductTerm> unique;
    for(const auto& row:rows){
        std::vector<std::uint64_t> key;for(const auto& part:row.parts)key.push_back(part->id);
        auto [it,fresh]=merged.emplace(key,unique.size());
        if(fresh)unique.push_back(row);else{auto& c=unique[it->second].coefficient;c=make_expression("add",{c,row.coefficient},Space::unit(),Space::unit());}
    }
    rows=std::move(unique);
    for(std::size_t axis=0;axis<endpoints.size();++axis){
        std::map<std::vector<std::uint64_t>,std::size_t> shared;
        std::vector<std::vector<ProductTerm>> groups;
        for(const auto& row:rows){
            std::vector<std::uint64_t> key;for(std::size_t i=0;i<row.parts.size();++i)if(i!=axis)key.push_back(row.parts[i]->id);
            auto [it,inserted]=shared.emplace(std::move(key),groups.size());
            if(inserted)groups.emplace_back();
            groups[it->second].push_back(row);
        }
        std::vector<ProductTerm> compact;
        for(const auto& items:groups){
            if(items.size()==1||std::any_of(items.begin(),items.end(),[](const auto& item){return item.coefficient->timed;})){compact.insert(compact.end(),items.begin(),items.end());continue;}
            Expr local;
            for(const auto& row:items){auto term=row.parts[axis];if(row.coefficient!=one())term=make_expression("scale",{row.coefficient,term},term->source,term->target);local=local ? make_expression("add",{local,term},term->source,term->target) : term;}
            auto parts=items[0].parts;parts[axis]=local;compact.push_back({one(),std::move(parts)});
        }
        rows=std::move(compact);
    }
    return std::make_shared<ProductView>(ProductView{source,target,std::move(endpoints),std::move(rows)});
}
BigInt stored_elements(const Expr& expr){
    if(auto resident=std::dynamic_pointer_cast<const ResidentLeaf>(expr->leaf))return resident->data.size();
    return expr->source.dim()*expr->target.dim();
}
std::pair<ProductPtr,ProductPtr> common(const ProductView& a,const ProductView& b){
    if(a.groups==b.groups)return {std::make_shared<ProductView>(a),std::make_shared<ProductView>(b)};
    std::vector<Identities> supports;
    for(const auto* view:{&a,&b})for(const auto& row:view->terms)for(const auto& part:row.parts)supports.push_back(active(part));
    ProductPartition partition;
    for(const auto& group:components(supports)){
        std::vector<Space> sources,targets;
        for(const auto& part:a.terms[0].parts)if(subset(active(part),group)){sources.push_back(part->source);targets.push_back(part->target);}
        partition.emplace_back(tensor_product(sources),tensor_product(targets));
    }
    return {aligned(a.source,a.target,a.terms,partition),aligned(b.source,b.target,b.terms,partition)};
}
struct Values{std::vector<Complex> coefficients;std::vector<std::vector<Resident>> terms;};
std::vector<Expr> dependencies(const ProductView& view){
    std::vector<Expr> result;
    for(const auto& row:view.terms){result.push_back(row.coefficient);result.insert(result.end(),row.parts.begin(),row.parts.end());}
    return result;
}
Values values(Context& context,const ProductView& view){
    Values result;std::unordered_map<std::uint64_t,Resident> prepared;
    for(const auto& row:view.terms){
        result.coefficients.push_back(context.scalar(row.coefficient));
        std::vector<Resident> parts;
        for(const auto& part:row.parts){auto it=prepared.find(part->id);if(it==prepared.end())it=prepared.emplace(part->id,context.resident(part)).first;parts.push_back(it->second);}
        result.terms.push_back(std::move(parts));
    }
    return result;
}
Complex compensated_sum(const std::vector<Complex>& values){
    // An error-free floating expansion also works on MSVC, where long double
    // has the same precision as double. This changes only numerical summation;
    // it never declares a mathematical coefficient or product to be zero.
    auto sum=[&](bool imaginary){
        std::vector<double> partials;
        for(const auto& value:values){
            double x=imaginary?value.imag():value.real();std::size_t used=0;
            for(auto y:partials){
                if(std::abs(x)<std::abs(y))std::swap(x,y);
                const auto hi=x+y,lo=y-(hi-x);
                if(lo)partials[used++]=lo;
                x=hi;
            }
            partials.resize(used);partials.push_back(x);
        }
        double result=0;for(auto it=partials.rbegin();it!=partials.rend();++it)result+=*it;
        return result;
    };
    return {sum(false),sum(true)};
}
bool finite(Complex z){return std::isfinite(z.real())&&std::isfinite(z.imag());}
double state_tolerance(const Space& space,bool single){return std::max(1e-8,16*std::ldexp(1.,single ? -23 : -52)*std::max(1.,integer_bits(space.dim())/4.));}
bool precision_changed(Context& context,const Expr& expression){for(const auto& owner:storage_info(expression).owners)if(owner->runtime->fp32!=context.runtime->fp32)return true;return false;}
double unit_weight(Complex weight,double tolerance,bool pure){
    if(!finite(weight)||std::abs(weight.imag())>tolerance)throw std::invalid_argument("state has invalid normalization");
    if(weight.real()<=0||std::abs(weight.real()-1)>tolerance)throw std::invalid_argument(pure ? "ket must have unit norm" : "density must have unit trace");
    return weight.real();
}
}
Expr product_coefficient(const Expr& a,const Expr& b){
    if(a==one()||(a->operation=="scalar"&&a->value==Complex(1)))return b;
    if(b==one()||(b->operation=="scalar"&&b->value==Complex(1)))return a;
    return make_expression("mul",{a,b},Space::unit(),Space::unit());
}
BigInt ProductView::elements()const{std::set<std::uint64_t> seen;BigInt count=0;for(const auto& row:terms)for(const auto& part:row.parts)if(seen.insert(part->id).second)count+=stored_elements(part);return count;}
BigInt ProductView::full_elements()const{return source.dim()*target.dim();}
BigInt ProductView::gram_work()const{
    BigInt work=0;
    for(std::size_t axis=0;axis<groups.size();++axis){
        BigInt maximum=0;
        for(const auto& row:terms){const auto& part=row.parts[axis];BigInt count;
            if(part->operation=="buffer")count=stored_elements(part);
            else{auto support=structure::expression_support(part);count=!support||support->unknown ? part->source.dim()*part->target.dim() : BigInt(support->entries.size());}
            if(count>maximum)maximum=count;
        }
        work+=maximum;
    }
    return BigInt(terms.size())*terms.size()*work;
}
bool ProductView::profitable(bool gram,bool dispatch)const{
    const BigInt visits=dispatch ? BigInt(1)+terms.size()*groups.size() : BigInt(1);
    return groups.size()>1&&elements()<full_elements()&&(!gram||gram_work()*visits<full_elements());
}
ProductPtr product_terms(const Expr& input,const ProductPartition& partition){
    const auto expr=resolve_ambient(input);
    const auto& op=expr->operation;
    if(op=="array"||op=="buffer"||op=="csr"||op=="basis"||op=="indices"||op=="include"||op=="zero")return {};
    if(partition.empty()&&factors(expr->source).size()<2&&factors(expr->target).size()<2)return {};
    try{ProductReader reader(expr,partition);return aligned(expr->source,expr->target,reader.read(expr),partition);}
    catch(const Unfactored&){return {};}
}
ProductPtr align_products(const ProductView& view,const ProductPartition& partition){try{return aligned(view.source,view.target,view.terms,partition);}catch(const Unfactored&){return {};}}
Expr product_expression(const ProductView& view){
    Expr result;
    for(const auto& row:view.terms){auto term=product(row.parts);if(row.coefficient!=one())term=make_expression("scale",{row.coefficient,term},term->source,term->target);result=result ? make_expression("add",{result,term},view.source,view.target) : term;}
    return with_scope(result ? result : make_expression("zero",{},view.source,view.target));
}
Expr resident_products(Context& context,const ProductView& view){
    ContextTransaction transaction(context,dependencies(view));
    std::unordered_map<std::uint64_t,Expr> prepared;std::vector<ProductTerm> rows;
    for(const auto& row:view.terms){std::vector<Expr> local;
        for(const auto& part:row.parts){auto it=prepared.find(part->id);if(it==prepared.end()){
            auto data=context.resident(part);auto expression=context.buffer(data,part->source,part->target,false,false,storage_info(part).single_history,structure::expression_support(part));
            it=prepared.emplace(part->id,expression).first;
        }local.push_back(it->second);}
        rows.push_back({context.transfer(row.coefficient),std::move(local)});
    }
    return product_expression({view.source,view.target,view.groups,std::move(rows)});
}
Complex inner_products(Context& context,const ProductView& initial_a,const ProductView& initial_b,bool same){
    if(initial_a.source!=initial_b.source||initial_a.target!=initial_b.target)throw std::invalid_argument("factor inner product requires equal endpoints");
    auto roots=dependencies(initial_a);auto right_roots=dependencies(initial_b);
    roots.insert(roots.end(),right_roots.begin(),right_roots.end());
    ContextTransaction transaction(context,roots);
    auto [a,b]=common(initial_a,initial_b);
    auto va=values(context,*a),vb=same ? va : values(context,*b);
    std::map<std::pair<std::uint64_t,std::uint64_t>,Complex> overlaps;
    std::vector<Complex> terms;
    for(std::size_t i=0;i<a->terms.size();++i)for(std::size_t j=0;j<b->terms.size();++j){
        Complex coefficient=std::conj(va.coefficients[i])*vb.coefficients[j];
        for(std::size_t k=0;k<a->groups.size();++k){auto key=std::make_pair(a->terms[i].parts[k]->id,b->terms[j].parts[k]->id);auto found=overlaps.find(key);if(found==overlaps.end())found=overlaps.emplace(key,inner(*context.runtime,va.terms[i][k],vb.terms[j][k])).first;coefficient*=found->second;}
        terms.push_back(coefficient);
    }
    const auto result=compensated_sum(terms);long double magnitude=0;for(const auto& term:terms)magnitude+=std::abs(term);
    const auto epsilon=std::ldexp(1.,context.runtime->fp32 ? -23 : -52);
    if(!finite(result)||std::any_of(terms.begin(),terms.end(),[](Complex term){return !finite(term);})||(same&&magnitude&&result.real()<=64*epsilon*magnitude)){
        const auto left=context.dense(product_expression(*a));const auto right=same ? left : context.dense(product_expression(*b));
        return runtime_ops::dot(*context.runtime,left,right);
    }
    return result;
}
Complex trace_products(Context& context,const ProductView& view){
    if(view.source!=view.target)throw std::invalid_argument("factor trace requires an endomorphism");
    ContextTransaction transaction(context,dependencies(view));const auto data=values(context,view);std::vector<Complex> terms;
    for(std::size_t i=0;i<data.terms.size();++i){auto weight=data.coefficients[i];for(const auto& part:data.terms[i])weight*=trace(*context.runtime,part);terms.push_back(weight);}return compensated_sum(terms);
}
std::optional<Complex> factor_inner(Context& context,const Expr& left,const Expr& right){auto a=product_terms(left),b=left==right ? a : product_terms(right);if(!a||!b||!a->profitable()||!b->profitable())return {};return inner_products(context,*a,*b,left==right);}
std::optional<Complex> factor_trace(Context& context,const Expr& expr){auto view=product_terms(expr);if(!view||!view->profitable(false))return {};return trace_products(context,*view);}
std::optional<Complex> factor_scalar(Context& context,const Expr& expr){if(expr->operation!="compose"||!expr->scalar()||!expr->children[0]->target.is_unit()||!expr->children[1]->source.is_unit())return {};return factor_inner(context,adjoint_expression(expr->children[0]),expr->children[1]);}
Expr factor_action(Context& context,const Expr& operation,const Expr& state){
    if(operation->source!=state->target)return {};
    ContextTransaction transaction(context,std::vector<Expr>{operation,state});
    auto expr=make_expression("compose",{operation,state},state->source,operation->target);auto view=product_terms(expr);
    return view&&view->profitable() ? resident_products(context,*view) : Expr{};
}
Expr factor_kraus(Context& context,const Expr& state,const std::vector<Expr>& amplitudes,bool keep_pure){
    if(amplitudes.empty())return {};
    auto roots=amplitudes;roots.push_back(state);ContextTransaction transaction(context,roots);
    const bool pure=state->source.is_unit();
    if(pure&&keep_pure&&amplitudes.size()==1)return factor_action(context,amplitudes[0],state);
    const auto projected=pure ? make_expression("compose",{state,adjoint_expression(state)},state->target,state->target) : state;
    Expr combined;
    for(const auto& op:amplitudes){
        if(op->source!=projected->target)return {};
        auto left=make_expression("compose",{op,projected},projected->source,op->target);
        auto term=make_expression("compose",{left,adjoint_expression(op)},op->target,op->target);
        combined=combined ? make_expression("add",{combined,term},term->source,term->target) : term;
    }
    auto view=product_terms(combined);return view&&view->profitable(false) ? resident_products(context,*view) : Expr{};
}
Expr factor_normalized(Context& context,const Expr& state,double weight,bool pure){
    auto view=product_terms(state);if(!view)return {};
    if(!std::isfinite(weight)||weight<=0)throw std::invalid_argument("cannot normalize a zero or nonfinite branch");
    ContextTransaction transaction(context,state);const auto data=values(context,*view);
    const double denominator=(pure ? .5 : 1)*std::log(weight),max_scale=context.runtime->fp32 ? std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
    std::unordered_map<std::uint64_t,std::pair<double,Expr>> prepared;std::vector<ProductTerm> rows;
    for(std::size_t i=0;i<view->terms.size();++i){const auto coefficient=data.coefficients[i];double logarithm=coefficient==Complex{} ? 0 : std::log(std::abs(coefficient))-denominator;std::vector<Expr> local;
        for(std::size_t j=0;j<view->groups.size();++j){const auto part=view->terms[i].parts[j];auto it=prepared.find(part->id);if(it==prepared.end()){
            auto value=data.terms[i][j];const double norm=std::sqrt(std::max(0.,inner(*context.runtime,value,value).real()));
            if(norm&&norm!=1){if(norm<1/max_scale){double step=1/std::sqrt(norm);value=scaled(*context.runtime,scaled(*context.runtime,value,step),step);}else value=scaled(*context.runtime,value,1/norm);}
            it=prepared.emplace(part->id,std::make_pair(norm,context.buffer(value,part->source,part->target,
                false,false,storage_info(part).single_history,structure::expression_support(part)))).first;
        }local.push_back(it->second.second);if(it->second.first)logarithm+=std::log(it->second.first);}
        const Complex balanced=coefficient==Complex{} ? Complex{} : coefficient/std::abs(coefficient)*std::exp(logarithm);
        rows.push_back({numeric_scalar(balanced),std::move(local)});
    }
    return product_expression({view->source,view->target,view->groups,std::move(rows)});
}
Expr factor_partial_trace(Context& context,const Expr& state,const Space& over,bool pure){
    ContextTransaction transaction(context,state);
    auto initial=product_terms(state);if(!initial||!initial->profitable(false))return {};
    auto projected=pure ? make_expression("compose",{state,adjoint_expression(state)},state->target,state->target) : state;
    auto view=product_terms(projected);if(!view||!view->profitable(false))return {};
    const auto discarded=over.identities();std::unordered_map<std::uint64_t,Expr> cache;std::vector<ProductTerm> output;
    for(const auto& row:view->terms){auto coefficient=row.coefficient;std::vector<Expr> kept;
        for(const auto& part:row.parts){const auto active_ids=part->source.identities();
            if(disjoint(active_ids,discarded)){kept.push_back(part);continue;}
            auto it=cache.find(part->id);
            if(it==cache.end()){
                Expr value;
                if(subset(active_ids,discarded)){
                    const auto proof=structure::expression_support(part);
                    const bool zero=proof&&!proof->unknown&&std::none_of(proof->entries.begin(),proof->entries.end(),
                        [](const auto& coordinate){return coordinate.first==coordinate.second;});
                    if(zero)value=literal(0.);
                    else{auto data=context.resident(part);std::lock_guard lock(context.runtime->mutex);value=numeric_scalar(trace(*context.runtime,data));}
                }else{
                    std::vector<Space> selected;for(const auto& factor:factors(over))if(subset(factor.identities(),active_ids))selected.push_back(factor);
                    const auto local_over=tensor_product(selected);Identities shared;std::set_intersection(active_ids.begin(),active_ids.end(),discarded.begin(),discarded.end(),std::back_inserter(shared));
                    if(local_over.identities()!=shared)return {};
                    const auto rest=tensor_quotient(part->target,local_over);if(rest.is_empty())return {};
                    auto data=context.partial_trace(context.resident(part),part->target,rest,local_over,false);
                    value=context.buffer(data,rest,rest,false,false,storage_info(part).single_history,
                        structure::traced_relation(part,rest,local_over,false));
                }
                it=cache.emplace(part->id,value).first;
            }
            if(it->second->scalar())coefficient=product_coefficient(coefficient,it->second);else kept.push_back(it->second);
        }
        output.push_back({coefficient,std::move(kept)});
    }
    if(output.empty())return {};
    std::vector<Space> sources,targets;for(const auto& part:output[0].parts){sources.push_back(part->source);targets.push_back(part->target);}
    try{auto result=aligned(tensor_product(sources),tensor_product(targets),output);return result ? resident_products(context,*result) : Expr{};}catch(const Unfactored&){return {};}
}
ProductPtr imported_products(Context& context,const ProductView& view){
    ContextTransaction transaction(context,dependencies(view));
    auto result=std::make_shared<ProductView>(view);for(auto& row:result->terms){row.coefficient=context.transfer(row.coefficient);for(auto& part:row.parts)part=context.transfer(part);}return result;
}
ProductPtr scaled_products(const ProductView& view,Complex coefficient){auto result=std::make_shared<ProductView>(view);auto weight=numeric_scalar(coefficient);for(auto& row:result->terms)row.coefficient=product_coefficient(weight,row.coefficient);return result;}
ProductPtr linear_products(const std::vector<ProductPtr>& values,const std::vector<Complex>& coefficients){
    if(values.empty()||values.size()!=coefficients.size())throw std::invalid_argument("product combination requires matching values and coefficients");
    std::vector<ProductTerm> rows;
    for(std::size_t i=0;i<values.size();++i){const auto weight=numeric_scalar(coefficients[i]);for(const auto& row:values[i]->terms)rows.push_back({product_coefficient(weight,row.coefficient),row.parts});}
    try{auto result=aligned(values[0]->source,values[0]->target,rows);return result&&result->profitable(false) ? result : ProductPtr{};}catch(const Unfactored&){return {};}
}
ProductValue combine_products(Context& context,const std::vector<ProductValue>& values,const std::vector<Complex>& coefficients){
    if(values.empty()||values.size()!=coefficients.size())throw std::invalid_argument("linear combination requires equally many values and coefficients");
    std::vector<Expr> roots;
    for(const auto& value:values)if(const auto* product=std::get_if<ProductPtr>(&value)){auto local=dependencies(**product);roots.insert(roots.end(),local.begin(),local.end());}
    ContextTransaction transaction(context,roots);
    std::vector<ProductPtr> products;
    for(const auto& value:values){
        const auto* product=std::get_if<ProductPtr>(&value);
        if(!product){products.clear();break;}
        products.push_back(*product);
    }
    if(!products.empty())if(auto result=linear_products(products,coefficients))return result;
    std::vector<Resident> arrays;
    arrays.reserve(values.size());
    for(const auto& value:values){
        if(const auto* product=std::get_if<ProductPtr>(&value)){
            auto array=context.dense(product_expression(**product));
            arrays.emplace_back(array.view(array.size(),1));
        }else{
            const auto& data=std::get<Resident>(value);
            arrays.push_back(data.view(checked_area(data.rows,data.cols),1));
        }
    }
    std::lock_guard lock(context.runtime->mutex);
    return linear(*context.runtime,arrays,coefficients);
}
bool validate_products(Context& context,const ProductView& view,const Expr& original,bool pure,bool positive){
    auto roots=dependencies(view);roots.push_back(original);ContextTransaction transaction(context,roots);
    const bool single=context.runtime->fp32||storage_info(original).single_history;
    const double tolerance=state_tolerance(view.target,single);
    if(pure){unit_weight(inner_products(context,view,view,true),tolerance,true);return true;}
    unit_weight(trace_products(context,view),tolerance,false);
    if(positive&&!precision_changed(context,original))return true;
    if(view.terms.size()!=1)return false;
    const auto data=values(context,view);
    std::lock_guard lock(context.runtime->mutex);
    for(std::size_t i=0;i<data.terms[0].size();++i){
        const auto& part=data.terms[0][i];
        const auto weight=trace(*context.runtime,part);if(weight==Complex{})return false;
        try{validate(*context.runtime,scaled(*context.runtime,part,Complex(1)/weight),false,true,state_tolerance(view.terms[0].parts[i]->target,single));}
        catch(const std::invalid_argument&){return false;}
    }
    return true;
}
} // namespace hb::execution

#include "execution/model_plan.hpp"

namespace hb::execution {
namespace {
struct LocalModel{Space space;std::vector<Expr> coherent,channels;std::vector<std::size_t> ids;};
std::vector<LocalModel> independent_models(const Space& space,const std::vector<Expr>& coherent,const std::vector<Expr>& channels){
    std::vector<LocalModel> result;
    if(coherent.empty()&&channels.empty()){for(const auto& part:factors(space))result.push_back({part,{},{},{}});return result;}
    auto groups=structure::independent_terms(space,coherent,channels);
    if(groups.empty()){
        const auto local=structure::local_terms(space,coherent,channels);
        if(!local)return {};
        std::vector<std::size_t> ids(local->channels.size());std::iota(ids.begin(),ids.end(),0);
        result.push_back({local->space,local->coherent,local->channels,std::move(ids)});
    }else for(const auto& group:groups)result.push_back({group.space,group.coherent,group.channels,group.channel_ids});
    Identities ids;for(const auto& group:result)ids=combined(std::move(ids),group.space.identities());
    for(const auto& part:factors(space))if(disjoint(part.identities(),ids))result.push_back({part,{},{},{}});
    return result;
}
ProductPartition partition_of(const std::vector<LocalModel>& models){ProductPartition result;for(const auto& model:models)result.emplace_back(model.space,model.space);return result;}
ProductPartition state_partition(const std::vector<LocalModel>& models,bool pure){auto result=partition_of(models);if(pure)for(auto& pair:result)pair.first=Space::unit();return result;}
std::vector<LocalModel> coarsened_models(const std::vector<LocalModel>& models,const ProductPartition& partition){
    std::vector<Identities> supports;for(const auto& model:models)supports.push_back(model.space.identities());
    for(const auto& [s,t]:partition)supports.push_back(combined(s.identities(),t.identities()));
    const auto groups=components(supports);if(groups.size()==models.size())return models;
    std::vector<LocalModel> result;
    for(const auto& group:groups){
        std::vector<Space> spaces;std::vector<Expr> coherent;std::vector<std::pair<std::size_t,Expr>> ordered;
        for(const auto& model:models)if(subset(model.space.identities(),group)){
            spaces.push_back(model.space);coherent.insert(coherent.end(),model.coherent.begin(),model.coherent.end());
            for(std::size_t i=0;i<model.channels.size();++i)ordered.emplace_back(model.ids[i],model.channels[i]);
        }
        const auto space=tensor_product(spaces);std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b){return a.first<b.first;});
        LocalModel joined{space,{}, {},{}};
        for(const auto& expression:coherent)joined.coherent.push_back(place_square(expression,space));
        for(const auto& [id,expression]:ordered){joined.ids.push_back(id);joined.channels.push_back(place_square(expression,space));}
        result.push_back(std::move(joined));
    }
    return result;
}
std::vector<std::pair<double,double>> intervals(const EvolutionOptions& options){
    return options.segments.empty() ? std::vector<std::pair<double,double>>{{options.start,options.duration}} : options.segments;
}
Options solver_options(const EvolutionOptions& options,double start,double duration){return {start,duration,options.rtol,options.atol,options.max_step};}
Expr local_evolution(std::shared_ptr<Context> context,const Expr& state,const LocalModel& model,
                     const EvolutionOptions& options,bool pure,const std::vector<Index>& silent){
    if(model.coherent.empty()&&model.channels.empty())return state;
    if(!pure)return evolve_linear(context,state,model.space,model.coherent,model.channels,options,silent);
    auto kernel=prepare_kernel(context,model.space,model.coherent,model.channels);
    auto proof=structure::amplitude_closure(structure::generator_relations(model.coherent,model.channels),model.space.numeric_dim(),structure::expression_support(state));
    std::vector<Index> selected;
    if(proof&&!proof->unknown)for(const auto& [i,j]:proof->entries)selected.push_back(static_cast<Index>(i));
    std::sort(selected.begin(),selected.end());selected.erase(std::unique(selected.begin(),selected.end()),selected.end());
    auto reduced=!selected.empty()&&selected.size()<model.space.numeric_dim() ? kernel->restricted(selected) : std::shared_ptr<Kernel>{};
    auto data=context->resident(state);
    Array current;
    if(reduced){std::lock_guard lock(context->runtime->mutex);current=gather(*context->runtime,data,selected,selected.size());}
    else current=context->dense(state);
    for(const auto& [start,duration]:intervals(options))current=(reduced?reduced:kernel)->coherent_state(current,solver_options(options,start,duration));
    if(reduced){std::lock_guard lock(context->runtime->mutex);data=retained(*context->runtime,current,selected,model.space.numeric_dim(),1);}
    else {data=Resident(current);proof={};}
    return context->buffer(data,Space::unit(),model.space,false,false,storage_info(state).single_history,proof);
}
}

struct ProductTrajectory::Impl {
    std::weak_ptr<Kernel> original;
    std::weak_ptr<Context> context;
    std::vector<Space> leaves,partition;
    std::vector<std::vector<std::size_t>> axes;
    std::map<std::vector<std::size_t>,structure::SparseModes> modes;
    std::map<std::vector<std::size_t>,std::shared_ptr<Kernel>> callback_factors;
    std::vector<std::vector<ProductTerm>> jumps;
    CompiledScalars scalars;
    std::vector<std::vector<std::pair<Complex,Index>>> jump_weights;
    // These relations depend only on the model. The old preparation rebuilt
    // them for every input before it could find an existing coordinate plan.
    std::vector<std::vector<structure::Adjacency>> local_relations;
    std::vector<bool> known_relations;
    bool usable=false;
    struct Selection{
        std::shared_ptr<Kernel> reduced;
        std::shared_ptr<Generator> core;
        std::vector<std::shared_ptr<NoJumpFlow>> flows;
        std::shared_ptr<NoJumpFlow> waiting;
        Indices restore;
        std::vector<std::vector<Generator::ProductOperator>> channels;
        std::vector<std::vector<Index>> positions;
        std::vector<Index> joint;
    };
    std::map<std::vector<std::vector<Index>>,std::shared_ptr<Selection>> selections;
    struct InputSelection {
        std::vector<CoordinateRelationPtr> supports;
        std::weak_ptr<Selection> selection;
        std::size_t entries;
    };
    std::deque<InputSelection> input_selections;
    std::size_t support_entries=0;
    explicit Impl(const std::shared_ptr<Kernel>& kernel):original(kernel),context(std::shared_ptr<Context>(kernel->context)){
        if(context.lock()->runtime->fp32)return;
        leaves=factors(kernel->space);
        for(const auto& factor:kernel->factor_modes()){axes.push_back(factor.axes);modes.emplace(factor.axes,factor.modes);}
        if(axes.empty())for(const auto& [group,local]:kernel->callback_factors()){axes.push_back(group);callback_factors.emplace(group,local);}
        if(axes.empty())return;
        std::set<std::size_t> active;for(const auto& group:axes)active.insert(group.begin(),group.end());
        for(std::size_t i=0;i<leaves.size();++i)if(!active.count(i))axes.push_back({i});
        std::sort(axes.begin(),axes.end());
        ProductPartition requested;
        for(const auto& group:axes){std::vector<Space> parts;for(auto i:group)parts.push_back(leaves[i]);auto space=tensor_product(parts);partition.push_back(space);requested.emplace_back(space,space);}
        std::vector<Expr> timed;
        for(const auto& channel:kernel->channels){
            std::vector<ProductTerm> terms;
            for(const auto& term:structure::operator_terms(channel,true)){
                const auto view=product_terms(term.action,requested);if(!view)return;
                for(const auto& row:view->terms){auto coefficient=product_coefficient(term.coefficient,row.coefficient);if(coefficient->timed)timed.push_back(coefficient);terms.push_back({coefficient,row.parts});}
            }
            jumps.push_back(std::move(terms));
        }
        scalars=compile_scalars(*context.lock(),timed);std::size_t root=0;
        for(const auto& channel:jumps){std::vector<std::pair<Complex,Index>> weights;for(const auto& term:channel)
            weights.emplace_back(term.coefficient->timed ? Complex(1) : context.lock()->scalar(term.coefficient),term.coefficient->timed ? scalars.roots.at(root++) : Index(-1));jump_weights.push_back(std::move(weights));}
        for(std::size_t k=0;k<partition.size();++k){
            std::vector<structure::Adjacency> relations;
            bool known=true;
            if(auto it=callback_factors.find(axes[k]);it!=callback_factors.end()){
                const auto& local=it->second;auto proof=structure::generator_relations(local->coherent,local->channels);
                if(!proof)known=false;
                else{relations.push_back(proof->drift);relations.insert(relations.end(),proof->channels.begin(),proof->channels.end());}
            }
            if(auto it=modes.find(axes[k]);it!=modes.end())for(const auto& [frequency,entries]:it->second){
                structure::Adjacency relation;
                for(const auto& [ij,value]:entries)relation[ij.second].push_back(ij.first);
                relations.push_back(std::move(relation));
            }
            for(const auto& channel:jumps){
                for(const auto& row:channel){
                    const auto& part=row.parts[k];if(part->operation=="identity")continue;
                    const auto support=structure::expression_support(part);
                    if(!support||support->unknown){known=false;break;}
                    structure::Adjacency relation;for(const auto& [i,j]:support->entries)relation[j].push_back(i);
                    relations.push_back(std::move(relation));
                }
                if(!known)break;
            }
            local_relations.push_back(std::move(relations));known_relations.push_back(known);
        }
        usable=true;
    }
    std::vector<CoordinateRelationPtr> input_supports(const ProductView& view){
        std::vector<CoordinateRelationPtr> output;
        for(std::size_t k=0;k<partition.size();++k){
            CoordinateRelationPtr proof;
            for(const auto& row:view.terms){
                const auto part=structure::expression_support(row.parts[k]);
                proof=proof?structure::union_relation(proof,part):part;
                if(!proof||proof->unknown)break;
            }
            output.push_back(proof?proof:structure::unknown_relation());
        }
        return output;
    }
    std::vector<std::vector<Index>> coordinates(const std::vector<CoordinateRelationPtr>& initial){
        std::vector<std::vector<Index>> output;
        for(std::size_t k=0;k<partition.size();++k){
            const auto reached=known_relations[k]?structure::amplitude_closure(partition[k].numeric_dim(),initial[k],local_relations[k]):structure::unknown_relation();
            std::vector<Index> selected;
            if(reached&&!reached->unknown){for(const auto& [i,j]:reached->entries)selected.push_back(i);std::sort(selected.begin(),selected.end());selected.erase(std::unique(selected.begin(),selected.end()),selected.end());}
            else{selected.resize(partition[k].numeric_dim());std::iota(selected.begin(),selected.end(),0);}
            output.push_back(std::move(selected));
        }
        return output;
    }
    std::shared_ptr<Selection> prepare(const std::vector<std::vector<Index>>& positions){
        auto kernel=original.lock();if(!kernel)return {};
        std::vector<std::size_t> dims;std::size_t dimension=1;
        for(const auto& selected:positions){dims.push_back(selected.size());if(selected.empty()||dimension>structure::coordinate_capacity/selected.size())return {};dimension*=selected.size();}
        auto result=std::make_shared<Selection>();result->positions=positions;
        std::vector<std::size_t> full_dims,strides(leaves.size());for(const auto& leaf:leaves)full_dims.push_back(leaf.numeric_dim());
        std::size_t stride=1;for(std::size_t i=leaves.size();i-->0;){strides[i]=stride;stride*=full_dims[i];}
        std::vector<Index> raw{0};
        for(std::size_t k=0;k<axes.size();++k){std::vector<Index> offsets;for(auto value:positions[k]){Index offset=0;for(std::size_t a=axes[k].size();a-->0;){const auto axis=axes[k][a];offset+=(value%full_dims[axis])*strides[axis];value/=full_dims[axis];}offsets.push_back(offset);}std::vector<Index> expanded;for(auto a:raw)for(auto b:offsets)expanded.push_back(a+b);raw=std::move(expanded);}
        std::vector<Index> canonical_to_raw(dimension);std::iota(canonical_to_raw.begin(),canonical_to_raw.end(),0);
        std::sort(canonical_to_raw.begin(),canonical_to_raw.end(),[&](auto a,auto b){return raw[a]<raw[b];});
        for(auto i:canonical_to_raw)result->joint.push_back(raw[i]);
        const auto raw_to_canonical=inverse_indices(canonical_to_raw);
        auto selected=dimension==kernel->space.numeric_dim() ? kernel : kernel->restricted(result->joint);
        if(!selected)return {};
        if(selected!=kernel)result->reduced=selected;
        std::vector<NoJumpFlow::LocalFlow> lifted;
        std::lock_guard lock(context.lock()->runtime->mutex);auto& runtime=*context.lock()->runtime;
        for(std::size_t k=0;k<axes.size();++k){
            std::shared_ptr<NoJumpFlow> flow;
            const auto count=dims[k];const auto found=modes.find(axes[k]);
            if(found!=modes.end()){
                if(!NoJumpFlow::fits(count,found->second.size()))return {};
                std::vector<std::pair<double,Array>> arrays;std::vector<Rational> frequencies;
                for(const auto& [frequency,entries]:found->second){std::vector<Complex> values(count*count);for(std::size_t j=0;j<count;++j)for(std::size_t i=0;i<count;++i){const auto item=entries.find({positions[k][i],positions[k][j]});if(item!=entries.end())values[i+count*j]=item->second;}arrays.emplace_back(frequency.real64(),runtime.upload(count,count,values.data()));frequencies.push_back(frequency);}
                flow=std::make_shared<NoJumpFlow>(context.lock()->runtime,std::move(arrays),structure::fundamental_period(frequencies));
            }else if(auto callback=callback_factors.find(axes[k]);callback!=callback_factors.end()){
                auto local=callback->second;if(count!=local->space.numeric_dim()){local=local->restricted(positions[k]);if(!local)return {};}
                flow=std::make_shared<NoJumpFlow>(context.lock()->runtime,count,local->core());
            }
            result->flows.push_back(flow);
            if(flow){
                std::vector<Index> permutation;permutation.reserve(dimension);
                const auto rest=dimension/count;
                std::vector<std::size_t> factors_order;factors_order.push_back(k);for(std::size_t i=0;i<dims.size();++i)if(i!=k)factors_order.push_back(i);
                std::vector<std::size_t> raw_stride(dims.size());std::size_t s=1;for(std::size_t i=dims.size();i-->0;){raw_stride[i]=s;s*=dims[i];}
                std::vector<Index> permuted(dimension);
                for(std::size_t i=0;i<dimension;++i){std::size_t rem=i,index=0;for(std::size_t j=factors_order.size();j-->0;){auto axis=factors_order[j];auto digit=rem%dims[axis];rem/=dims[axis];index+=digit*raw_stride[axis];}permuted[i]=index;}
                for(std::size_t j=0;j<rest;++j)for(std::size_t i=0;i<count;++i)permutation.push_back(raw_to_canonical[permuted[i*rest+j]]);
                lifted.emplace_back(flow,runtime.indices(permutation),runtime.indices(inverse_indices(permutation)));
            }
        }
        result->waiting=std::make_shared<NoJumpFlow>(context.lock()->runtime,dimension,std::move(lifted));
        if(!result->waiting->useful())return {};
        result->restore=runtime.indices(canonical_to_raw);
        for(std::size_t channel=0;channel<jumps.size();++channel){std::vector<Generator::ProductOperator> terms;
            for(std::size_t row=0;row<jumps[channel].size();++row){std::vector<std::optional<OperatorAction>> actions;
                for(std::size_t k=0;k<partition.size();++k){const auto& part=jumps[channel][row].parts[k];
                    if(part->operation=="identity"){actions.emplace_back();continue;}
                    if(positions[k].size()==partition[k].numeric_dim()){actions.emplace_back(context.lock()->action(part));continue;}
                    auto entries=structure::sparse_coordinates(part,[&](const Expr& scalar){return context.lock()->scalar(scalar);});if(!entries)return {};
                    std::unordered_map<std::size_t,std::size_t> lookup;for(std::size_t i=0;i<positions[k].size();++i)lookup.emplace(positions[k][i],i);
                    structure::SparseEntries reduced;for(const auto& [ij,value]:*entries){const auto a=lookup.find(ij.first),b=lookup.find(ij.second);if(a!=lookup.end()&&b!=lookup.end())reduced.emplace(std::make_pair(a->second,b->second),value);}
                    actions.emplace_back(sparse_action(runtime,positions[k].size(),positions[k].size(),reduced));
                }
                const auto [coefficient,root]=jump_weights[channel][row];terms.emplace_back(coefficient,root,std::move(actions));
            }
            result->channels.push_back(std::move(terms));
        }
        // Prepare only this selected numerical generator. A factored model does
        // not build the unused full joint generator before its local flows.
        result->core=selected->core(false);
        return result;
    }
    std::shared_ptr<Selection> selection(const ProductView& view){
        auto supports=input_supports(view);
        for(auto it=input_selections.begin();it!=input_selections.end();){
            auto plan=it->selection.lock();
            if(!plan){support_entries-=it->entries;it=input_selections.erase(it);continue;}
            bool same=it->supports.size()==supports.size();
            if(same)for(std::size_t i=0;i<supports.size();++i)
                same=same&&(supports[i]==it->supports[i]||*supports[i]==*it->supports[i]);
            if(same)return plan;
            ++it;
        }
        const auto selected=coordinates(supports);
        auto found=selections.find(selected);
        auto result=found==selections.end()?prepare(selected):found->second;
        if(found!=selections.end()&&!result)return {};
        if(!result){std::vector<std::vector<Index>> full;for(const auto& space:partition){std::vector<Index> indices(space.numeric_dim());std::iota(indices.begin(),indices.end(),0);full.push_back(std::move(indices));}if(full!=selected)result=prepare(full);}
        if(found==selections.end()){
            if(selections.size()>=8)selections.erase(selections.begin());
            selections.emplace(selected,result);
        }
        // Retain coordinate metadata only, never an input expression or state
        // array. A weak plan reference cannot extend an evicted numerical plan.
        std::size_t entries=0;for(const auto& support:supports)entries+=support->entries.size();
        constexpr std::size_t limit=65536;
        if(result&&entries<=limit){
            while(!input_selections.empty()&&(input_selections.size()>=8||support_entries+entries>limit)){
                support_entries-=input_selections.front().entries;input_selections.pop_front();
            }
            input_selections.push_back({std::move(supports),result,entries});support_entries+=entries;
        }
        return result;
    }
};
ProductTrajectory::ProductTrajectory(const std::shared_ptr<Kernel>& kernel):impl_(std::make_unique<Impl>(kernel)){}
ProductTrajectory::~ProductTrajectory()=default;
Expr ProductTrajectory::apply(const Expr& state,const EvolutionOptions& options,UniformCallback uniform,JumpObserver observe){
    auto& plan=*impl_;if(!plan.usable)return {};
    ProductPartition partition;for(const auto& space:plan.partition)partition.emplace_back(Space::unit(),space);
    const auto view=product_terms(state,partition);if(!view||!view->profitable()||!validate_products(*plan.context.lock(),*view,state,true))return {};
    const auto selection=plan.selection(*view);if(!selection)return {};
    auto kernel=plan.original.lock();if(!kernel)return {};
    auto selected=selection->reduced ? selection->reduced : kernel;
    auto context_owner=plan.context.lock();if(!context_owner)return {};
    auto& context=*context_owner;auto& runtime=*context.runtime;
    std::vector<Complex> coefficients;std::vector<std::vector<Array>> terms;
    std::map<std::pair<std::uint64_t,std::size_t>,Array> prepared;
    {std::lock_guard lock(runtime.mutex);
        for(const auto& row:view->terms){coefficients.push_back(context.scalar(row.coefficient));std::vector<Array> local;
            for(std::size_t k=0;k<row.parts.size();++k){const auto key=std::make_pair(row.parts[k]->id,k);auto it=prepared.find(key);if(it==prepared.end()){auto data=context.resident(row.parts[k]);auto value=gather(runtime,data,selection->positions[k],selection->positions[k].size());it=prepared.emplace(key,value).first;}local.push_back(it->second);}
            terms.push_back(std::move(local));
        }
    }
    std::optional<Array> dense;
    for(const auto& [start,duration]:intervals(options)){
        const auto requested=selected->options(solver_options(options,start,duration),true);
        if(dense)dense=selection->core->once(*dense,requested,false,uniform,selection->waiting.get(),observe);
        else std::tie(coefficients,terms,dense)=selection->core->once_factored(std::move(coefficients),std::move(terms),requested,
            selection->flows,selection->restore,plan.scalars.instructions,selection->channels,plan.scalars.callbacks,uniform,selection->waiting.get(),observe);
    }
    if(dense){std::lock_guard lock(runtime.mutex);auto data=retained(runtime,*dense,selection->joint,state->target.numeric_dim(),1);return context.buffer(data,Space::unit(),state->target,true,false,storage_info(state).single_history,data.support());}
    std::vector<ProductTerm> rows;
    for(std::size_t i=0;i<terms.size();++i){std::vector<Expr> local;
        for(std::size_t k=0;k<terms[i].size();++k){std::lock_guard lock(runtime.mutex);auto data=retained(runtime,terms[i][k],selection->positions[k],plan.partition[k].numeric_dim(),1);local.push_back(context.buffer(data,Space::unit(),plan.partition[k],false,false,storage_info(state).single_history,data.support()));}
        rows.push_back({numeric_scalar(coefficients[i]),std::move(local)});
    }
    return product_expression({Space::unit(),state->target,partition,std::move(rows)});
}
Expr try_product_evolution(std::shared_ptr<Context> context,const Expr& state,bool pure,bool positive,
    const Space& space,const std::vector<Expr>& coherent,const std::vector<Expr>& channels,const EvolutionOptions& options,
    bool sampled,const std::vector<Index>& silent,UniformCallback uniform,JumpObserver observe,bool normalize){
    if(context->backend!="native"&&context->backend!="cuda")return {};
    auto roots=coherent;roots.insert(roots.end(),channels.begin(),channels.end());roots.push_back(state);
    ContextTransaction transaction(*context,roots);
    if(sampled){
        if(!pure)return {};
        const auto initial=product_terms(state);if(!initial||!initial->profitable())return {};
        auto kernel=prepare_kernel(context,space,coherent,channels);
        std::lock_guard lock(context->runtime->mutex);
        if(!kernel->product_trajectory)kernel->product_trajectory=std::make_shared<ProductTrajectory>(kernel);
        return kernel->product_trajectory->apply(state,options,std::move(uniform),std::move(observe));
    }
    auto models=independent_models(space,coherent,channels);if(models.size()<2)return {};
    auto view=product_terms(state,state_partition(models,pure));
    if(!view){const auto natural=product_terms(state);if(!natural)return {};models=coarsened_models(models,natural->groups);if(models.size()<2)return {};view=product_terms(state,state_partition(models,pure));}
    if(!view||!view->profitable(normalize,normalize))return {};
    try{for(const auto& model:models)if(!model.coherent.empty()||!model.channels.empty())prepare_kernel(context,model.space,model.coherent,model.channels)->verified_hamiltonian();}
    catch(const std::invalid_argument& error){if(std::string(error.what()).find("Hamiltonian must be Hermitian")==std::string::npos)throw;return {};}
    if(normalize&&!validate_products(*context,*view,state,pure,positive))return {};
    const bool density_output=!pure||!channels.empty();
    if(pure&&density_output){const auto projected=make_expression("compose",{state,adjoint_expression(state)},space,space);view=product_terms(projected,partition_of(models));if(!view||!view->profitable(false))return {};}
    std::map<std::pair<std::uint64_t,std::size_t>,Expr> memo;std::vector<ProductTerm> rows;
    for(const auto& row:view->terms){std::vector<Expr> parts;
        for(std::size_t k=0;k<models.size();++k){const auto key=std::make_pair(row.parts[k]->id,k);auto it=memo.find(key);
            if(it==memo.end()){std::vector<Index> selected;for(std::size_t j=0;j<models[k].ids.size();++j)if(std::find(silent.begin(),silent.end(),models[k].ids[j])!=silent.end())selected.push_back(j);
                it=memo.emplace(key,local_evolution(context,row.parts[k],models[k],options,!density_output,selected)).first;
            }parts.push_back(it->second);
        }
        rows.push_back({context->transfer(row.coefficient),std::move(parts)});
    }
    ProductPartition actual;for(const auto& part:rows[0].parts)actual.emplace_back(part->source,part->target);
    ProductView result{density_output ? space : Space::unit(),space,std::move(actual),std::move(rows)};
    if(normalize){
        const auto state_budget=state_tolerance(space,context->runtime->fp32);
        const double size=std::sqrt(result.full_elements().convert_to<double>());
        const double tolerance=std::min(.05,std::max(state_budget,32*(options.rtol+size*options.atol)));
        const auto weight=unit_weight(density_output ? trace_products(*context,result) : inner_products(*context,result,result,true),tolerance,!density_output);
        return product_expression(*scaled_products(result,density_output ? 1/weight : 1/std::sqrt(weight)));
    }
    return product_expression(result);
}
} // namespace hb::execution
