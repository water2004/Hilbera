#include "execution/products.hpp"
#include "execution/contractions.hpp"
#include "structure/properties.hpp"
#include "execution/operations.hpp"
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
#include <unordered_set>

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
    if(!terms.empty()&&std::all_of(terms.begin(),terms.end(),[](const auto& term){return term->operation=="identity";})){
        if(terms.size()==1)return terms.front();
        std::vector<Space> spaces;for(const auto& term:terms)spaces.push_back(term->source);
        return identity_expression(tensor_product(spaces));
    }
    Expr result;
    for(const auto& term:terms)result=result ? tensor_expression(result,term) : term;
    return result ? result : one();
}
ProductTerm composed(const std::vector<Expr>& left,const std::vector<Expr>& right,
                     std::map<std::pair<std::uint64_t,std::uint64_t>,Expr>& memo){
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
        Expr value;
        if(x==one()||x->operation=="identity")value=y;
        else if(y==one()||y->operation=="identity")value=x;
        else{
            const auto key=std::make_pair(x->id,y->id);auto found=memo.find(key);
            if(found==memo.end())found=memo.emplace(key,make_expression("compose",{x,y},y->source,x->target)).first;
            value=found->second;
        }
        if(value->scalar())result.coefficient=product_coefficient(result.coefficient,value);
        else result.parts.push_back(value);
    }
    return result;
}
class ProductReader{
    std::size_t limit_;
    std::vector<Identities> local_groups_;
    std::unordered_map<std::uint64_t,std::vector<ProductTerm>> memo_;
    std::unordered_map<std::uint64_t,Expr> adjoints_;
    std::map<std::pair<std::uint64_t,std::uint64_t>,Expr> compositions_;
    void bounded(const std::vector<ProductTerm>& rows){
        std::size_t count=0;for(const auto& row:rows)count+=1+row.parts.size();
        if(rows.size()>limit_||count>reference_budget)throw Unfactored{};
    }
    std::vector<ProductTerm> cross(const std::vector<ProductTerm>& a,const std::vector<ProductTerm>& b,bool compose){
        if(b.size()&&a.size()>limit_/b.size())throw Unfactored{};
        std::vector<ProductTerm> result;result.reserve(a.size()*b.size());
        for(const auto& left:a)for(const auto& right:b){
            auto coefficient=product_coefficient(left.coefficient,right.coefficient);
            if(compose){auto term=composed(left.parts,right.parts,compositions_);term.coefficient=product_coefficient(coefficient,term.coefficient);result.push_back(std::move(term));}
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
            result=read(args[0]);for(auto& row:result){row.coefficient=adjoint_expression(row.coefficient);for(auto& part:row.parts){
                if(part->operation=="identity")continue;
                auto found=adjoints_.find(part->id);
                if(found==adjoints_.end())found=adjoints_.emplace(part->id,adjoint_expression(part)).first;
                part=found->second;
            }}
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
    if(auto outer=structure::outer_products(expr);outer&&outer->profitable()){
        // The mathematical view knows physical vector dimensions. Runtime
        // cost must instead retain any proved compact coordinates already
        // owned by those vectors, and charge shared factors only once.
        BigInt count=0;std::set<std::uint64_t> seen;
        for(const auto& term:outer->terms)for(const auto& vector:{term.left,term.right})
            if(seen.insert(vector->id).second)count+=stored_elements(vector);
        return count;
    }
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

// A view contains only immutable mathematical operands. Keep it independent
// of Runtime, but bound both metadata and the arrays retained through those
// operands. Callback-bearing roots are excluded so this cache cannot hide a
// Python GC edge. Weak roots and the containment check prevent a view from
// keeping its own lookup key alive, including an opaque joint operand.
class ProductCache {
    struct Entry {
        std::weak_ptr<const Expression> root;
        bool natural_known=false;
        ProductPtr natural;
        std::vector<std::pair<ProductPartition,ProductPtr>> aligned;
        std::size_t bytes=0;
        std::uint64_t used=0;
    };
    static constexpr std::size_t byte_limit=16u*1024*1024,entry_limit=256;
    std::unordered_map<std::uint64_t,Entry> entries_;
    std::size_t bytes_=0;
    std::uint64_t clock_=0;
    static bool cacheable(const Expr& root,const ProductPtr& view) {
        if(root->owns_callback)return false;
        if(!view)return true;
        auto pending=dependencies(*view);std::unordered_set<std::uint64_t> seen;
        while(!pending.empty()) {
            auto node=std::move(pending.back());pending.pop_back();
            if(node==root)return false;
            if(!seen.insert(node->id).second)continue;
            pending.insert(pending.end(),node->children.begin(),node->children.end());
        }
        return true;
    }
    static std::size_t cost(const Expr& root,const Entry& entry) {
        std::size_t references=0;
        auto count=[&](const ProductPtr& view) {if(view)for(const auto& row:view->terms)references+=1+row.parts.size();};
        count(entry.natural);for(const auto& item:entry.aligned)count(item.second);
        const auto storage=state_storage_info(root);
        return sizeof(Entry)+256*references+storage.metadata_bytes+storage.resident_bytes+storage.host_bytes+storage.coordinate_bytes;
    }
    void erase(std::unordered_map<std::uint64_t,Entry>::iterator found) {
        bytes_-=found->second.bytes;entries_.erase(found);
    }
public:
    std::pair<bool,ProductPtr> find(const Expr& root,const ProductPartition& partition) {
        auto found=entries_.find(root->id);
        if(found==entries_.end())return {false,{}};
        if(found->second.root.lock()!=root){erase(found);return {false,{}};}
        auto& entry=found->second;entry.used=++clock_;
        if(partition.empty())return {entry.natural_known,entry.natural};
        if(entry.natural&&entry.natural->groups==partition)return {true,entry.natural};
        for(const auto& item:entry.aligned)if(item.first==partition)return {true,item.second};
        return {false,{}};
    }
    void put(const Expr& root,const ProductPartition& partition,const ProductPtr& view) {
        if(!cacheable(root,view))return;
        auto& entry=entries_[root->id];bytes_-=entry.bytes;entry.root=root;entry.used=++clock_;
        if(partition.empty()){entry.natural_known=true;entry.natural=view;}
        else {
            auto found=std::find_if(entry.aligned.begin(),entry.aligned.end(),[&](const auto& item){return item.first==partition;});
            if(found!=entry.aligned.end())found->second=view;
            else {if(entry.aligned.size()>=4)entry.aligned.erase(entry.aligned.begin());entry.aligned.emplace_back(partition,view);}
        }
        entry.bytes=cost(root,entry);bytes_+=entry.bytes;
        // Reclamation is charged to insertion/growth, never a cache hit.
        for(auto it=entries_.begin();it!=entries_.end();) {
            if(it->second.root.expired()){auto stale=it++;erase(stale);}else ++it;
        }
        while(entries_.size()>entry_limit||bytes_>byte_limit) {
            auto oldest=std::min_element(entries_.begin(),entries_.end(),[](const auto& a,const auto& b){return a.second.used<b.second.used;});
            erase(oldest);
        }
    }
};
ProductCache& product_cache(){thread_local ProductCache cache;return cache;}
}
Expr product_coefficient(const Expr& a,const Expr& b){
    if(a==one()||(a->operation=="scalar"&&a->value==Complex(1)))return b;
    if(b==one()||(b->operation=="scalar"&&b->value==Complex(1)))return a;
    if(a->operation=="numeric_scalar"&&b->operation=="numeric_scalar") {
        const auto value=a->value*b->value;
        if(finite(value)&&(value!=Complex{}||a->value==Complex{}||b->value==Complex{}))return numeric_scalar(value);
    }
    // Repeated normalization must not retain the history of numerical scale
    // nodes. Consolidate only computed positive-real prefixes; the original
    // exact coefficient DAG remains intact and rounded zero stays unproved.
    auto positive_scale=[](const Expr& value){return value->operation=="numeric_scalar"&&
        value->value.real()>0&&value->value.imag()==0&&!std::signbit(value->value.imag());};
    if(positive_scale(a)&&b->operation=="mul"&&positive_scale(b->children[0])) {
        const double scale=a->value.real()*b->children[0]->value.real();
        if(std::isfinite(scale)&&scale>0)
            return make_expression("mul",{numeric_scalar(scale),b->children[1]},Space::unit(),Space::unit());
    }
    return make_expression("mul",{a,b},Space::unit(),Space::unit());
}
BigInt ProductView::elements()const{
    std::lock_guard lock(costs_mutex_);
    if(!elements_){std::set<std::uint64_t> seen;BigInt count=0;for(const auto& row:terms)for(const auto& part:row.parts)if(seen.insert(part->id).second)count+=stored_elements(part);elements_=std::move(count);}
    return *elements_;
}
BigInt ProductView::full_elements()const{return source.dim()*target.dim();}
BigInt ProductView::gram_work()const{
    std::lock_guard lock(costs_mutex_);
    if(gram_work_)return *gram_work_;
    BigInt work=0;
    for(std::size_t axis=0;axis<groups.size();++axis){
        BigInt maximum=0;
        for(const auto& row:terms){const auto& part=row.parts[axis];BigInt count;
            if(auto outer=structure::outer_products(part);outer&&outer->profitable(true))count=outer->gram_work();
            else if(part->operation=="buffer")count=stored_elements(part);
            else{auto support=structure::expression_support(part);count=!support||support->unknown ? part->source.dim()*part->target.dim() : BigInt(support->entries.size());}
            if(count>maximum)maximum=count;
        }
        work+=maximum;
    }
    gram_work_=BigInt(terms.size())*terms.size()*work;return *gram_work_;
}
bool ProductView::profitable(bool gram,bool dispatch)const{
    const BigInt visits=dispatch ? BigInt(1)+terms.size()*groups.size() : BigInt(1);
    return groups.size()>1&&elements()<full_elements()&&(!gram||gram_work()*visits<full_elements());
}
bool ProductView::preserves(const ProductView& input)const{
    return groups.size()>1&&terms.size()<=input.terms.size();
}
ProductPtr product_terms(const Expr& input,const ProductPartition& partition){
    const auto expr=resolve_ambient(input);
    const auto& op=expr->operation;
    if(op=="array"||op=="buffer"||op=="csr"||op=="basis"||op=="indices"||op=="include"||op=="zero")return {};
    if(auto [known,view]=product_cache().find(expr,partition);known)return view;
    if(partition.empty()&&factors(expr->source).size()<2&&factors(expr->target).size()<2)return {};
    ProductPtr result;
    try{ProductReader reader(expr,partition);result=aligned(expr->source,expr->target,reader.read(expr),partition);}
    catch(const Unfactored&){}
    product_cache().put(expr,partition,result);return result;
}
ProductPtr align_products(const ProductView& view,const ProductPartition& partition){try{return aligned(view.source,view.target,view.terms,partition);}catch(const Unfactored&){return {};}}
Expr product_expression(const ProductView& view,MathematicalProperties properties){
    Expr result;
    for(const auto& row:view.terms){auto term=product(row.parts);if(row.coefficient!=one())term=make_expression("scale",{row.coefficient,term},term->source,term->target);result=result ? make_expression("add",{result,term},view.source,view.target) : term;}
    auto output=with_scope(result ? result : make_expression("zero",{},view.source,view.target));
    // Attach the operation's evidence before publishing this immutable root.
    // Later language wrapping must keep the same product/validation cache key.
    output=with_properties(output,properties);
    product_cache().put(output,{},std::make_shared<ProductView>(view));
    return output;
}
Expr resident_products(Context& context,const ProductView& view){
    ContextTransaction transaction(context,dependencies(view));
    std::unordered_map<std::uint64_t,Expr> prepared;std::vector<ProductTerm> rows;
    for(const auto& row:view.terms){std::vector<Expr> local;
        for(const auto& part:row.parts){auto it=prepared.find(part->id);if(it==prepared.end()){
            // Spectators and shared resident leaves remain the same immutable
            // numerical fact. Only an actual local expression is evaluated.
            auto expression=part->operation=="buffer" ? context.transfer(part) : Expr{};
            if(!expression)if(auto outer=structure::outer_products(part);outer&&outer->profitable())
                expression=structure::evaluated_properties(resident_outer(context,*outer,part),part);
            if(!expression){auto data=context.resident(part);expression=context.buffer(data,part->source,part->target,false,false,storage_info(part).single_history,structure::expression_support(part));expression=structure::evaluated_properties(expression,part);}
            it=prepared.emplace(part->id,expression).first;
        }local.push_back(it->second);}
        rows.push_back({context.transfer(row.coefficient),std::move(local)});
    }
    return product_expression({view.source,view.target,view.groups,std::move(rows)});
}
ProductInnerResult checked_inner_products(Context& context,const ProductView& initial_a,const ProductView& initial_b,bool same){
    if(initial_a.source!=initial_b.source||initial_a.target!=initial_b.target)throw std::invalid_argument("factor inner product requires equal endpoints");
    auto roots=dependencies(initial_a);auto right_roots=dependencies(initial_b);
    roots.insert(roots.end(),right_roots.begin(),right_roots.end());
    ContextTransaction transaction(context,roots);
    ProductPtr aligned_a,aligned_b;
    const auto* a=&initial_a;const auto* b=&initial_b;
    if(a->groups!=b->groups){std::tie(aligned_a,aligned_b)=common(initial_a,initial_b);a=aligned_a.get();b=aligned_b.get();}
    std::unordered_map<std::uint64_t,Resident> prepared;
    auto value=[&](const Expr& expression)->const Resident& {
        auto found=prepared.find(expression->id);
        if(found==prepared.end())found=prepared.emplace(expression->id,context.resident(expression)).first;
        return found->second;
    };
    std::vector<Complex> ca,cb;
    for(const auto& row:a->terms)ca.push_back(context.scalar(row.coefficient));
    if(!same)for(const auto& row:b->terms)cb.push_back(context.scalar(row.coefficient));
    const auto& right_coefficients=same?ca:cb;
    std::map<std::pair<std::uint64_t,std::uint64_t>,ContractionResult> overlaps;
    std::vector<Complex> terms;
    long double rounding=0;
    for(std::size_t i=0;i<a->terms.size();++i)for(std::size_t j=0;j<b->terms.size();++j){
        Complex coefficient=std::conj(ca[i])*right_coefficients[j];double error=0;
        for(std::size_t k=0;k<a->groups.size();++k){
            const auto& left=a->terms[i].parts[k];const auto& right=b->terms[j].parts[k];
            auto key=std::make_pair(left->id,right->id);auto found=overlaps.find(key);
            if(found==overlaps.end()){
                auto contracted=checked_outer_inner(context,left,right,left==right);
                const auto local=contracted?*contracted:ContractionResult{inner(*context.runtime,value(left),value(right)),0,true};
                found=overlaps.emplace(key,local).first;
            }
            const auto& local=found->second;
            error=error*(std::abs(local.value)+local.error)+std::abs(coefficient)*local.error;
            coefficient*=local.value;
        }
        rounding+=error;
        terms.push_back(coefficient);
    }
    const auto result=compensated_sum(terms);long double magnitude=0;for(const auto& term:terms)magnitude+=std::abs(term);
    const auto epsilon=std::ldexp(1.,context.runtime->fp32 ? -23 : -52);
    const bool reliable=finite(result)&&std::all_of(terms.begin(),terms.end(),[](Complex term){return finite(term);})&&
        std::isfinite(rounding)&&!(same&&(magnitude||rounding)&&result.real()<=64*epsilon*magnitude+rounding);
    return {result,reliable,double(64*epsilon*magnitude+rounding)};
}
Complex inner_products(Context& context,const ProductView& a,const ProductView& b,bool same){
    const auto result=checked_inner_products(context,a,b,same);
    if(result.reliable)return result.value;
    const auto left=context.dense(product_expression(a));const auto right=same ? left : context.dense(product_expression(b));
    std::lock_guard lock(context.runtime->mutex);
    return runtime_ops::dot(*context.runtime,left,right);
}
ProductInnerResult checked_trace_products(Context& context,const ProductView& view){
    if(view.source!=view.target)throw std::invalid_argument("factor trace requires an endomorphism");
    ContextTransaction transaction(context,dependencies(view));std::vector<Complex> terms;
    std::unordered_map<std::uint64_t,ContractionResult> traces;
    long double rounding=0,magnitude=0;
    for(const auto& row:view.terms){
        auto weight=context.scalar(row.coefficient);double error=0;
        for(const auto& part:row.parts){const auto id=part->id;auto found=traces.find(id);if(found==traces.end()){
            auto contracted=checked_outer_trace(context,part);
            found=traces.emplace(id,contracted?*contracted:ContractionResult{trace(*context.runtime,context.resident(part)),0,true}).first;
        }const auto& local=found->second;
            error=error*(std::abs(local.value)+local.error)+std::abs(weight)*local.error;
            weight*=local.value;
        }
        terms.push_back(weight);rounding+=error;magnitude+=std::abs(weight);
    }
    const auto result=compensated_sum(terms);
    const double error=double(rounding+32*std::numeric_limits<double>::epsilon()*magnitude);
    return {result,finite(result)&&std::isfinite(error),error};
}
Complex trace_products(Context& context,const ProductView& view){return checked_trace_products(context,view).value;}
std::optional<Complex> factor_inner(Context& context,const Expr& left,const Expr& right){
    ContextTransaction transaction(context,std::vector<Expr>{left,right});
    auto a=product_terms(left),b=left==right ? a : product_terms(right);
    if(a&&b&&(a->terms.size()==1||a->profitable())&&(b->terms.size()==1||b->profitable()))return inner_products(context,*a,*b,left==right);
    if(auto result=checked_outer_inner(context,left,right,left==right)){
        if(result->reliable)return result->value;
        if(left->source.dim()*left->target.dim()*(context.runtime->fp32?8:16)>8u*1024*1024)
            throw std::length_error("outer-product contraction is numerically unresolved within the materialization budget");
        return inner(*context.runtime,context.resident(left),context.resident(right));
    }
    return {};
}
std::optional<Complex> factor_trace(Context& context,const Expr& expr){
    auto view=product_terms(expr);
    if(view&&(view->terms.size()==1||view->profitable(false)))return trace_products(context,*view);
    if(auto result=checked_outer_trace(context,expr))return result->value;
    return {};
}
std::optional<Complex> factor_scalar(Context& context,const Expr& expr){if(expr->operation!="compose"||!expr->scalar()||!expr->children[0]->target.is_unit()||!expr->children[1]->source.is_unit())return {};return factor_inner(context,adjoint_expression(expr->children[0]),expr->children[1]);}
Expr factor_action(Context& context,const Expr& operation,const Expr& state){
    if(operation->source!=state->target)return {};
    ContextTransaction transaction(context,std::vector<Expr>{operation,state});
    auto expr=make_expression("compose",{operation,state},state->source,operation->target);auto view=product_terms(expr);
    const auto input=product_terms(state);
    const bool retained=view&&view->groups.size()>1&&
        (view->terms.size()==1||(input&&view->preserves(*input))||view->profitable());
    if(retained)return resident_products(context,*view);
    if(state->source.is_unit())if(auto outer=structure::outer_products(operation);outer&&outer->profitable())
        return outer_action(context,*outer,state);
    if(auto outer=structure::outer_products(expr);outer&&outer->profitable())return resident_outer(context,*outer);
    return {};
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
    auto view=product_terms(combined),input=product_terms(projected);
    const bool retained=view&&view->groups.size()>1&&
        (view->terms.size()==1||(input&&view->preserves(*input))||view->profitable(false));
    if(retained)return resident_products(context,*view);
    if(auto outer=structure::outer_products(combined);outer&&outer->profitable())return resident_outer(context,*outer);
    return {};
}
namespace {
using NormalizedLeaves=std::unordered_map<std::uint64_t,std::pair<double,Expr>>;
Expr normalized_product(Context& context,const Expr& state,double weight,bool pure,NormalizedLeaves& prepared){
    if(!std::isfinite(weight)||weight<=0)throw std::invalid_argument("cannot normalize a zero or nonfinite branch");
    auto view=product_terms(state);
    if(!view){
        if(auto outer=structure::outer_products(state);outer&&outer->profitable())
            return scale_expression(resident_outer(context,*outer),numeric_scalar(pure?1/std::sqrt(weight):1/weight));
        return {};
    }
    ContextTransaction transaction(context,state);
    const double denominator=(pure ? .5 : 1)*std::log(weight),max_scale=context.runtime->fp32 ? std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
    std::vector<ProductTerm> rows;
    for(std::size_t i=0;i<view->terms.size();++i){const auto coefficient=context.scalar(view->terms[i].coefficient);double logarithm=coefficient==Complex{} ? 0 : std::log(std::abs(coefficient))-denominator;std::vector<Expr> local;
        for(std::size_t j=0;j<view->groups.size();++j){const auto part=view->terms[i].parts[j];auto it=prepared.find(part->id);if(it==prepared.end()){
            if(auto outer=structure::outer_products(part);outer&&outer->profitable(true)) {
                const auto checked=checked_outer_inner(context,part,part,true);
                if(checked&&checked->reliable) {
                    const double norm=std::sqrt(std::max(0.,checked->value.real()));
                    auto expression=resident_outer(context,*outer);
                    if(norm&&norm!=1)expression=scale_expression(expression,numeric_scalar(1/norm));
                    it=prepared.emplace(part->id,std::make_pair(norm,std::move(expression))).first;
                }
            }
            if(it==prepared.end()){
            auto value=context.resident(part);
            // A previously validated resident spectator need not be rescaled
            // to correct its last-bit norm. Keeping its values unchanged also
            // keeps its original numerical norm in the full Gram probability.
            const double norm=validated_buffer(context,part) ? 1. :
                std::sqrt(std::max(0.,inner(*context.runtime,value,value).real()));
            if(norm&&norm!=1){if(norm<1/max_scale){double step=1/std::sqrt(norm);value=scaled(*context.runtime,scaled(*context.runtime,value,step),step);}else value=scaled(*context.runtime,value,1/norm);}
            auto leaf=norm==1&&part->operation=="buffer" ? context.transfer(part) :
                context.buffer(value,part->source,part->target,false,false,
                               storage_info(part).single_history,structure::expression_support(part));
            it=prepared.emplace(part->id,std::make_pair(norm,std::move(leaf))).first;
            }
        }local.push_back(it->second.second);if(it->second.first)logarithm+=std::log(it->second.first);}
        const Complex balanced=coefficient==Complex{} ? Complex{} : coefficient/std::abs(coefficient)*std::exp(logarithm);
        rows.push_back({numeric_scalar(balanced),std::move(local)});
    }
    return product_expression({view->source,view->target,view->groups,std::move(rows)});
}
}
Expr factor_normalized(Context& context,const Expr& state,double weight,bool pure){
    NormalizedLeaves prepared;
    return normalized_product(context,state,weight,pure,prepared);
}
std::vector<Expr> factor_normalized_branches(Context& context,const std::vector<Expr>& states,double weight,bool pure){
    // A coarse outcome retains distinct Kraus amplitudes. Rebalancing their
    // common local leaves once preserves exact sharing without identifying
    // different numerical arrays or treating the amplitudes as one channel.
    NormalizedLeaves prepared;std::vector<Expr> result;
    for(const auto& state:states){
        const auto view=product_terms(state);
        const auto outer=structure::outer_products(state);
        result.push_back((view&&view->groups.size()>1)||(outer&&outer->profitable()) ?
            normalized_product(context,state,weight,pure,prepared) : Expr{});
    }
    return result;
}
Expr factor_partial_trace(Context& context,const Expr& state,const Space& over,bool pure){
    ContextTransaction transaction(context,state);
    auto projected=pure ? make_expression("compose",{state,adjoint_expression(state)},state->target,state->target) : state;
    auto initial=product_terms(state);
    if(!initial||initial->groups.size()<2) {
        const auto kept=tensor_quotient(state->target,over);
        if(kept.is_empty())return {};
        if(kept.is_unit()){if(auto value=factor_trace(context,projected))return numeric_scalar(*value);return {};}
        if(auto outer=structure::outer_products(projected);outer&&outer->profitable())
            return outer_partial_trace(context,*outer,kept,over);
        return {};
    }
    auto view=product_terms(projected);if(!view)return {};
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
                    else if(auto contracted=factor_trace(context,part))value=numeric_scalar(*contracted);
                    else{auto data=context.resident(part);std::lock_guard lock(context.runtime->mutex);value=numeric_scalar(trace(*context.runtime,data));}
                }else{
                    std::vector<Space> selected;for(const auto& factor:factors(over))if(subset(factor.identities(),active_ids))selected.push_back(factor);
                    const auto local_over=tensor_product(selected);Identities shared;std::set_intersection(active_ids.begin(),active_ids.end(),discarded.begin(),discarded.end(),std::back_inserter(shared));
                    if(local_over.identities()!=shared)return {};
                    const auto rest=tensor_quotient(part->target,local_over);if(rest.is_empty())return {};
                    if(auto outer=structure::outer_products(part);outer&&outer->profitable())
                        value=outer_partial_trace(context,*outer,rest,local_over);
                    if(!value){
                        auto data=context.partial_trace(context.resident(part),part->target,rest,local_over,false);
                        value=context.buffer(data,rest,rest,false,false,storage_info(part).single_history,
                            structure::traced_relation(part,rest,local_over,false));
                    }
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
    if(known_valid_state(context,original,pure))return true;
    if(!pure)validate_density_factors(context,original);
    const bool single=context.runtime->fp32||storage_info(original).single_history;
    const double tolerance=state_tolerance(view.target,single);
    if(pure){unit_weight(inner_products(context,view,view,true),tolerance,true);remember_valid_state(context,original,pure);return true;}
    const auto trace_check=checked_trace_products(context,view);
    if(!trace_check.reliable||std::abs(trace_check.value-Complex{1})+trace_check.error>tolerance)return false;
    if(positive&&!precision_changed(context,original)){remember_valid_state(context,original,pure);return true;}
    if(view.terms.size()!=1)return false;
    const auto data=values(context,view);
    std::lock_guard lock(context.runtime->mutex);
    for(std::size_t i=0;i<data.terms[0].size();++i){
        const auto& part=data.terms[0][i];
        const auto weight=trace(*context.runtime,part);if(weight==Complex{})return false;
        try{validate(*context.runtime,scaled(*context.runtime,part,Complex(1)/weight),false,true,state_tolerance(view.terms[0].parts[i]->target,single));}
        catch(const std::invalid_argument&){return false;}
    }
    remember_valid_state(context,original,pure);return true;
}
} // namespace hb::execution

#include "execution/model_plan.hpp"

namespace hb::execution {
namespace {
MathematicalProperties normalized_properties(bool pure) {
    MathematicalProperties p;p.normalized=PropertyEvidence::validated;
    if(pure)p.isometry=PropertyEvidence::validated;
    else {p.density=true;p.positive=p.hermitian=PropertyEvidence::validated;}
    return p;
}
struct LocalModel{
    Space space;
    std::vector<Expr> coherent,channels;
    std::vector<std::size_t> ids;
    std::shared_ptr<Kernel> kernel;
};
std::vector<LocalModel> independent_models(const PreparedModel& prepared){
    const auto& space=prepared.full->space;
    const auto& coherent=prepared.full->coherent;const auto& channels=prepared.full->channels;
    std::vector<LocalModel> result;
    if(coherent.empty()&&channels.empty()){for(const auto& part:factors(space))result.push_back({part,{},{},{}});return result;}
    // PreparedModel already resolved the same local/independent decomposition.
    // Reuse its operands, so repeated inputs also retain the local model keys.
    if(prepared.components.empty())return {};
    for(const auto& group:prepared.components)result.push_back({group.kernel->space,group.kernel->coherent,group.kernel->channels,group.channel_ids,group.kernel});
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
Options solver_options(const EvolutionOptions& options,double start,double duration){return {start,duration,options.rtol,options.atol,options.max_step,options.trajectory};}
Expr local_evolution(std::shared_ptr<Context> context,const Expr& state,const LocalModel& model,
                     const EvolutionOptions& options,bool pure,const std::vector<Index>& silent){
    if(model.coherent.empty()&&model.channels.empty())return context->transfer(state);
    if(!pure)return evolve_linear(context,state,model.space,model.coherent,model.channels,options,silent);
    auto kernel=model.kernel ? model.kernel : prepare_kernel(context,model.space,model.coherent,model.channels);
    const auto relations=structure::generator_relations(model.coherent,model.channels);
    const auto initial_support=structure::expression_support(state);
    auto proof=structure::amplitude_closure(relations,model.space.numeric_dim(),initial_support);
    // Kernel::restricted retains every channel target so forming L*L stays
    // correct. A deterministic no-jump OUTPUT instead follows only the drift:
    // jump destinations must not enlarge its exact amplitude support.
    const auto output_proof=model.channels.empty()?proof:relations?
        structure::amplitude_closure(model.space.numeric_dim(),initial_support,{relations->drift}):
        structure::unknown_relation();
    std::vector<Index> selected;
    if(proof&&!proof->unknown)for(const auto& [i,j]:proof->entries)selected.push_back(static_cast<Index>(i));
    std::sort(selected.begin(),selected.end());selected.erase(std::unique(selected.begin(),selected.end()),selected.end());
    auto reduced=!selected.empty()&&selected.size()<model.space.numeric_dim() ? kernel->restricted(selected) : std::shared_ptr<Kernel>{};
    auto data=context->resident(state);
    Array current;
    if(reduced){std::lock_guard lock(context->runtime->mutex);current=gather(*context->runtime,data,selected,selected.size());}
    else current=context->dense(state);
    for(const auto& [start,duration]:intervals(options)){
        auto active=reduced?reduced:kernel;
        const auto requested=solver_options(options,start,duration);
        if(model.channels.empty())current=active->coherent_state(current,requested);
        else {
            // Only the outer no-recycling branch requests a ket with losses.
            // Reuse the same waiting amplitude flow without a threshold or RNG.
            if(silent.size()!=model.channels.size())throw std::logic_error("outer amplitude propagation requires every recycling channel to be excluded");
            auto flow=active->waiting(duration);
            current=flow?flow->propagate(current,requested):
                active->core()->amplitude(current,active->options(requested,true));
        }
    }
    if(reduced){std::lock_guard lock(context->runtime->mutex);data=retained(*context->runtime,current,selected,model.space.numeric_dim(),1);}
    else {data=Resident(current);proof={};}
    if(output_proof&&!output_proof->unknown&&output_proof!=proof){
        std::vector<Index> coordinates;
        for(const auto& [i,j]:output_proof->entries)coordinates.push_back(static_cast<Index>(i));
        std::lock_guard lock(context->runtime->mutex);
        data=retained(*context->runtime,gather(*context->runtime,data,coordinates,coordinates.size()),
                      coordinates,model.space.numeric_dim(),1);
        proof=output_proof;
    }
    return context->buffer(data,Space::unit(),model.space,false,false,storage_info(state).single_history,proof);
}

Expr outer_amplitude_evolution(std::shared_ptr<Context> context,const Expr& state,const Space& space,
    const std::vector<Expr>& coherent,const std::vector<Expr>& channels,const EvolutionOptions& options,
    bool normalize,const std::shared_ptr<PreparedModel>& prepared,const std::vector<Index>& silent) {
    const bool lossy=!channels.empty();
    if(lossy){
        if(normalize||silent.size()!=channels.size())return {};
        for(std::size_t j=0;j<channels.size();++j)
            if(std::find(silent.begin(),silent.end(),Index(j))==silent.end())return {};
    } // Any remaining recycling can create genuinely new rank.
    const auto initial=structure::outer_products(state);
    if(!initial||!initial->profitable(true)||initial->terms.empty())return {};
    if(!prepared->full->verified_hamiltonian())return {};
    if(lossy&&!prepared->full->analysis->exact_hermitian_hamiltonian())return {};
    if(normalize)validate_expression(*context,state,false,
        established(structure::expression_properties(state).positive));
    // For a unitary U, ||d(U X U*)||F is controlled by the sum of the
    // outer-term norms, not by r separate residual decisions. Tighten the
    // ordinary amplitude solver by their amplification relative to ||X||F.
    // A severely cancelling representation returns to the existing full
    // density executor instead of accepting an unattainable factor tolerance.
    const auto logarithm=log_frobenius_norm(*context,state,8u<<20,NormBound::lower);
    double largest=-std::numeric_limits<double>::infinity();std::vector<double> scales;
    for(const auto& term:initial->terms) {
        const auto c=context->scalar(term.coefficient);if(!finite(c))return {};
        if(c==Complex{})return {}; // Rounded zero cannot remove a weighted term.
        const double maximum=std::max(std::abs(c.real()),std::abs(c.imag()));
        const auto value=std::log(maximum)+std::log(std::abs(c/maximum))+
            log_frobenius_norm(*context,term.left,8u<<20,NormBound::upper)+
            log_frobenius_norm(*context,term.right,8u<<20,NormBound::upper);
        // A finite coefficient can have an overflowing modulus. Every term
        // must enter the complete error budget, or this execution route must
        // decline; silently skipping an unrepresentable scale is unsafe.
        if(!std::isfinite(value))return {};
        largest=std::max(largest,value);scales.push_back(value);
    }
    if(!std::isfinite(largest)||!std::isfinite(logarithm))return {};
    double magnitude=0;for(auto value:scales)magnitude+=std::exp(value-largest);
    const auto log_budget=[&](double norm){
        const double relative=options.rtol>0?std::log(options.rtol)+norm:-std::numeric_limits<double>::infinity();
        const double absolute=options.atol>0?std::log(options.atol):-std::numeric_limits<double>::infinity();
        const double maximum=std::max(relative,absolute);
        return std::isfinite(maximum)?maximum+std::log(std::exp(relative-maximum)+std::exp(absolute-maximum)):maximum;
    };
    const double log_sum=largest+std::log(magnitude);
    // Form the ratio in log space: huge amplification and absolute budget
    // must not turn into inf/inf and accidentally accept the unadjusted rtol.
    double target=std::exp(log_budget(logarithm)-std::max(log_sum,logarithm)-std::log(8.));
    if(options.rtol>0)target=std::min(options.rtol,target);
    if(!std::isfinite(target)||target<8*runtime_ops::storage_epsilon(*context->runtime))return {};
    LocalModel model;model.space=space;model.coherent=coherent;model.channels=channels;model.kernel=prepared->full;
    const auto input=resident_outer(*context,*initial,state);
    const auto stages=intervals(options);
    target/=std::max(std::size_t(1),stages.size());
    Expr current;
    // Nonunitary propagation can increase cancellation relative to the final
    // object. After the first pass, allocate against that complete final norm
    // and repeat from the original state if necessary. An unattainable budget
    // returns to the existing density executor; no singular component is cut.
    for(unsigned attempt=0;attempt<(lossy?2u:1u);++attempt){
    if(target<8*runtime_ops::storage_epsilon(*context->runtime))return {};
    current=input;
    for(const auto& [start,duration]:stages) {
        auto view=structure::outer_products(current);if(!view)return {};
        EvolutionOptions stage=options;stage.start=start;stage.duration=duration;stage.segments={{start,duration}};
        stage.rtol=target;
        std::unordered_map<std::uint64_t,Expr> values;
        auto propagate=[&](const Expr& vector) {
            auto found=values.find(vector->id);
            if(found==values.end()) {
                auto local=stage;
                // Existing integrators require a positive absolute tolerance.
                // Allocate it from this vector's norm so zero components do
                // not demand impossible relative-only accuracy. Together with
                // rtol this costs at most two of the eight allocated shares.
                const auto absolute=std::exp(std::log(target)+log_frobenius_norm(*context,vector)-.5*std::log(double(space.numeric_dim())));
                // Subnormal budgets remain legitimate. Raising one to the
                // smallest normal value can violate the final weighted-object
                // budget by many orders of magnitude.
                if(!std::isfinite(absolute)||absolute<=0||(lossy&&absolute/16==0))return Expr{};
                local.atol=absolute;
                found=values.emplace(vector->id,local_evolution(context,vector,model,local,true,silent)).first;
            }
            return found->second;
        };
        std::vector<structure::OuterTerm> rows;
        for(const auto& row:view->terms){
            const auto left=propagate(row.left),right=propagate(row.right);
            if(!left||!right)return {};
            rows.push_back({context->transfer(row.coefficient),left,right});
        }
        current=structure::outer_expression({space,space,std::move(rows)});
        if(normalize) {
            const auto weight=checked_outer_trace(*context,current);
            if(!weight||!weight->reliable)throw std::runtime_error("outer-product evolution trace is numerically unresolved");
            const auto basic=state_tolerance(space,context->runtime->fp32||storage_info(state).single_history);
            const auto tolerance=std::min(.05,std::max(basic,32*(options.rtol+space.numeric_dim()*options.atol)));
            if(std::abs(weight->value-Complex{1})+weight->error>tolerance)
                throw std::runtime_error("outer-product evolution cannot verify the complete trace tolerance");
            const auto total=unit_weight(weight->value,tolerance,false);
            current=with_properties(scale_expression(current,numeric_scalar(1/total)),normalized_properties(false));
        }
    }
    if(!lossy)break;
    const auto final_norm=log_frobenius_norm(*context,current,8u<<20,NormBound::lower);
    const double final_budget=log_budget(final_norm);
    if(!std::isfinite(final_budget))return {};
    const double permitted=std::exp(final_budget-log_sum)/
        (8*std::max(std::size_t(1),stages.size()));
    if(target<=permitted)break;
    if(attempt==1)return {};
    target=.5*permitted;
    }
    if(normalize)remember_valid_state(*context,current,false);
    return current;
}

// A single active factor and exact spectators have precisely one stochastic
// process. Normalize only the active factor, retain its compensating complex
// coefficient, and call the ordinary local trajectory implementation. This is
// also valid when that factor is an entangled block or a mixed density. A
// coherent sum with different spectator states must use the joint Gram loop.
Expr local_sample(std::shared_ptr<Context> context,const Expr& state,bool pure,bool positive,
                  std::vector<LocalModel> models,std::size_t channel_count,const EvolutionOptions& options,
                  UniformCallback uniform,JumpObserver observe) {
    if(models.size()<2)return {};
    auto view=product_terms(state,state_partition(models,pure));
    if(!view){
        const auto natural=product_terms(state);if(!natural)return {};
        models=coarsened_models(models,natural->groups);
        if(models.size()<2)return {};
        view=product_terms(state,state_partition(models,pure));
    }
    if(!view||view->groups.size()<2||view->terms.size()!=1)return {};
    std::optional<std::size_t> active;
    for(std::size_t k=0;k<models.size();++k)if(!models[k].coherent.empty()||!models[k].channels.empty()){
        if(active)return {};
        active=k;
    }
    if(!active||!validate_products(*context,*view,state,pure,positive))return {};
    const auto index=*active;
    const auto& model=models[index];
    if(model.ids.size()!=channel_count)return {};
    for(std::size_t k=0;k<model.ids.size();++k)if(model.ids[k]!=k)return {};
    const auto& input=view->terms.front();
    const auto& factor=input.parts[index];
    auto kernel=model.kernel ? model.kernel : prepare_kernel(context,model.space,model.coherent,model.channels);
    auto& runtime=*context->runtime;
    std::lock_guard lock(runtime.mutex);
    const auto local_view=product_terms(factor);
    std::optional<Resident> data;
    const double maximum=runtime.fp32 ? std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
    const auto divided=[&](const Resident& value,Complex divisor){
        const auto magnitude=std::abs(divisor);
        if(magnitude<1/maximum){
            const auto step=1/std::sqrt(magnitude);
            return scaled(runtime,scaled(runtime,value,(std::conj(divisor)/magnitude)*step),step);
        }
        return scaled(runtime,value,Complex(1)/divisor);
    };
    Complex weight;
    if(local_view)weight=pure ? inner_products(*context,*local_view,*local_view,true) : trace_products(*context,*local_view);
    else {data=context->resident(factor);weight=pure ? inner(runtime,*data,*data) : trace(runtime,*data);}
    if(pure)weight=std::sqrt(std::max(0.,weight.real()));
    bool balanced=false;
    if(pure&&(!finite(weight)||weight==Complex{})){
        // A valid whole product can balance a tiny/huge local factor with its
        // coefficient. Squaring that leaf directly need not be representable.
        // A local numerical scaling establishes its norm without interpreting
        // a rounded zero as absent support or materializing its spectators.
        if(!data)data=context->resident(factor);
        const auto scale=runtime.max_abs(data->values);
        if(scale>0&&std::isfinite(scale)){
            auto bounded=divided(*data,scale);
            const auto norm=std::sqrt(std::max(0.,inner(runtime,bounded,bounded).real()));
            weight=scale*norm;
            if(norm>0&&std::isfinite(norm)&&finite(weight)){
                data=divided(bounded,norm);balanced=true;
            }
        }
    }
    if(!finite(weight)||weight==Complex{})throw std::invalid_argument("active trajectory factor has invalid normalization");
    // Preserve a finer known decomposition inside the active block whenever
    // it has a structured executor. The recursive mathematical space is
    // strictly smaller, and no random value has been consumed at this point.
    Expr result;
    if(local_view&&!balanced&&std::abs(weight)>=1/maximum) {
        auto symbolic=make_expression("scale",{numeric_scalar(Complex(1)/weight),factor},factor->source,factor->target);
        result=try_product_evolution(context,symbolic,pure,positive,model.space,model.coherent,model.channels,
                                     options,true,{},uniform,observe,true);
    }
    if(!result){
        if(local_view&&!balanced)data=context->resident(factor);
        if(!balanced&&weight!=Complex(1))data=divided(*data,weight);
        CoordinateRelationPtr proof;
        std::vector<Index> selected;
        std::shared_ptr<Kernel> reduced;
        // The existing single-precision stochastic guard and the small timed
        // local waiting flow keep their full local coordinates. Otherwise an
        // invariant restricted execution may own its compact result directly.
        if(pure&&!runtime.fp32&&!(kernel->analysis->timed&&NoJumpFlow::fits(model.space.numeric_dim(),1))){
            proof=structure::amplitude_closure(structure::generator_relations(model.coherent,model.channels),
                        model.space.numeric_dim(),structure::expression_support(factor));
            if(proof&&!proof->unknown)for(const auto& [row,column]:proof->entries)selected.push_back(row);
            if(!selected.empty()&&selected.size()<model.space.numeric_dim())reduced=kernel->restricted(selected);
        }
        auto values=reduced ? gather(runtime,*data,selected,selected.size()) : materialize(runtime,*data);
        for(const auto& [start,duration]:intervals(options))
            values=(reduced?reduced:kernel)->sampled_state(values,solver_options(options,start,duration),!pure,uniform,observe);
        if(reduced)data=retained(runtime,values,selected,model.space.numeric_dim(),1);
        else{data=Resident(values);proof={};}
        result=context->buffer(*data,factor->source,factor->target,true,!pure,storage_info(state).single_history,proof);
    }
    std::vector<Expr> parts;
    for(std::size_t k=0;k<input.parts.size();++k)parts.push_back(k==index ? result : context->transfer(input.parts[k]));
    auto coefficient=product_coefficient(context->transfer(input.coefficient),numeric_scalar(weight));
    ProductView output{view->source,view->target,view->groups,{{coefficient,std::move(parts)}}};
    const auto total=unit_weight(pure ? inner_products(*context,output,output,true) : trace_products(*context,output),
        std::min(.05,std::max(state_tolerance(view->target,runtime.fp32||storage_info(state).single_history),
            32*(options.rtol+std::sqrt(output.elements().convert_to<double>())*options.atol))),pure);
    auto expression=product_expression(*scaled_products(output,pure ? 1/std::sqrt(total) : 1/total),normalized_properties(pure));
    remember_valid_state(*context,expression,pure);
    return expression;
}
}

struct ProductTrajectory::Impl {
    std::weak_ptr<Kernel> original;
    std::weak_ptr<Context> context;
    std::weak_ptr<ProductTrajectory> owner;
    std::function<void(std::size_t)> storage_observer;
    std::size_t static_bytes=0,callback_bytes=0,observed_bytes=0;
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
    bool usable=false,coarse=false;
    // A state may already contain an inseparable AB leaf while the model is
    // independent on A/B/C. Keep a bounded family of common coarsenings of
    // that same mathematical decomposition, with one shared trajectory loop.
    std::vector<std::pair<ProductPartition,std::shared_ptr<ProductTrajectory>>> regrouped;
    struct Selection{
        std::shared_ptr<Kernel> reduced;
        std::shared_ptr<Generator> core;
        std::vector<std::shared_ptr<NoJumpFlow>> flows;
        // A callback flow borrows its Generator's immutable actions. Keep the
        // preparing Kernel alive and charged even after its parent's pool
        // evicts a restricted local model.
        std::vector<std::shared_ptr<Kernel>> local_kernels;
        std::vector<StorageSubscription> subscriptions;
        std::shared_ptr<NoJumpFlow> waiting;
        Indices restore;
        std::vector<std::vector<Generator::ProductOperator>> channels;
        std::vector<CoordinatePtr> positions;
        CoordinatePtr joint;
        std::size_t action_bytes=0,metadata_bytes=0;
        std::size_t storage_bytes()const {
            std::size_t bytes=sizeof(*this)+action_bytes+metadata_bytes+restore.size*sizeof(Index)
                +positions.capacity()*sizeof(CoordinatePtr)+flows.capacity()*sizeof(std::shared_ptr<NoJumpFlow>)
                +local_kernels.capacity()*sizeof(std::shared_ptr<Kernel>)
                +subscriptions.capacity()*sizeof(StorageSubscription)
                +subscriptions.size()*(sizeof(std::function<void(std::size_t)>)+2*sizeof(void*));
            // Selection owns the fallback even if the parent restricted pool
            // evicts it. Charge its actual retained preparation here as well.
            if(reduced)bytes+=reduced->storage_bytes();
            else if(core)bytes+=core->storage_bytes();
            for(const auto& local:local_kernels)if(local!=reduced)bytes+=local->storage_bytes();
            if(waiting)bytes+=waiting->storage_bytes(); // includes the shared local flows
            for(const auto& flow:flows)if(flow)bytes+=sizeof(NoJumpFlow);
            if(joint)bytes+=joint->storage_bytes();
            for(const auto& part:positions)if(part!=joint)bytes+=part->storage_bytes();
            return bytes;
        }
    };
    struct CoordinatesLess {
        bool operator()(const std::vector<CoordinatePtr>& left,const std::vector<CoordinatePtr>& right)const {
            for(std::size_t i=0;i<std::min(left.size(),right.size());++i) {
                if(left[i]==right[i])continue;
                if(left[i]->hash!=right[i]->hash)return left[i]->hash<right[i]->hash;
                if(left[i]->positions!=right[i]->positions)return left[i]->positions<right[i]->positions;
            }
            return left.size()<right.size();
        }
    };
    struct SavedSelection {std::shared_ptr<Selection> plan;std::size_t bytes=0;std::uint64_t used=0;};
    std::map<std::vector<CoordinatePtr>,SavedSelection,CoordinatesLess> selections;
    std::size_t selection_bytes=0;
    std::uint64_t selection_clock=0;
    std::size_t selection_cost(const std::vector<CoordinatePtr>& key,const std::shared_ptr<Selection>& plan)const noexcept {
        std::size_t bytes=sizeof(SavedSelection)+sizeof(key)+4*sizeof(void*)+key.capacity()*sizeof(CoordinatePtr);
        // Key geometry can differ from a full-coordinate fallback's positions.
        // Count each retaining cache independently, including that geometry.
        for(const auto& part:key)bytes+=part->storage_bytes();
        return bytes+(plan?plan->storage_bytes():0);
    }
    void trim_selections() noexcept {
        constexpr std::size_t limit=64u*1024*1024;
        while(selections.size()>8||selection_bytes>limit) {
            auto oldest=std::min_element(selections.begin(),selections.end(),[](const auto& a,const auto& b){return a.second.used<b.second.used;});
            selection_bytes-=oldest->second.bytes;selections.erase(oldest);
        }
    }
    void refresh_selection(const std::shared_ptr<Selection>& plan) noexcept {
        // Only this plan could grow during the current call (endpoint, period
        // or spectral preparation). Do not rescan every retained numerical plan.
        for(auto& item:selections)if(item.second.plan==plan) {
            selection_bytes-=item.second.bytes;item.second.bytes=selection_cost(item.first,plan);
            selection_bytes+=item.second.bytes;item.second.used=++selection_clock;break;
        }
        trim_selections();
        storage_updated();
    }
    struct InputSelection {
        std::vector<CoordinateRelationPtr> supports;
        std::weak_ptr<Selection> selection;
        std::size_t entries,bytes;
    };
    std::deque<InputSelection> input_selections;
    std::size_t support_entries=0,support_bytes=0;
    struct CallbackCost {
        const Kernel* kernel;
        std::size_t bytes;
        StorageSubscription subscription;
    };
    std::vector<CallbackCost> callback_costs;
    std::size_t storage_bytes() const noexcept {
        std::size_t bytes=static_bytes+callback_bytes+selection_bytes+support_bytes
            +regrouped.capacity()*sizeof(decltype(regrouped)::value_type);
        for(const auto& entry:regrouped)bytes+=entry.first.capacity()*sizeof(ProductPartition::value_type)
            +entry.second->storage_bytes();
        return bytes;
    }
    void trim_regrouped() noexcept {
        while(regrouped.size()>4||(!regrouped.empty()&&storage_bytes()>(64u<<20)))regrouped.erase(regrouped.begin());
    }
    void storage_updated() noexcept {
        if(!storage_observer)return;
        const auto bytes=storage_bytes();
        if(bytes!=observed_bytes){observed_bytes=bytes;storage_observer(bytes);}
    }
    void account_callback(const Kernel* kernel,std::size_t bytes) noexcept {
        for(auto& cost:callback_costs)if(cost.kernel==kernel){
            callback_bytes-=cost.bytes;cost.bytes=bytes;callback_bytes+=bytes;
            storage_updated();return;
        }
    }
    void prepare_storage() {
        // Model-only copied metadata is measured once. No coordinate scan or
        // expression traversal is added to the numerical hot path.
        const auto integer_bytes=[](const ExactInteger& value)noexcept {
            const auto capacity=value.backend().capacity();
            return capacity>ExactInteger::backend_type::internal_limb_count
                ?capacity*sizeof(boost::multiprecision::limb_type):std::size_t{0};
        };
        static_bytes=sizeof(ProductTrajectory)+sizeof(*this)
            +(leaves.capacity()+partition.capacity())*sizeof(Space)
            +axes.capacity()*sizeof(std::vector<std::size_t>)
            +jumps.capacity()*sizeof(std::vector<ProductTerm>)
            +jump_weights.capacity()*sizeof(std::vector<std::pair<Complex,Index>>)
            +local_relations.capacity()*sizeof(std::vector<structure::Adjacency>)
            +(known_relations.capacity()+7)/8
            +scalars.instructions.capacity()*sizeof(Instruction)+scalars.roots.capacity()*sizeof(Index)
            +scalars.callbacks.capacity()*sizeof(ScalarCallback);
        for(const auto& group:axes)static_bytes+=group.capacity()*sizeof(std::size_t);
        for(const auto& entry:modes){
            static_bytes+=sizeof(entry)+4*sizeof(void*)+entry.first.capacity()*sizeof(std::size_t);
            for(const auto& mode:entry.second){
                static_bytes+=sizeof(mode)+4*sizeof(void*)
                    +integer_bytes(mode.first.numerator())+integer_bytes(mode.first.denominator())
                    +mode.second.size()*(sizeof(structure::SparseEntries::value_type)+4*sizeof(void*));
            }
        }
        for(const auto& channel:jumps){
            static_bytes+=channel.capacity()*sizeof(ProductTerm);
            for(const auto& row:channel)static_bytes+=row.parts.capacity()*sizeof(Expr);
        }
        for(const auto& weights:jump_weights)static_bytes+=weights.capacity()*sizeof(std::pair<Complex,Index>);
        for(const auto& relations:local_relations){
            static_bytes+=relations.capacity()*sizeof(structure::Adjacency);
            for(const auto& relation:relations)for(const auto& row:relation)
                static_bytes+=sizeof(row)+4*sizeof(void*)+row.second.capacity()*sizeof(structure::Index);
        }
        callback_costs.reserve(callback_factors.size());
        for(const auto& entry:callback_factors){
            static_bytes+=sizeof(entry)+4*sizeof(void*)+entry.first.capacity()*sizeof(std::size_t);
            const auto bytes=entry.second->storage_bytes();callback_bytes+=bytes;
            callback_costs.push_back({entry.second.get(),bytes,{}});
        }
        static_bytes+=callback_costs.capacity()*sizeof(CallbackCost)
            +callback_costs.size()*(sizeof(std::function<void(std::size_t)>)+2*sizeof(void*));
    }
    void observe_callback_factors() {
        const auto weak=owner;
        for(const auto& entry:callback_factors){
            auto found=std::find_if(callback_costs.begin(),callback_costs.end(),[&](const auto& item){return item.kernel==entry.second.get();});
            if(found==callback_costs.end()||found->subscription)continue;
            const auto kernel=entry.second.get();
            found->subscription=entry.second->observe_storage([weak,kernel](std::size_t bytes) noexcept {
                if(auto trajectory=weak.lock())trajectory->impl_->account_callback(kernel,bytes);
            });
        }
    }
    void observe_selection(const std::shared_ptr<Selection>& plan) {
        if(!plan)return;
        struct Refresh {Impl& owner;const std::shared_ptr<Selection>& value;~Refresh(){owner.refresh_selection(value);}} refresh{*this,plan};
        // Selection owns tokens; Kernel owns weak tokens. Neither subscription
        // retains this trajectory, its original model, or the Selection.
        const auto weak=owner;const auto selected=std::weak_ptr<Selection>(plan);
        auto changed=[weak,selected](std::size_t) noexcept {
            if(auto trajectory=weak.lock())if(auto value=selected.lock())trajectory->impl_->refresh_selection(value);
        };
        plan->subscriptions.reserve(plan->local_kernels.size()+(plan->reduced?1:0));
        if(plan->reduced)plan->subscriptions.push_back(plan->reduced->observe_storage(changed));
        for(const auto& local:plan->local_kernels)if(local!=plan->reduced)
            plan->subscriptions.push_back(local->observe_storage(changed));
        // Local wrappers are reached inside ProductTrajectory::apply, whose
        // exit guard refreshes them together. A compact continuation calls the
        // lifted waiting flow directly, so that wrapper reports its own growth.
        if(plan->waiting)plan->waiting->observe_storage(std::move(changed));
    }
    explicit Impl(const std::shared_ptr<Kernel>& kernel,const ProductPartition& requested_partition)
        :original(kernel),context(std::shared_ptr<Context>(kernel->context)),coarse(!requested_partition.empty()){
        if(context.lock()->runtime->fp32)return;
        leaves=factors(kernel->space);
        if(coarse){
            const auto model=prepare_model(context.lock(),kernel->space,kernel->coherent,kernel->channels);
            const auto independent=independent_models(*model);if(independent.empty())return;
            const auto models=coarsened_models(independent,requested_partition);if(models.size()<2)return;
            for(const auto& part:models){
                std::vector<std::size_t> group;
                for(std::size_t k=0;k<leaves.size();++k)if(subset(leaves[k].identities(),part.space.identities()))group.push_back(k);
                if(group.empty())return;
                axes.push_back(group);
                if(!part.coherent.empty()||!part.channels.empty())
                    callback_factors.emplace(group,part.kernel ? part.kernel : prepare_kernel(context.lock(),part.space,part.coherent,part.channels));
            }
        }else{
            for(const auto& factor:kernel->factor_modes()){axes.push_back(factor.axes);modes.emplace(factor.axes,factor.modes);}
            if(axes.empty())for(const auto& [group,local]:kernel->callback_factors()){axes.push_back(group);callback_factors.emplace(group,local);}
        }
        if(axes.empty()){
            // Locality itself proves the waiting split even when a Fourier
            // coordinate proof is unavailable. Reuse the prepared independent
            // components for constant and timed models alike. Coherent sums
            // still use their complete Gram state in one joint process.
            const auto model=prepare_model(context.lock(),kernel->space,kernel->coherent,kernel->channels);
            for(const auto& component:model->components){
                axes.push_back(component.axes);
                callback_factors.emplace(component.axes,component.kernel);
            }
        }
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
    std::vector<CoordinatePtr> coordinates(const std::vector<CoordinateRelationPtr>& initial){
        std::vector<CoordinatePtr> output;
        for(std::size_t k=0;k<partition.size();++k){
            const auto reached=known_relations[k]?structure::amplitude_closure(partition[k].numeric_dim(),initial[k],local_relations[k]):structure::unknown_relation();
            std::vector<Index> selected;
            if(reached&&!reached->unknown){for(const auto& [i,j]:reached->entries)selected.push_back(i);std::sort(selected.begin(),selected.end());selected.erase(std::unique(selected.begin(),selected.end()),selected.end());}
            else{selected.resize(partition[k].numeric_dim());std::iota(selected.begin(),selected.end(),0);}
            output.push_back(coordinate_set(std::move(selected)));
        }
        return output;
    }
    std::shared_ptr<Selection> prepare(const std::vector<CoordinatePtr>& coordinates,double duration){
        auto kernel=original.lock();if(!kernel)return {};
        std::vector<std::size_t> dims;std::size_t dimension=1;
        for(const auto& selected:coordinates){dims.push_back(selected->positions.size());if(selected->positions.empty()||dimension>structure::coordinate_capacity/selected->positions.size())return {};dimension*=selected->positions.size();}
        auto result=std::make_shared<Selection>();result->positions=coordinates;
        std::vector<std::size_t> full_dims,strides(leaves.size());for(const auto& leaf:leaves)full_dims.push_back(leaf.numeric_dim());
        std::size_t stride=1;for(std::size_t i=leaves.size();i-->0;){strides[i]=stride;stride*=full_dims[i];}
        std::vector<Index> raw{0};
        for(std::size_t k=0;k<axes.size();++k){std::vector<Index> offsets;for(auto value:coordinates[k]->positions){Index offset=0;for(std::size_t a=axes[k].size();a-->0;){const auto axis=axes[k][a];offset+=(value%full_dims[axis])*strides[axis];value/=full_dims[axis];}offsets.push_back(offset);}std::vector<Index> expanded;for(auto a:raw)for(auto b:offsets)expanded.push_back(a+b);raw=std::move(expanded);}
        std::vector<Index> canonical_to_raw(dimension);std::iota(canonical_to_raw.begin(),canonical_to_raw.end(),0);
        std::sort(canonical_to_raw.begin(),canonical_to_raw.end(),[&](auto a,auto b){return raw[a]<raw[b];});
        std::vector<Index> joint;for(auto i:canonical_to_raw)joint.push_back(raw[i]);
        result->joint=coordinate_set(std::move(joint));
        const auto raw_to_canonical=inverse_indices(canonical_to_raw);
        auto selected=dimension==kernel->space.numeric_dim() ? kernel : kernel->restricted(result->joint->positions);
        if(!selected)return {};
        if(selected!=kernel)result->reduced=selected;
        std::vector<NoJumpFlow::LocalFlow> lifted;
        std::lock_guard lock(context.lock()->runtime->mutex);auto& runtime=*context.lock()->runtime;
        for(std::size_t k=0;k<axes.size();++k){
            const auto& positions=coordinates[k]->positions;
            std::shared_ptr<NoJumpFlow> flow;
            const auto count=dims[k];const auto found=modes.find(axes[k]);
            if(found!=modes.end()){
                if(!NoJumpFlow::fits(count,found->second.size()))return {};
                std::vector<std::pair<double,Array>> arrays;std::vector<Rational> frequencies;
                for(const auto& [frequency,entries]:found->second){std::vector<Complex> values(count*count);for(std::size_t j=0;j<count;++j)for(std::size_t i=0;i<count;++i){const auto item=entries.find({positions[i],positions[j]});if(item!=entries.end())values[i+count*j]=item->second;}arrays.emplace_back(frequency.real64(),runtime.upload(count,count,values.data()));frequencies.push_back(frequency);}
                flow=std::make_shared<NoJumpFlow>(context.lock()->runtime,std::move(arrays),structure::fundamental_period(frequencies));
            }else if(auto callback=callback_factors.find(axes[k]);callback!=callback_factors.end()){
                auto local=callback->second;if(count!=local->space.numeric_dim()){local=local->restricted(positions);if(!local)return {};}
                flow=local->waiting(duration);
                if(!flow)flow=std::make_shared<NoJumpFlow>(context.lock()->runtime,count,local->core());
                result->local_kernels.push_back(std::move(local));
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
                    const auto& positions=coordinates[k]->positions;
                    if(part->operation=="identity"){actions.emplace_back();continue;}
                    if(positions.size()==partition[k].numeric_dim()){
                        auto action=context.lock()->action(part);
                        // These actions may also be shared by Context. Charge a
                        // conservative payload estimate rather than assuming the
                        // other cache will retain them for this selection.
                        const auto item=runtime.fp32?8u:16u;
                        const auto entries=std::size_t(std::ceil(action.row_work()*action.rows()));
                        result->action_bytes+=action.dense()?action.dense()->size()*item:
                            2*entries*(item+sizeof(Index))+2*(action.rows()+1)*sizeof(Index);
                        actions.emplace_back(std::move(action));continue;
                    }
                    auto entries=structure::sparse_coordinates(part,[&](const Expr& scalar){return context.lock()->scalar(scalar);});if(!entries)return {};
                    std::unordered_map<std::size_t,std::size_t> lookup;for(std::size_t i=0;i<positions.size();++i)lookup.emplace(positions[i],i);
                    structure::SparseEntries reduced;for(const auto& [ij,value]:*entries){const auto a=lookup.find(ij.first),b=lookup.find(ij.second);if(a!=lookup.end()&&b!=lookup.end())reduced.emplace(std::make_pair(a->second,b->second),value);}
                    result->action_bytes+=2*reduced.size()*((runtime.fp32?8u:16u)+sizeof(Index))+2*(positions.size()+1)*sizeof(Index);
                    actions.emplace_back(sparse_action(runtime,positions.size(),positions.size(),reduced));
                }
                const auto [coefficient,root]=jump_weights[channel][row];terms.emplace_back(coefficient,root,std::move(actions));
            }
            result->channels.push_back(std::move(terms));
        }
        // Prepare only this selected numerical generator. A factored model does
        // not build the unused full joint generator before its local flows.
        result->core=selected->core(false);
        selected->retain_waiting(result->waiting);
        result->metadata_bytes=result->channels.capacity()*sizeof(std::vector<Generator::ProductOperator>);
        for(const auto& channel:result->channels){
            result->metadata_bytes+=channel.capacity()*sizeof(Generator::ProductOperator);
            for(const auto& term:channel)result->metadata_bytes+=std::get<2>(term).capacity()*sizeof(std::optional<OperatorAction>);
        }
        return result;
    }
    std::shared_ptr<Selection> selection(const ProductView& view,double duration){
        auto supports=input_supports(view);
        for(auto it=input_selections.begin();it!=input_selections.end();){
            auto plan=it->selection.lock();
            if(!plan){support_entries-=it->entries;support_bytes-=it->bytes;it=input_selections.erase(it);continue;}
            bool same=it->supports.size()==supports.size();
            if(same)for(std::size_t i=0;i<supports.size();++i)
                same=same&&(supports[i]==it->supports[i]||*supports[i]==*it->supports[i]);
            if(same)return plan;
            ++it;
        }
        const auto selected=coordinates(supports);
        auto found=selections.find(selected);
        auto result=found==selections.end()?prepare(selected,duration):found->second.plan;
        if(found!=selections.end())found->second.used=++selection_clock;
        if(found!=selections.end()&&!result)return {};
        if(!result){std::vector<CoordinatePtr> full;for(const auto& space:partition){std::vector<Index> indices(space.numeric_dim());std::iota(indices.begin(),indices.end(),0);full.push_back(coordinate_set(std::move(indices)));}if(CoordinatesLess{}(full,selected)||CoordinatesLess{}(selected,full))result=prepare(full,duration);}
        if(found==selections.end()){
            auto saved=selections.emplace(selected,SavedSelection{result,0,++selection_clock}).first;
            saved->second.bytes=selection_cost(saved->first,result);selection_bytes+=saved->second.bytes;
            trim_selections();
            if(result)observe_selection(result);
        }
        // Retain coordinate metadata only, never an input expression or state
        // array. A weak plan reference cannot extend an evicted numerical plan.
        std::size_t entries=0,bytes=sizeof(InputSelection)+supports.capacity()*sizeof(CoordinateRelationPtr);
        for(const auto& support:supports){
            entries+=support->entries.size();
            bytes+=sizeof(CoordinateRelation)+support->entries.capacity()*sizeof(Coordinate);
        }
        constexpr std::size_t limit=65536;
        if(result&&entries<=limit){
            while(!input_selections.empty()&&(input_selections.size()>=8||support_entries+entries>limit)){
                support_entries-=input_selections.front().entries;support_bytes-=input_selections.front().bytes;input_selections.pop_front();
            }
            input_selections.push_back({std::move(supports),result,entries,bytes});support_entries+=entries;support_bytes+=bytes;
        }
        return result;
    }
};
ProductTrajectory::ProductTrajectory(const std::shared_ptr<Kernel>& kernel,const ProductPartition& partition)
    :impl_(std::make_unique<Impl>(kernel,partition)){impl_->prepare_storage();}
ProductTrajectory::~ProductTrajectory()=default;
std::size_t ProductTrajectory::storage_bytes()const noexcept {return impl_->storage_bytes();}
void ProductTrajectory::observe_storage(std::function<void(std::size_t)> observer){
    impl_->owner=weak_from_this();impl_->storage_observer=std::move(observer);impl_->observed_bytes=0;
    impl_->observe_callback_factors();impl_->storage_updated();
}
void ProductTrajectory::account_kernel(const Kernel* kernel) noexcept {
    auto original=impl_->original.lock();
    for(const auto& item:impl_->selections){
        auto selected=item.second.plan;
        if(selected&&(selected->reduced?selected->reduced.get():original.get())==kernel){
            impl_->refresh_selection(selected);return;
        }
    }
}
Expr ProductTrajectory::apply(const Expr& state,const EvolutionOptions& options,UniformCallback uniform,JumpObserver observe){
    auto& plan=*impl_;if(!plan.usable)return {};
    struct StorageUpdate {Impl& owner;~StorageUpdate(){owner.trim_regrouped();owner.storage_updated();}} storage{plan};
    ProductPartition partition;for(const auto& space:plan.partition)partition.emplace_back(Space::unit(),space);
    const auto view=product_terms(state,partition);
    if(!view){
        const auto natural=product_terms(state);if(!natural||natural->groups.size()<2)return {};
        auto kernel=plan.original.lock();if(!kernel)return {};
        const auto model=prepare_model(plan.context.lock(),kernel->space,kernel->coherent,kernel->channels);
        const auto independent=independent_models(*model);if(independent.empty())return {};
        const auto models=coarsened_models(independent,natural->groups);
        const auto common=state_partition(models,true);
        // Even an already coarse AB/C/D plan can need ABC/D for an AC leaf.
        // Derive the common partition from the original complete components;
        // an unchanged partition cannot improve alignment, so never recurse.
        if(common.size()<2||std::is_permutation(common.begin(),common.end(),partition.begin(),partition.end()))return {};
        std::shared_ptr<ProductTrajectory> grouped;
        for(const auto& entry:plan.regrouped)if(entry.first==common){grouped=entry.second;break;}
        if(!grouped){
            grouped=std::make_shared<ProductTrajectory>(kernel,common);
            const auto weak=plan.owner;
            grouped->observe_storage([weak](std::size_t) noexcept {
                if(auto owner=weak.lock())owner->impl_->storage_updated();
            });
            plan.regrouped.emplace_back(common,grouped);
        }
        auto output=grouped->apply(state,options,std::move(uniform),std::move(observe));
        // Keep coarse variants inside the existing trajectory preparation
        // budget. Erasing a cache entry does not affect a currently used plan.
        plan.trim_regrouped();
        return output;
    }
    if(view->groups.size()<2||!validate_products(*plan.context.lock(),*view,state,true))return {};
    const auto selection=plan.selection(*view,options.duration);if(!selection)return {};
    struct AccountSelection {
        Impl& owner;const std::shared_ptr<Impl::Selection>& value;
        ~AccountSelection(){owner.refresh_selection(value);}
    } account{plan,selection};
    auto kernel=plan.original.lock();if(!kernel)return {};
    auto selected=selection->reduced ? selection->reduced : kernel;
    auto context_owner=plan.context.lock();if(!context_owner)return {};
    auto& context=*context_owner;auto& runtime=*context.runtime;
    std::vector<Complex> coefficients;std::vector<std::vector<Array>> terms;
    std::map<std::pair<std::uint64_t,std::size_t>,Array> prepared;
    {std::lock_guard lock(runtime.mutex);
        for(const auto& row:view->terms){coefficients.push_back(context.scalar(row.coefficient));std::vector<Array> local;
            for(std::size_t k=0;k<row.parts.size();++k){const auto key=std::make_pair(row.parts[k]->id,k);auto it=prepared.find(key);if(it==prepared.end()){auto data=context.resident(row.parts[k]);auto value=gather(runtime,data,selection->positions[k],selection->positions[k]->positions.size());it=prepared.emplace(key,value).first;}local.push_back(it->second);}
            terms.push_back(std::move(local));
        }
    }
    std::optional<Array> dense;
    for(const auto& [start,duration]:intervals(options)){
        // Each proved local waiting flow guards its own Fourier phase step.
        // A joint frequency clamp would also constrain slower independent
        // factors, changing their adaptive work and survival-root probes.
        // Preserve the caller's max_step and all ordinary validity checks.
        const auto requested=solver_options(options,start,duration);
        selected->check_options(requested);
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
    auto output=product_expression({Space::unit(),state->target,partition,std::move(rows)},normalized_properties(true));
    remember_valid_state(context,output,true);
    return output;
}
Expr try_product_evolution(std::shared_ptr<Context> context,const Expr& state,bool pure,bool positive,
    const Space& space,const std::vector<Expr>& coherent,const std::vector<Expr>& channels,const EvolutionOptions& options,
    bool sampled,const std::vector<Index>& silent,UniformCallback uniform,JumpObserver observe,bool normalize,
    std::shared_ptr<PreparedModel> prepared){
    if(context->backend!="native"&&context->backend!="cuda")return {};
    auto roots=coherent;roots.insert(roots.end(),channels.begin(),channels.end());roots.push_back(state);
    ContextTransaction transaction(*context,roots);
    if(!prepared)prepared=prepare_model(context,space,coherent,channels);
    // The entry-point name is not a stochasticity proof. An empty channel
    // list is ordinary coherent propagation, including in single precision.
    if(sampled&&!channels.empty()){
        const auto initial=product_terms(state);if(!initial||initial->groups.size()<2)return {};
        if(auto local=local_sample(context,state,pure,positive,independent_models(*prepared),channels.size(),options,uniform,observe))return local;
        if(!pure)return {};
        auto kernel=prepared ? prepared->full : prepare_kernel(context,space,coherent,channels);
        std::lock_guard lock(context->runtime->mutex);
        if(!kernel->product_trajectory){
            ProductPartition groups;
            if(prepared->components.size()>1&&std::any_of(prepared->components.begin(),prepared->components.end(),
                [](const auto& component){return component.axes.size()>1;})){
                // Complete collapse channels define independent activity
                // blocks. Keep AB/C as the outer representation when a
                // collective AB jump can grow its internal entanglement;
                // its local Kernel still uses the finer waiting propagator.
                // A wholly collective model (including shared records) has
                // no such components and retains its original fine path.
                groups=state_partition(independent_models(*prepared),true);
            }
            kernel->product_trajectory=std::make_shared<ProductTrajectory>(kernel,groups);
            const auto weak=std::weak_ptr<Kernel>(kernel);
            kernel->product_trajectory->observe_storage([weak](std::size_t) noexcept {
                if(auto owner=weak.lock())owner->storage_changed();
            });
        }
        return kernel->product_trajectory->apply(state,options,std::move(uniform),std::move(observe));
    }
    auto outer_fallback=[&]()->Expr {return pure?Expr{}:outer_amplitude_evolution(context,state,space,coherent,channels,options,normalize,prepared,silent);};
    auto models=independent_models(*prepared);if(models.size()<2)return outer_fallback();
    auto view=product_terms(state,state_partition(models,pure));
    if(!view){const auto natural=product_terms(state);if(!natural)return outer_fallback();models=coarsened_models(models,natural->groups);if(models.size()<2)return outer_fallback();view=product_terms(state,state_partition(models,pure));}
    // Local linear propagation cannot increase the number of product terms.
    // Its immediate Gram/dispatch cost is not a reason to erase the known
    // decomposition needed by a later operation.
    if(!view||view->groups.size()<2)return outer_fallback();
    try{for(const auto& model:models)if(!model.coherent.empty()||!model.channels.empty())
        (model.kernel ? model.kernel : prepare_kernel(context,model.space,model.coherent,model.channels))->verified_hamiltonian();}
    catch(const std::invalid_argument& error){if(std::string(error.what()).find("Hamiltonian must be Hermitian")==std::string::npos)throw;return {};}
    if(normalize&&!validate_products(*context,*view,state,pure,positive))return {};
    const bool density_output=!pure||!channels.empty();
    if(pure&&density_output){
        const auto original=view;
        const auto projected=make_expression("compose",{state,adjoint_expression(state)},space,space);
        view=product_terms(projected,partition_of(models));
        if(!view||(!view->preserves(*original)&&!view->profitable(false)))return {};
    }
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
        const auto state_budget=state_tolerance(space,context->runtime->fp32||storage_info(state).single_history);
        const double size=std::sqrt(result.full_elements().convert_to<double>());
        const double tolerance=std::min(.05,std::max(state_budget,32*(options.rtol+size*options.atol)));
        Complex total;
        if(density_output){const auto checked=checked_trace_products(*context,result);
            if(!checked.reliable||std::abs(checked.value-Complex{1})+checked.error>tolerance)
                throw std::runtime_error("product evolution cannot verify the complete trace tolerance");
            total=checked.value;
        }else total=inner_products(*context,result,result,true);
        const auto weight=unit_weight(total,tolerance,!density_output);
        auto output=product_expression(*scaled_products(result,density_output ? 1/weight : 1/std::sqrt(weight)),normalized_properties(!density_output));
        remember_valid_state(*context,output,!density_output);
        return output;
    }
    return product_expression(result);
}
} // namespace hb::execution
