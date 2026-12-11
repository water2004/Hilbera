#include "structure/outer_products.hpp"
#include "structure/relations.hpp"
#include "structure/scalar_proof.hpp"
#include "algebra/placement.hpp"

#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace hb::structure {
using namespace algebra;
namespace {
constexpr std::size_t term_budget=4096,reference_budget=16384;
struct Unfactored {};
const Expr& one() {static const auto value=literal(1.);return value;}
Expr multiply(const Expr& a,const Expr& b) {
    if(a==one())return b;if(b==one())return a;
    return make_expression("mul",{a,b},Space::unit(),Space::unit());
}
Expr compose(const Expr& a,const Expr& b) {
    if(a->source!=b->target)throw Unfactored{};
    if(a->operation=="identity")return b;
    return make_expression("compose",{a,b},b->source,a->target);
}
std::vector<OuterTerm> compact(std::vector<OuterTerm> rows) {
    // Merge only identities of immutable expressions. Equal dimensions or
    // approximately equal vector values supply no equality evidence.
    std::map<std::pair<std::uint64_t,std::uint64_t>,std::size_t> pairs;
    std::vector<OuterTerm> output;
    for(auto& row:rows) {
        const auto [it,fresh]=pairs.emplace(std::make_pair(row.left->id,row.right->id),output.size());
        if(fresh)output.push_back(std::move(row));
        else {auto& c=output[it->second].coefficient;c=make_expression("add",{c,row.coefficient},Space::unit(),Space::unit());}
    }
    // Exact coefficient proofs may remove zeros; a computed numeric_scalar
    // deliberately has no such authority.
    output.erase(std::remove_if(output.begin(),output.end(),[](const auto& row){
        try {return !exact_constant(row.coefficient);}catch(const Unproved&){return false;}
    }),output.end());
    for(bool shared_left:{true,false}) {
        std::map<std::uint64_t,std::vector<OuterTerm>> groups;
        for(const auto& row:output)groups[shared_left?row.left->id:row.right->id].push_back(row);
        output.clear();
        for(const auto& [id,group]:groups) {
            if(group.size()==1){output.push_back(group.front());continue;}
            Expr vector;
            for(const auto& row:group) {
                const auto factor=shared_left?row.right:row.left;
                const auto coefficient=shared_left?adjoint_expression(row.coefficient):row.coefficient;
                const auto term=coefficient==one()?factor:scale_expression(factor,coefficient);
                vector=vector?make_expression("add",{vector,term},term->source,term->target):term;
            }
            output.push_back(shared_left?OuterTerm{one(),group.front().left,vector}:
                                         OuterTerm{one(),vector,group.front().right});
        }
    }
    return output;
}
class Reader {
    std::unordered_map<std::uint64_t,OuterPtr> memo_;
    std::map<std::pair<std::uint64_t,std::uint64_t>,Expr> compositions_;
    std::size_t references_=0;
    Expr composed(const Expr& a,const Expr& b) {
        if(a->operation=="identity")return b;
        const auto key=std::make_pair(a->id,b->id);auto found=compositions_.find(key);
        if(found==compositions_.end())found=compositions_.emplace(key,compose(a,b)).first;
        return found->second;
    }
    OuterPtr finish(const Expr& node,std::vector<OuterTerm> rows) {
        if(rows.size()>term_budget || references_>reference_budget-std::min(reference_budget,rows.size()*3))throw Unfactored{};
        references_+=rows.size()*3;
        return std::make_shared<OuterView>(OuterView{node->source,node->target,compact(std::move(rows))});
    }
public:
    OuterPtr read(const Expr& node) {
        if(auto it=memo_.find(node->id);it!=memo_.end())return it->second;
        if(node->open()||node->timed)throw Unfactored{};
        const auto& op=node->operation;const auto& args=node->children;
        std::vector<OuterTerm> rows;
        if(op=="zero") {}
        else if(node->source.is_unit())rows.push_back({one(),node,one()});
        else if(node->target.is_unit())rows.push_back({one(),one(),adjoint_expression(node)});
        else if(op=="scale") {
            auto view=read(args[1]);if(!view)return {};
            rows=view->terms;for(auto& row:rows)row.coefficient=multiply(args[0],row.coefficient);
        } else if(op=="add") {
            auto a=read(args[0]),b=read(args[1]);if(!a||!b)return {};
            if(a->terms.size()+b->terms.size()>term_budget)throw Unfactored{};
            rows=a->terms;rows.insert(rows.end(),b->terms.begin(),b->terms.end());
        } else if(op=="dag") {
            auto view=read(args[0]);if(!view)return {};
            for(const auto& row:view->terms)rows.push_back({adjoint_expression(row.coefficient),row.right,row.left});
        } else if(op=="compose") {
            if(args[0]->source.is_unit()&&args[1]->target.is_unit())
                rows.push_back({one(),args[0],adjoint_expression(args[1])});
            else {
                auto a=read(args[0]),b=read(args[1]);
                if(!a&&!b)return {};
                // A product cannot have rank above either factor. Applying
                // the other map to vectors avoids multiplying outer-term lists.
                if(b&&(!a||b->terms.size()<=a->terms.size()))
                    for(const auto& row:b->terms)rows.push_back({row.coefficient,composed(args[0],row.left),row.right});
                else for(const auto& row:a->terms)
                    rows.push_back({row.coefficient,row.left,composed(adjoint_expression(args[1]),row.right)});
            }
        } else if(op=="tensor") {
            auto a=read(args[0]),b=read(args[1]);if(!a||!b)return {};
            if(b->terms.size()&&a->terms.size()>term_budget/b->terms.size())throw Unfactored{};
            for(const auto& left:a->terms)for(const auto& right:b->terms)
                rows.push_back({multiply(left.coefficient,right.coefficient),
                    tensor_expression(left.left,right.left),tensor_expression(left.right,right.right)});
        } else {memo_.emplace(node->id,OuterPtr{});return {};}
        auto result=finish(node,std::move(rows));memo_.emplace(node->id,result);return result;
    }
};
// These are proofs over existing DAGs, not a second state representation.
// Weak roots and a bounded count prevent temporary residuals retaining history.
struct CacheEntry {std::weak_ptr<const Expression> root;OuterPtr view;std::size_t references,bytes;};
struct Cache {std::map<std::uint64_t,CacheEntry> entries;std::size_t references=0,bytes=0;};
Cache& cache(){thread_local Cache value;return value;}
std::size_t proof_bytes(const Expr& root,const OuterPtr& view) {
    std::size_t bytes=sizeof(CacheEntry)+(view?sizeof(OuterView)+view->terms.capacity()*sizeof(OuterTerm):0);
    std::vector<Expr> pending{root};std::unordered_set<std::uint64_t> seen;
    while(!pending.empty()) {
        const auto node=pending.back();pending.pop_back();if(!seen.insert(node->id).second)continue;
        bytes+=sizeof(Expression)+node->children.capacity()*sizeof(Expr)+node->indices.capacity()*sizeof(std::size_t);
        if(auto dense=std::dynamic_pointer_cast<const DenseLeaf>(node->leaf))bytes+=dense->values.capacity()*sizeof(ScalarValue);
        if(auto sparse=std::dynamic_pointer_cast<const SparseLeaf>(node->leaf))bytes+=sparse->values.capacity()*sizeof(ScalarValue)+
            (sparse->columns.capacity()+sparse->offsets.capacity())*sizeof(std::size_t);
        pending.insert(pending.end(),node->children.begin(),node->children.end());
    }
    return bytes;
}
bool retains_root(const Expr& root,const OuterPtr& view) {
    if(!view)return false;
    std::vector<Expr> pending;
    for(const auto& row:view->terms){pending.push_back(row.left);pending.push_back(row.right);pending.push_back(row.coefficient);}
    std::unordered_set<std::uint64_t> seen;
    while(!pending.empty()) {
        auto expr=pending.back();pending.pop_back();if(expr==root)return true;
        if(!seen.insert(expr->id).second)continue;
        pending.insert(pending.end(),expr->children.begin(),expr->children.end());
    }
    return false;
}
}
BigInt OuterView::elements() const {
    BigInt total=0;std::unordered_set<std::uint64_t> seen;
    for(const auto& row:terms)for(const auto& factor:{row.left,row.right})
        if(seen.insert(factor->id).second)total+=factor->target.dim();
    return total;
}
BigInt OuterView::gram_work() const {return BigInt(terms.size())*terms.size()*(source.dim()+target.dim());}
bool OuterView::profitable(bool gram) const {
    const BigInt area=source.dim()*target.dim();
    // The input is an outer-sum DAG, not an already assembled dense matrix.
    // Its alternative pays r outer products, r-1 matrix additions and one
    // matrix reduction. Comparing Gram work with only a dense reduction
    // discards economical factors at r~sqrt(d), then repeatedly assembles
    // those very matrices during balancing and residual validation.
    const BigInt assembled_reduction=2*BigInt(terms.size())*area;
    return terms.size()<=1 || (elements()<area && (!gram || gram_work()<assembled_reduction));
}
OuterPtr outer_products(const Expr& input) {
    const auto expr=resolve_ambient(input);
    if(expr->open()||expr->source.is_unit()||expr->target.is_unit())return {};
    auto& saved=cache();auto found=saved.entries.find(expr->id);
    if(found!=saved.entries.end()&&found->second.root.lock()==expr)return found->second.view;
    OuterPtr result;try {Reader reader;result=reader.read(expr);}catch(const Unfactored&){}
    // Opaque resident payload belongs to execution and cannot be accounted
    // here. Keep its proof local to the operation instead of retaining a
    // device allocation in a mathematical cache with an invented byte size.
    if(!expr->owns_callback&&!expr->has_resident&&!retains_root(expr,result)) {
        for(auto it=saved.entries.begin();it!=saved.entries.end();) {
            if(it->second.root.expired()){saved.references-=it->second.references;saved.bytes-=it->second.bytes;it=saved.entries.erase(it);}else ++it;
        }
        const auto references=result?result->terms.size()*3:1;
        const auto bytes=proof_bytes(expr,result);constexpr std::size_t byte_budget=16u*1024*1024;
        while(!saved.entries.empty()&&(saved.entries.size()>=256||saved.references+references>reference_budget||saved.bytes+bytes>byte_budget)) {
            auto first=saved.entries.begin();saved.references-=first->second.references;saved.bytes-=first->second.bytes;saved.entries.erase(first);
        }
        if(references<=reference_budget&&bytes<=byte_budget){saved.entries.emplace(expr->id,CacheEntry{expr,result,references,bytes});saved.references+=references;saved.bytes+=bytes;}
    }
    return result;
}
Expr outer_expression(const OuterView& view) {
    Expr result;
    for(const auto& row:view.terms) {
        auto term=make_expression("compose",{row.left,adjoint_expression(row.right)},view.source,view.target);
        if(row.coefficient!=one())term=scale_expression(term,row.coefficient);
        result=result?make_expression("add",{result,term},view.source,view.target):term;
    }
    return result?with_scope(result):make_expression("zero",{},view.source,view.target,true);
}
} // namespace hb::structure
