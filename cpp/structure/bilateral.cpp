#include "structure/map_analysis.hpp"
#include "structure/scalar_proof.hpp"
#include "structure/sparse.hpp"

#include <algorithm>
#include <unordered_map>

namespace hb::structure {
using namespace algebra;
namespace {
Expr multiply(const Expr& a,const Expr& b) {
    return make_expression("mul",{a,b},Space::unit(),Space::unit());
}
Expr sum(const Expr& a,const Expr& b) {
    return a ? make_expression("add",{a,b},b->source,b->target) : b;
}
bool identity(const Expr& e,ProofBudget& budget) {
    ProofFrame frame(budget);budget.spend();
    if(e->source!=e->target)return false;
    if(e->operation=="identity")return true;
    if(e->scalar())return exact_constant(e,budget)==ExactComplex(1);
    if(e->operation=="dag" || e->operation=="lift")return identity(e->children[0],budget);
    if(e->operation=="tensor" || e->operation=="compose")
        return identity(e->children[0],budget)&&identity(e->children[1],budget);
    if(e->operation=="power" && e->integer==0)return true;
    return false;
}
Expr compose(const Expr& a,const Expr& b,ProofBudget& budget) {
    if(a->source!=b->target)throw Unproved("bilateral composition has incompatible physical endpoints");
    if(identity(a,budget))return b;
    if(identity(b,budget))return a;
    return make_expression("compose",{a,b},b->source,a->target);
}
class BilateralReader {
    ProofBudget budget;
    std::unordered_map<std::uint64_t,std::shared_ptr<const BilateralView>> saved;

    void compact(std::vector<BilateralTerm>& terms) {
        if(terms.size()>512)throw Unproved("bilateral action term budget exceeded");
        std::vector<BilateralTerm> combined;
        for(auto& term:terms) {
            bool merged=false;
            for(auto& other:combined)
                if(equal_expression(term.left,other.left,budget)&&equal_expression(term.right,other.right,budget)) {
                    other.coefficient=sum(other.coefficient,term.coefficient);merged=true;break;
                }
            if(!merged)combined.push_back(std::move(term));
        }
        combined.erase(std::remove_if(combined.begin(),combined.end(),[&](const auto& row) {
            try {return !exact_constant(row.coefficient,budget);}
            catch(const Unproved&) {return false;}
        }),combined.end());
        terms=std::move(combined);
    }
    void amplitude(std::vector<BilateralTerm>& into,const Expr& left,const Expr& right) {
        if(left->timed || right->timed || left->has_callback || right->has_callback)
            throw Unproved("bilateral action requires constant mathematical factors");
        // Both inputs point from the same physical source to the same target;
        // the second one represents the adjoint of the written right factor.
        const auto a=operator_terms(left,true,false),b=operator_terms(right,true,false);
        if(a.size() && b.size()>(512-into.size())/a.size())throw Unproved("bilateral action expansion exceeds budget");
        for(const auto& l:a)for(const auto& r:b) {
            budget.spend();
            into.push_back({multiply(l.coefficient,adjoint_expression(r.coefficient)),l.action,adjoint_expression(r.action)});
        }
    }
public:
    BilateralReader(){budget.entries=4096;budget.work=1u<<18;}
    std::shared_ptr<const BilateralView> read(const MapPtr& map) {
        ProofFrame frame(budget);budget.spend();
        if(auto found=saved.find(map->id);found!=saved.end())return found->second;
        const auto& kind=map->kind;std::vector<BilateralTerm> terms;
        if(kind=="identity")terms.push_back({literal(1.),identity_expression(map->source),identity_expression(map->source)});
        else if(kind=="kraus")for(const auto& a:map->amplitudes)amplitude(terms,a,a);
        else if(kind=="bilateral")amplitude(terms,map->amplitudes[0],map->amplitudes[1]);
        else if(kind=="scale") {
            terms=read(map->children[0])->terms;
            for(auto& row:terms)row.coefficient=multiply(literal(map->coefficient),row.coefficient);
        } else if(kind=="add" || kind=="subtract") {
            terms=read(map->children[0])->terms;auto other=read(map->children[1])->terms;
            for(auto& row:other) {
                if(kind=="subtract")row.coefficient=multiply(literal(-1.),row.coefficient);
                terms.push_back(std::move(row));
            }
        } else if(kind=="compose") {
            const auto a=read(map->children[0]),b=read(map->children[1]);
            if(a->terms.size()&&b->terms.size()>512/a->terms.size())throw Unproved("bilateral composition exceeds budget");
            for(const auto& l:a->terms)for(const auto& r:b->terms)
                terms.push_back({multiply(l.coefficient,r.coefficient),compose(l.left,r.left,budget),compose(r.right,l.right,budget)});
        } else if(kind=="local") {
            terms=read(map->children[0])->terms;
            for(auto& row:terms) {
                const auto placed=place_group({row.left,adjoint_expression(row.right)},map->source,map->target);
                row.left=placed[0];row.right=adjoint_expression(placed[1]);
            }
        } else throw Unproved("map has no finite bilateral action proof");
        compact(terms);
        auto result=std::make_shared<BilateralView>(BilateralView{map->source,map->target,std::move(terms)});
        budget.storage(saved.size()+1);saved.emplace(map->id,result);return result;
    }
};
}

std::shared_ptr<const BilateralView> map_bilateral_action(const MapPtr& map) {
    if(!map || !map->bound)throw std::invalid_argument("bilateral analysis requires resolved mathematical endpoints");
    {std::lock_guard lock(map->mutex);if(map->bilateral_checked)return map->bilateral;}
    std::shared_ptr<const BilateralView> result;
    try {result=BilateralReader{}.read(map);}catch(const Unproved&){}
    std::lock_guard lock(map->mutex);
    if(!map->bilateral_checked){map->bilateral=std::move(result);map->bilateral_checked=true;}
    return map->bilateral;
}

std::shared_ptr<const SylvesterSplit> map_sylvester_split(const MapPtr& map) {
    if(!map || !map->bound)throw std::invalid_argument("Sylvester analysis requires resolved mathematical endpoints");
    {std::lock_guard lock(map->mutex);if(map->sylvester_split_checked)return map->sylvester_split;}
    std::shared_ptr<const SylvesterSplit> result;
    if(map->source==map->target)try {
        if(auto action=map_bilateral_action(map)) {
            ProofBudget budget;Expr left,right;std::vector<BilateralTerm> remainder;
            for(const auto& row:action->terms) {
                if(identity(row.right,budget))left=sum(left,scale_expression(row.left,row.coefficient));
                else if(identity(row.left,budget))right=sum(right,scale_expression(row.right,row.coefficient));
                else remainder.push_back(row);
            }
            if(left||right||remainder.empty()) {
                if(!left)left=zero_expression(map->source);
                if(!right)right=zero_expression(map->source);
                result=std::make_shared<SylvesterSplit>(SylvesterSplit{{std::move(left),std::move(right)},std::move(remainder)});
            }
        }
    }catch(const Unproved&){}
    std::lock_guard lock(map->mutex);
    if(!map->sylvester_split_checked){map->sylvester_split=std::move(result);map->sylvester_split_checked=true;}
    return map->sylvester_split;
}

std::shared_ptr<const SylvesterForm> map_sylvester_form(const MapPtr& map) {
    if(!map || !map->bound)throw std::invalid_argument("Sylvester analysis requires resolved mathematical endpoints");
    {std::lock_guard lock(map->mutex);if(map->sylvester_checked)return map->sylvester;}
    std::shared_ptr<const SylvesterForm> result;
    if(auto split=map_sylvester_split(map);split&&split->remainder.empty())
        result=std::make_shared<SylvesterForm>(split->principal);
    std::lock_guard lock(map->mutex);
    if(!map->sylvester_checked){map->sylvester=std::move(result);map->sylvester_checked=true;}
    return map->sylvester;
}
namespace {
Rational absolute_l1(const ExactComplex& value) {
    return (value.real<Rational(0)?-value.real:value.real)+
        (value.imag<Rational(0)?-value.imag:value.imag);
}
Rational induced_two_bound(const ExactEntries& values,ProofBudget& budget) {
    std::map<std::size_t,Rational> rows,columns;
    for(const auto& [ij,value]:values) {
        budget.spend();budget.coefficient(value.bit_size());
        const auto magnitude=absolute_l1(value);
        rows[ij.first]=rows[ij.first]+magnitude;
        columns[ij.second]=columns[ij.second]+magnitude;
    }
    Rational row_max,column_max;
    for(const auto& [i,value]:rows)if(row_max<value)row_max=value;
    for(const auto& [i,value]:columns)if(column_max<value)column_max=value;
    // max(||C||_1,||C||_inf) >= sqrt(||C||_1||C||_inf) >= ||C||_2.
    // Keeping this arithmetic rational avoids a rounded square-root premise.
    return row_max<column_max?column_max:row_max;
}
Rational accretive_lower_bound(const ExactEntries& values,std::size_t n,ProofBudget& budget) {
    budget.storage(n);
    auto hermitian=values;
    exact_accumulate(hermitian,exact_adjoint(values),ExactComplex(1),budget);
    std::vector<Rational> lower(n);
    for(const auto& [ij,value]:hermitian) {
        budget.spend();budget.coefficient(value.bit_size());
        if(ij.first==ij.second)lower[ij.first]=lower[ij.first]+value.real/Rational(2);
        else lower[ij.first]=lower[ij.first]-absolute_l1(value)/Rational(2);
    }
    return *std::min_element(lower.begin(),lower.end());
}
double upper_float(const Rational& value) {
    auto result=value.real64();
    if(!std::isfinite(result))throw Unproved("inverse bound cannot be represented");
    if(Rational::binary(result)<value)result=std::nextafter(result,std::numeric_limits<double>::infinity());
    if(!std::isfinite(result))throw Unproved("outward inverse bound cannot be represented");
    return result;
}
}
std::shared_ptr<const SylvesterInverseBound> map_sylvester_inverse_bound(const MapPtr& map) {
    if(!map||!map->bound)throw std::invalid_argument("inverse analysis requires resolved mathematical endpoints");
    {std::lock_guard lock(map->mutex);if(map->sylvester_inverse_checked)return map->sylvester_inverse;}
    std::shared_ptr<const SylvesterInverseBound> result;
    try {
        if(auto split=map_sylvester_split(map);split&&!split->remainder.empty()) {
            ProofBudget budget;const auto n=map->source.numeric_dim();
            budget.storage(n);budget.spend(n);
            auto left=exact_coordinates(split->principal.left,budget),right=exact_coordinates(split->principal.right,budget);
            if(!left||!right||!n)throw Unproved("Sylvester coercivity needs exact complete coefficient evidence");
            const auto diagonal_only=[](const ExactEntries& entries) {
                return std::all_of(entries.begin(),entries.end(),[](const auto& item){return item.first.first==item.first.second||!item.second;});
            };
            bool diagonal=diagonal_only(*left)&&diagonal_only(*right);
            const auto scalar_identity=[&](const ExactEntries& entries) {
                ExactComplex diagonal;
                if(auto first=entries.find({0,0});first!=entries.end())diagonal=first->second;
                for(const auto& [ij,value]:entries)if(ij.first!=ij.second&&bool(value))return false;
                for(std::size_t i=0;i<n;++i) {
                    const auto entry=entries.find({i,i});
                    if((entry==entries.end()?ExactComplex{}:entry->second)!=diagonal)return false;
                }
                return true;
            };
            // Scalar principal parts add no useful numerical preconditioning.
            // Retain diagonal/SCC solves and their compressed support before
            // considering the existing unpreconditioned contraction route.
            if(scalar_identity(*left)&&scalar_identity(*right))throw Unproved("scalar principal part needs no Sylvester preconditioner");
            const auto alpha=accretive_lower_bound(*left,n,budget)+accretive_lower_bound(*right,n,budget);
            if(alpha<=Rational(0))throw Unproved("Sylvester principal part has no positive coercivity bound");
            Rational rho;
            for(const auto& row:split->remainder) {
                const auto coefficient=exact_constant(row.coefficient,budget);
                auto a=exact_coordinates(row.left,budget),b=exact_coordinates(row.right,budget);
                if(!a||!b)throw Unproved("bilateral perturbation needs exact complete coefficient evidence");
                diagonal=diagonal&&diagonal_only(*a)&&diagonal_only(*b);
                rho=rho+absolute_l1(coefficient)*induced_two_bound(*a,budget)*induced_two_bound(*b,budget);
                budget.coefficient(rho.bit_size());
                if(rho>=alpha)throw Unproved("complete perturbation bound does not establish invertibility");
            }
            if(diagonal)throw Unproved("complete diagonal equations retain their direct inverse");
            // Re <X, M X> >= alpha ||X||_F^2 establishes ||M^-1||<=1/alpha.
            // The complete R is retained; a Neumann bound then controls L^-1.
            const auto q=upper_float(rho/alpha),inverse=upper_float(Rational(1)/(alpha-rho));
            if(q<1&&inverse>0)result=std::make_shared<SylvesterInverseBound>(SylvesterInverseBound{split,q,inverse});
        }
    } catch(const Unproved&) {}
    std::lock_guard lock(map->mutex);
    if(!map->sylvester_inverse_checked){map->sylvester_inverse=std::move(result);map->sylvester_inverse_checked=true;}
    return map->sylvester_inverse;
}
} // namespace hb::structure
