#include "structure/scalar_proof.hpp"
#include "algebra/placement.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace hb::structure {
using namespace algebra;
namespace {
ExactComplex constant_visit(const Expr& expression, ProofBudget& budget,
                            std::unordered_map<std::uint64_t, ExactComplex>& saved) {
    auto found = saved.find(expression->id);
    if (found != saved.end()) return found->second;
    ProofFrame frame(budget);
    budget.spend();
    const auto& operation = expression->operation;
    std::vector<ExactComplex> args;
    for (const auto& child : expression->children) args.push_back(constant_visit(child, budget, saved));
    ExactComplex value;
    if (operation == "scalar") value = ExactComplex(expression->value);
    else if (operation == "zero") value = ExactComplex(0);
    else if (operation == "identity" && expression->scalar()) value = ExactComplex(1);
    else if (operation == "add") value = args[0] + args[1];
    else if (operation == "mul" || operation == "scale") value = args[0] * args[1];
    else if (operation == "div") value = args[0] / args[1];
    else if (operation == "reciprocal") value = ExactComplex(1) / args[0];
    else if (operation == "neg") value = -args[0];
    else if (operation == "conj" || operation == "dag") value = args[0].conjugate();
    else if (operation == "pow" || operation == "power") {
        ExactComplex exponent = operation == "power" ? ExactComplex(Rational(expression->integer)) : args[1];
        if (exponent.imag || !exponent.real.integer() || exponent.real < Rational(-4096) || exponent.real > Rational(4096))
            throw Unproved("nonrational or excessive structural exponent");
        value = args[0].power(exponent.real.numerator().convert_to<long>(), budget);
    } else if (operation == "exp" || operation == "cos" || operation == "sin") {
        if (args[0]) throw Unproved("transcendental structural constant");
        value = ExactComplex(operation == "sin" ? 0 : 1);
    } else if (operation == "sqrt" || operation == "abs") {
        ExactComplex square = operation == "abs" ? args[0]*args[0].conjugate() : args[0];
        if (square.imag) throw Unproved("irrational structural constant");
        value = ExactComplex(exact_sqrt(square.real));
    } else if (operation == "harmonic" && !expression->frequency) value = ExactComplex(1);
    else throw Unproved("coefficient has no bounded exact rational proof");
    budget.spend(1 + value.bit_size()/64);
    budget.coefficient(value.bit_size());
    saved.emplace(expression->id, value);
    return value;
}

template<typename T> T one() { return T(1); }
template<typename T> T conjugate(const T& value) { return std::conj(value); }
template<> ExactComplex conjugate(const ExactComplex& value) { return value.conjugate(); }
template<typename T> bool nonzero(const T& value) { return value != T(0); }
template<> bool nonzero(const ExactComplex& value) { return bool(value); }
template<typename T> T constant(const Expr& expression, ProofBudget& budget);
template<> ExactComplex constant(const Expr& expression, ProofBudget& budget) { return exact_constant(expression, budget); }
template<> std::complex<double> constant(const Expr& expression, ProofBudget&) { return evaluate_scalar(expression); }

template<typename T> struct Affine {
    T offset;
    ExactComplex slope;
};

template<typename T> class ModeReader {
    using Modes = std::map<Rational, T>;
    ProofBudget& budget;
    const ModesResolver& resolver;
    std::unordered_map<std::uint64_t, std::optional<Modes>> saved;
    std::unordered_map<std::uint64_t, std::optional<Affine<T>>> affine_saved;
    std::size_t retained=0;
    void account(const Modes& modes){
        budget.storage(modes.size());budget.spend(modes.size());
        for(const auto&[frequency,value]:modes){
            budget.coefficient(frequency.bit_size());
            if constexpr(std::is_same_v<T,ExactComplex>)budget.coefficient(value.bit_size());
            else budget.coefficient(128);
        }
    }
    Modes product(const Modes& a, const Modes& b) {
        if (a.size() && b.size() > budget.entries/a.size()) throw Unproved("Fourier product budget exceeded");
        Modes result;
        for (const auto& [u,x] : a) for (const auto& [v,y] : b) {
            budget.spend(1 + (u.bit_size()+v.bit_size())/64);
            result[u+v] += x*y;
            if constexpr(std::is_same_v<T,ExactComplex>) budget.coefficient(result[u+v].bit_size());
        }
        budget.storage(result.size());
        return result;
    }
    std::optional<Modes> inverse(const Modes& modes) {
        const std::pair<const Rational,T>* item = nullptr;
        for (const auto& p : modes) if (nonzero(p.second)) {
            if (item) return {};
            item = &p;
        }
        if (!item) throw std::domain_error("complex division by zero");
        return Modes{{-item->first, one<T>()/item->second}};
    }
    std::optional<Affine<T>> affine(const Expr& node) {
        auto known = affine_saved.find(node->id);
        if (known != affine_saved.end()) return known->second;
        ProofFrame frame(budget);
        auto result = affine_impl(node);
        if(result){budget.coefficient(result->slope.bit_size());if constexpr(std::is_same_v<T,ExactComplex>)budget.coefficient(result->offset.bit_size());}
        if(affine_saved.size()<1024)affine_saved.emplace(node->id, result);
        return result;
    }
    std::optional<Affine<T>> affine_impl(const Expr& node) {
        budget.spend();
        const auto& operation = node->operation;
        if (!node->timed) {
            auto modes = read(node);
            if (!modes) return {};
            return Affine<T>{modes->count(Rational(0)) ? modes->at(Rational(0)) : T(0), {}};
        }
        if (operation == "time") return node->leaf ? std::optional<Affine<T>>{} : Affine<T>{T(0), ExactComplex(1)};
        if (node->children.size()==1) {
            auto a = affine(node->children[0]);
            if (!a) return {};
            if (operation == "neg") return Affine<T>{-a->offset,-a->slope};
            if (operation == "dag" || operation == "conj") return Affine<T>{conjugate(a->offset),a->slope.conjugate()};
            if (operation == "reciprocal" && !a->slope) return Affine<T>{one<T>()/a->offset,{}};
        }
        if (node->children.size()==2) {
            auto a = affine(node->children[0]), b = affine(node->children[1]);
            if (!a || !b) return {};
            if (operation == "add") return Affine<T>{a->offset+b->offset,a->slope+b->slope};
            if (operation == "mul" || operation == "scale") {
                if (!a->slope) return Affine<T>{a->offset*b->offset,b->slope*exact_constant(node->children[0],budget)};
                if (!b->slope) return Affine<T>{a->offset*b->offset,a->slope*exact_constant(node->children[1],budget)};
            }
            if (operation == "div" && !b->slope)
                return Affine<T>{a->offset/b->offset,a->slope/exact_constant(node->children[1],budget)};
            if (operation == "pow" && !b->slope) {
                auto exponent = exact_constant(node->children[1],budget);
                if (!exponent) return Affine<T>{one<T>(),{}};
                if (exponent == ExactComplex(1)) return a;
            }
        }
        return {};
    }
    std::optional<Modes> phase(const std::string& operation, const Affine<T>& a) {
        if constexpr (std::is_same_v<T,ExactComplex>) {
            if (a.offset) return {};
            if (!a.slope) return Modes{{Rational(0),ExactComplex(operation=="sin"?0:1)}};
            if (operation=="exp" && !a.slope.real) return Modes{{a.slope.imag,ExactComplex(1)}};
            if ((operation=="cos" || operation=="sin") && !a.slope.imag) {
                ExactComplex plus = operation=="cos" ? ExactComplex(Rational(1,2)) : ExactComplex(Rational(0),Rational(-1,2));
                return Modes{{a.slope.real,plus},{-a.slope.real,operation=="cos"?plus:-plus}};
            }
        } else {
            if (!a.slope) {
                T value = operation=="exp" ? std::exp(a.offset) : operation=="cos" ? std::cos(a.offset) : std::sin(a.offset);
                return Modes{{Rational(0),value}};
            }
            if (operation=="exp" && !a.slope.real) return Modes{{a.slope.imag,std::exp(a.offset)}};
            if ((operation=="cos" || operation=="sin") && !a.slope.imag) {
                T plus=std::exp(T(0,1)*a.offset), minus=std::exp(T(0,-1)*a.offset);
                if (operation=="cos") return Modes{{a.slope.real,plus/2.},{-a.slope.real,minus/2.}};
                return Modes{{a.slope.real,plus/T(0,2)},{-a.slope.real,-minus/T(0,2)}};
            }
        }
        return {};
    }
    std::optional<Modes> visit(const Expr& node) {
        budget.spend();
        const auto& operation = node->operation;
        if (operation == "compose") {
            if constexpr (std::is_same_v<T,std::complex<double>>) {
                if (resolver) return resolver(node);
            }
            return {};
        }
        if (!node->timed) return Modes{{Rational(0),constant<T>(node,budget)}};
        if (operation == "harmonic") return Modes{{node->frequency,one<T>()}};
        if (operation=="exp" || operation=="cos" || operation=="sin") {
            auto parts=affine(node->children[0]);
            return parts ? phase(operation,*parts) : std::optional<Modes>{};
        }
        if (operation=="dag" || operation=="conj" || operation=="neg" || operation=="reciprocal") {
            auto modes=read(node->children[0]);
            if (!modes) return {};
            if (operation=="reciprocal") return inverse(*modes);
            Modes result;
            for (const auto& [w,x]:*modes) {
                if(operation=="neg") result.emplace(w,-x);
                else result.emplace(-w,conjugate(x));
            }
            return result;
        }
        if (operation=="add" || operation=="mul" || operation=="scale" || operation=="div") {
            auto a=read(node->children[0]),b=read(node->children[1]);
            if(!a || !b) return {};
            if(operation=="add") {
                for(const auto& [w,x]:*b) (*a)[w]+=x;
                budget.storage(a->size());
                return a;
            }
            if(operation=="div") b=inverse(*b);
            return b ? std::optional<Modes>(product(*a,*b)) : std::optional<Modes>{};
        }
        if(operation=="pow" && !node->children[1]->timed) {
            auto base=read(node->children[0]);
            if(!base) return {};
            auto exponent=exact_constant(node->children[1],budget);
            if(exponent.imag || !exponent.real.integer() || exponent.real < Rational(-4096) || exponent.real > Rational(4096)) return {};
            long n=exponent.real.numerator().template convert_to<long>();
            if(n<0) { base=inverse(*base); n=-n; }
            if(!base) return {};
            Modes result{{Rational(0),one<T>()}};
            while(n) { if(n&1) result=product(result,*base); n>>=1; if(n) *base=product(*base,*base); }
            return result;
        }
        return {};
    }
public:
    ModeReader(ProofBudget& b,const ModesResolver& r):budget(b),resolver(r){}
    std::optional<Modes> read(const Expr& expression) {
        auto known=saved.find(expression->id);
        if(known!=saved.end()){if(known->second)account(*known->second);return known->second;}
        ProofFrame frame(budget);
        auto result=visit(expression);
        if(result)account(*result);
        const auto cost=result?std::max<std::size_t>(1,result->size()):1;
        if(cost<=32768-retained&&saved.size()<1024){
            if(result)account(*result);
            saved.emplace(expression->id,result);retained+=cost;
        }
        return result;
    }
};
} // namespace

ExactComplex exact_constant(const Expr& expression, ProofBudget& budget) {
    std::unordered_map<std::uint64_t,ExactComplex> saved;
    return constant_visit(expression,budget,saved);
}
ExactComplex exact_constant(const Expr& expression) { ProofBudget budget; return exact_constant(expression,budget); }
std::optional<ExactModes> exact_scalar_modes(const Expr& expression, ProofBudget& budget) {
    if(!expression->scalar()) throw std::invalid_argument("scalar_modes requires a scalar expression");
    try { const ModesResolver no_resolver; return ModeReader<ExactComplex>(budget,no_resolver).read(expression); }
    catch(const Unproved&) { return {}; }
    catch(const UnsupportedScalar&) { return {}; }
}
std::optional<ExactModes> exact_scalar_modes(const Expr& expression) { ProofBudget budget; return exact_scalar_modes(expression,budget); }
std::optional<NumericModes> scalar_modes(const Expr& expression,const ModesResolver& resolve) {
    if(!expression->scalar()) throw std::invalid_argument("scalar_modes requires a scalar expression");
    ProofBudget budget;
    try { return ModeReader<std::complex<double>>(budget,resolve).read(expression); }
    catch(const Unproved&) { return {}; }
    catch(const UnsupportedScalar&) { return {}; }
}
double fundamental_period(const std::vector<Rational>& frequencies) {
    const auto unlimited=std::numeric_limits<double>::infinity();
    ProofBudget budget;
    ExactInteger denominator=1;
    try{
        for(const auto&w:frequencies)if(w){
            budget.spend(1+w.bit_size()/64);
            denominator=denominator/integer_gcd(denominator,w.denominator())*w.denominator();
            if(integer_bits(denominator)>budget.bits)return unlimited;
        }
        ExactInteger numerator=0;
        for(const auto&w:frequencies)if(w){budget.spend(1+w.bit_size()/64);numerator=integer_gcd(numerator,w.numerator()*(denominator/w.denominator()));}
        if(numerator==0)return unlimited;
        double omega=Rational(numerator,denominator).real64();
        return omega>0&&std::isfinite(omega)?6.283185307179586476925286766559/omega:unlimited;
    }catch(const Unproved&){return unlimited;}
}

} // namespace hb::structure
