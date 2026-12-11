#include "algebra/expression.hpp"
#include "algebra/placement.hpp"
#include "algebra/time.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <unordered_map>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hb::algebra {
namespace {
std::atomic<std::uint64_t> next_node{1};
const std::string& symbol_namespace() {
    static const std::string ns = [] {
        std::random_device rd;
        std::ostringstream out;
        out << std::hex << rd() << rd() << rd() << rd();
        return out.str();
    }();
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    // The namespace is immutable within one process. Keep the fork check, but
    // do not rebuild the same prefix for every small expression node.
    thread_local long owner = -1;
    thread_local std::string prefix;
    if (owner != pid) {
        prefix = ns + ":" + std::to_string(pid) + ":";
        owner = pid;
    }
    return prefix;
}
bool finite(ScalarValue value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}
Expr clone(const Expr& expr) {
    auto out = std::make_shared<Expression>(*expr);
    out->id = next_node.fetch_add(1, std::memory_order_relaxed);
    return out;
}
ScalarValue apply_scalar(const std::string& op, ScalarValue a, ScalarValue b = {}) {
    if (op == "add") return a + b;
    if (op == "mul") return a * b;
    if (op == "div") {
        if (b == ScalarValue{}) throw ScalarDivisionByZero("complex division by zero");
        return a / b;
    }
    if (op == "pow") {
        if (a == ScalarValue{} && (b.imag() != 0 || b.real() < 0))
            throw ScalarDivisionByZero("zero cannot be raised to a negative or complex power");
        // Match the shared CPU/device scalar program. exp(b*log(0)) cannot
        // represent the ordinary zero-base real-power convention, including 0**0.
        if (b.imag() == 0 && a.imag() == 0 && a.real() >= 0)
            return {std::pow(a.real(), b.real()), a.imag()};
        return std::pow(a, b);
    }
    if (op == "neg") return -a;
    if (op == "conj") return std::conj(a);
    if (op == "exp") return std::exp(a);
    if (op == "sin") return std::sin(a);
    if (op == "cos") return std::cos(a);
    if (op == "sqrt") return std::sqrt(a);
    if (op == "log") {
        if (a == ScalarValue{}) throw std::domain_error("math domain error");
        return std::log(a);
    }
    if (op == "abs") return std::abs(a);
    throw UnsupportedScalar("unsupported scalar instruction: " + op);
}
}

bool Operand::operator==(const Operand& other) const {
    return (symbol == other.symbol || symbol->identity == other.symbol->identity) && occurrence == other.occurrence;
}
bool Expression::open() const noexcept { return source.is_empty(); }
bool Expression::scalar() const noexcept { return source.is_unit() && target.is_unit(); }
bool Expression::endomorphism() const { return !open() && source == target; }
unsigned Expression::linear_kind() const noexcept {
    return unsigned(source.is_unit()) | (unsigned(target.is_unit()) << 1);
}

Expr make_expression(std::string operation, std::vector<Expr> children,
                     Space source, Space target, bool scoped, ScalarValue value,
                     BigInt integer, std::vector<std::size_t> indices,
                     std::shared_ptr<const LeafData> leaf, Rational frequency) {
    if (source.is_empty() != target.is_empty())
        throw AlgebraError("an unresolved linear map must leave both endpoints open");
    if (source.is_empty() && scoped)
        throw AlgebraError("an open expression has no endpoints to declare");
    auto out = std::make_shared<Expression>();
    out->operation = std::move(operation);
    out->children = std::move(children);
    out->source = std::move(source); out->target = std::move(target);
    out->scoped = scoped; out->value = value; out->integer = std::move(integer);
    out->indices = std::move(indices); out->leaf = std::move(leaf);
    out->frequency = std::move(frequency);
    out->id = next_node.fetch_add(1, std::memory_order_relaxed);
    auto symbol = std::make_shared<OperandSymbol>();
    symbol->identity = symbol_namespace() + std::to_string(out->id);
    out->operand = std::make_shared<Operand>(Operand{std::move(symbol), {}});
    out->has_resident=out->operation=="buffer";
    out->owns_callback=out->operation=="time"&&bool(out->leaf);
    for(const auto& child:out->children){
        if(!child)throw std::invalid_argument("an expression child cannot be null");
        out->has_resident=out->has_resident||child->has_resident;
        out->owns_callback=out->owns_callback||child->owns_callback;
    }
    const bool erased = out->operation == "zero" || (out->operation == "power" && out->integer == 0);
    if (!erased) {
        out->has_piecewise = out->operation == "piecewise";
        out->timed = out->operation == "time" || out->operation == "harmonic" || out->has_piecewise;
        out->has_callback = out->operation == "time" && bool(out->leaf);
        for (const auto& child : out->children) {
            out->timed = out->timed || child->timed;
            out->has_callback = out->has_callback || child->has_callback;
            out->has_piecewise = out->has_piecewise || child->has_piecewise;
        }
    }
    return out;
}
Expr with_scope(const Expr& expr) {
    if (expr->open()) throw AlgebraError("an open expression has no endpoints to declare");
    if (expr->scoped) return expr;
    auto out = std::make_shared<Expression>(*expr);
    out->scoped = true; out->id = next_node.fetch_add(1, std::memory_order_relaxed);
    return out;
}
Expr with_properties(const Expr& expr, MathematicalProperties properties) {
    const auto facts = merge_properties(expr->facts,properties);
    if(property_bits(facts)==property_bits(expr->facts))return expr;
    auto out = std::make_shared<Expression>(*expr);
    out->facts = facts;
    const auto known=out->property_proof.bits.load(std::memory_order_acquire);
    if(known)out->property_proof.bits.store(property_bits(property_implications(
        merge_properties(properties_from_bits(known),facts))),std::memory_order_release);
    out->id = next_node.fetch_add(1, std::memory_order_relaxed);
    return out;
}
Expr with_operand(const Expr& expr, std::shared_ptr<const Operand> operand) {
    if (expr->operand == operand) return expr;
    auto out = std::make_shared<Expression>(*expr);
    out->operand = std::move(operand); out->id = next_node.fetch_add(1, std::memory_order_relaxed);
    return out;
}
Expr as_placement(const Expr& expr, const Expr& original, std::vector<Space> occurrence) {
    return with_operand(with_scope(expr), std::make_shared<Operand>(Operand{original->operand->symbol, std::move(occurrence)}));
}
Expr literal(ScalarValue value) {
    if (!finite(value)) throw std::invalid_argument("scalar coefficient must be finite");
    return make_expression("scalar", {}, Space::unit(), Space::unit(), false, value);
}
Expr scale_expression(const Expr& expression, const Expr& coefficient, bool divide) {
    if (!coefficient->scalar()) throw AlgebraError("a scalar coefficient must be a scalar expression");
    auto factor = divide ? make_expression("reciprocal", {coefficient}, Space::unit(), Space::unit()) : coefficient;
    return make_expression("scale", {std::move(factor), expression}, expression->source, expression->target, expression->scoped);
}
Expr dagger_expression(const Expr& expression) {
    // Public dagger retains its declared amplitude identity. The resolver's
    // adjoint helper may simplify double daggers while binding open endpoints.
    return expression->open() ? adjoint_expression(expression) :
        make_expression("dag", {expression}, expression->target, expression->source, expression->scoped);
}
std::vector<Expr> basis_expressions(const Space& space) {
    if (space.is_empty()) throw AlgebraError("basis vectors require a declared Hilbert space");
    const auto dimension = space.numeric_dim();
    std::vector<Expr> result;
    result.reserve(dimension);
    for (std::size_t i = 0; i < dimension; ++i)
        result.push_back(make_expression("basis", {}, Space::unit(), space, false, {}, BigInt(i)));
    return result;
}
Expr numeric_scalar(ScalarValue value) {
    if (!finite(value)) throw std::invalid_argument("computed scalar must be finite");
    return make_expression("numeric_scalar", {}, Space::unit(), Space::unit(), false, value);
}
Expr zero_expression(const Space& space) {
    return space.is_unit() ? literal(0.) : make_expression("zero", {}, space, space);
}
Expr identity_expression(const Space& space) {
    return space.is_unit() ? with_scope(literal(1.)) : make_expression("identity", {}, space, space, true);
}
Expr inclusion_expression(const Space& ambient, const Space& local) {
    if (!is_subspace(local, ambient)) throw AlgebraError("the requested source is not a configuration subspace");
    if (local == ambient) return identity_expression(local);
    // Indices are intentionally absent. Numerical preparation computes just
    // the required injection from these owned mathematical endpoints.
    return make_expression("indices", {}, local, ambient, true);
}
Expr tensor_expression(const Expr& lhs, const Expr& rhs) {
    if (lhs->open() || rhs->open()) throw AlgebraError("tensor maps need complete endpoints");
    auto source = tensor_product({lhs->source, rhs->source});
    auto target = tensor_product({lhs->target, rhs->target});
    auto left = lhs, right = rhs;
    auto reversed = [](const Space& a, const Space& b) {
        auto result = factors(b), tail = factors(a);
        result.insert(result.end(), tail.begin(), tail.end());
        return result;
    };
    if (reversed(lhs->source, rhs->source) == factors(source) &&
        reversed(lhs->target, rhs->target) == factors(target)) std::swap(left, right);
    return make_expression("tensor", {left, right}, std::move(source), std::move(target));
}
Expr binary_expression(const std::string& operation, const Expr& left, const Expr& right) {
    if (operation == "compose") {
        if (left->scalar())
            return make_expression(right->scalar() ? "mul" : "scale", {left, right}, right->source, right->target, right->scoped);
        if (right->scalar())
            return make_expression("scale", {right, left}, left->source, left->target, left->scoped);
    }
    const bool same = operation == "add" ? left->source == right->source && left->target == right->target
                                          : left->source == right->target;
    Expr result;
    if (same && !left->open() && !right->open()) {
        if (left->operation == right->operation && (left->operation == "lift" || left->operation == "sum"))
            result = bound_binary(operation, left, right);
        else
            return make_expression(operation, {left, right}, operation == "add" ? left->source : right->source,
                                   left->target, left->scoped || right->scoped);
    } else result = contextual_binary(operation, left, right);
    return !result->open() && (left->scoped || right->scoped) ? with_scope(result) : result;
}
Expr power_expression(const Expr& original, const BigInt& exponent) {
    if (exponent < 0) throw std::invalid_argument("operator powers require a nonnegative integer");
    auto expr = original;
    if (expr->open()) {
        try { expr = resolve_ambient(expr); }
        catch (const ContextRequired&) {
            if (!square_only(expr)) throw AlgebraError("operator powers require a declared common source and target");
        }
    } else if (!expr->endomorphism()) throw AlgebraError("operator powers require the same source and target space");
    return make_expression("power", {expr}, expr->source, expr->target, expr->scoped, {}, exponent);
}

ScalarProgram scalar_programs(const std::vector<Expr>& expressions, const ScalarResolver& resolve) {
    ScalarProgram output;
    std::unordered_map<std::uint64_t, std::size_t> seen;
    std::map<std::string, std::size_t> shared;
    auto emit = [&](std::string op, std::vector<std::size_t> operands, ScalarValue value = {}, Expr callback = {}) {
        std::string key = op;
        for (auto index : operands) { key += ':'; key += std::to_string(index); }
        if (op == "const" || op == "select_interval") {
            const double re = value.real(), im = value.imag();
            key.append(reinterpret_cast<const char*>(&re), sizeof re);
            key.append(reinterpret_cast<const char*>(&im), sizeof im);
        }
        if (callback) { key += ':'; key += std::to_string(callback->id); }
        const auto found = shared.find(key);
        if (found != shared.end()) return found->second;
        const auto result = output.instructions.size();
        output.instructions.push_back({std::move(op), std::move(operands), value, std::move(callback)});
        shared.emplace(std::move(key), result);
        return result;
    };
    std::function<std::size_t(const Expr&)> visit = [&](const Expr& expr) -> std::size_t {
        if (!expr->scalar()) throw AlgebraError("scalar_program requires scalar expressions");
        auto found = seen.find(expr->id);
        if (found != seen.end()) return found->second;
        const auto& op = expr->operation;
        const auto& args = expr->children;
        std::size_t result;
        if (op == "scalar" || op == "numeric_scalar") result = emit("const", {}, expr->value);
        else if (op == "time") result = emit(expr->leaf ? "callback" : "time", {}, {}, expr->leaf ? expr : Expr{});
        else if (op == "harmonic") {
            auto coefficient = emit("const", {}, ScalarValue(0, expr->frequency.real64()));
            result = emit("exp", {emit("mul", {coefficient, emit("time", {})})});
        } else if (op == "piecewise") {
            const auto leaf=std::dynamic_pointer_cast<const PiecewiseIntervals>(expr->leaf);
            if(!leaf)throw UnsupportedScalar("piecewise expression has no intervals");
            result=visit(args.at(0));
            for(std::size_t i=0;i<leaf->intervals.size();++i){
                const auto [start,end]=leaf->intervals[i];
                result=emit("select_interval",{visit(args.at(i+1)),result},{start,end});
            }
        } else if (op == "reciprocal") result = emit("div", {emit("const", {}, 1.), visit(args.at(0))});
        else if (op == "scale" || op == "mul") result = emit("mul", {visit(args.at(0)), visit(args.at(1))});
        else if (op == "dag" || op == "conj") result = emit("conj", {visit(args.at(0))});
        else if (op == "add" || op == "div" || op == "pow") result = emit(op, {visit(args.at(0)), visit(args.at(1))});
        else if (op == "neg" || op == "exp" || op == "sin" || op == "cos" || op == "sqrt" || op == "log" || op == "abs")
            result = emit(op, {visit(args.at(0))});
        else {
            if (!resolve) throw UnsupportedScalar("unsupported scalar expression: " + op);
            const auto replacement = resolve(expr);
            if (!replacement || replacement == expr) throw UnsupportedScalar("scalar resolver did not resolve " + op);
            result = visit(replacement);
        }
        seen.emplace(expr->id, result);
        return result;
    };
    for (const auto& expression : expressions) output.roots.push_back(visit(expression));
    return output;
}
ScalarValue evaluate_scalar(const Expr& expr, std::optional<double> time, const ScalarResolver& resolve) {
    if (time && !std::isfinite(*time)) throw std::invalid_argument("time must be finite");
    if(expr->has_piecewise){
        if(!time)throw std::invalid_argument("supply time to evaluate a time-dependent expression");
        return evaluate_scalar(time_branch(expr,*time),time,resolve);
    }
    if (expr->operation == "scalar" || expr->operation == "numeric_scalar") {
        if (!finite(expr->value)) throw std::invalid_argument("non-finite expression");
        return expr->value;
    }
    const auto program = scalar_programs({expr}, resolve);
    std::vector<ScalarValue> registers;
    registers.reserve(program.instructions.size());
    for (const auto& instruction : program.instructions) {
        ScalarValue result;
        const auto& op = instruction.operation;
        if (op == "const") result = instruction.value;
        else if (op == "time" || op == "callback") {
            if (!time) throw std::invalid_argument("supply time to evaluate a time-dependent expression");
            if (op == "time") result = *time;
            else {
                const auto leaf = std::dynamic_pointer_cast<const CallbackLeaf>(instruction.callback->leaf);
                if (!leaf) throw UnsupportedScalar("scalar callback has no callable adapter");
                result = leaf->function(*time);
            }
        } else result = apply_scalar(op, registers.at(instruction.operands.at(0)),
                                     instruction.operands.size() > 1 ? registers.at(instruction.operands[1]) : ScalarValue{});
        if (!finite(result)) throw std::invalid_argument("non-finite expression");
        registers.push_back(result);
    }
    return registers.at(program.roots.at(0));
}
bool scalar_is_real(const Expr& expr) {
    std::unordered_map<std::uint64_t, bool> memo;
    std::function<bool(const Expr&)> real = [&](const Expr& node) {
        if (auto it = memo.find(node->id); it != memo.end()) return it->second;
        const auto& op = node->operation;
        bool result = false;
        if (op == "scalar") result = node->value.imag() == 0.;
        else if(op=="piecewise")result=std::all_of(node->children.begin(),node->children.end(),real);
        else if ((op == "time" && !node->leaf) || op == "abs") result = true;
        else if (op == "dag" || op == "conj" || op == "neg" || op == "reciprocal" || op == "exp" || op == "sin" || op == "cos")
            result = real(node->children.at(0));
        else if (op == "add" || op == "scale" || op == "mul" || op == "div")
            result = real(node->children.at(0)) && real(node->children.at(1));
        else if (op == "pow" && real(node->children.at(0)) && !node->children.at(1)->timed) {
            try {
                const auto power = evaluate_scalar(node->children[1]);
                result = power.imag() == 0. && std::floor(power.real()) == power.real();
            } catch (const UnsupportedScalar&) {}
        }
        memo.emplace(node->id, result);
        return result;
    };
    return real(expr);
}
Expr freeze_expression(const Expr& expr, double time, const ScalarResolver& resolve) {
    if (!std::isfinite(time)) throw std::invalid_argument("time must be finite");
    std::unordered_map<std::uint64_t, Expr> memo;
    std::function<Expr(const Expr&)> visit = [&](const Expr& node) -> Expr {
        if (!node->timed) return node;
        if (auto it = memo.find(node->id); it != memo.end()) return it->second;
        // Freeze shared children first so one declared callback is evaluated
        // once even when it participates in several separate scalar roots.
        // Coordinate-derived scalars then reach their resolver with fixed
        // mathematical children, just like an explicitly frozen operator.
        Expr result;
        const auto& op = node->operation;
        if (op == "piecewise") {
            result=visit(node->children.at(piecewise_child(node,time)));
        } else if (op == "time") {
            result = node->leaf ? numeric_scalar(evaluate_scalar(node, time, resolve)) : literal(time);
        } else if (op == "harmonic") {
            // A rounded phase is a numerical value, not an exact rational
            // coefficient or a proof that its original frequency vanished.
            result = node->frequency ? numeric_scalar(evaluate_scalar(node, time, resolve)) : literal(1.);
        } else {
            std::vector<Expr> children;
            for (const auto& child : node->children) {
                auto fixed = visit(child);
                if (!node->scalar() && child->scalar() && child->timed)
                    evaluate_scalar(fixed, {}, resolve);
                children.push_back(std::move(fixed));
            }
            result = make_expression(op, std::move(children), node->source, node->target,
                                     node->scoped, node->value, node->integer, node->indices, node->leaf, node->frequency);
            const bool arithmetic = op == "reciprocal" || op == "scale" || op == "mul" ||
                op == "dag" || op == "conj" || op == "add" || op == "div" || op == "pow" ||
                op == "neg" || op == "exp" || op == "sin" || op == "cos" || op == "sqrt" ||
                op == "log" || op == "abs";
            if (node->scalar() && !arithmetic)
                result = numeric_scalar(evaluate_scalar(result, {}, resolve));
            // Retain the constant mathematical DAG. Folding its floating
            // result into a literal would turn rounded zero into exact zero.
        }
        memo.emplace(node->id, result);
        return result;
    };
    auto result = visit(expr);
    if (expr->scalar() && expr->timed) evaluate_scalar(result, {}, resolve);
    return result;
}
} // namespace hb::algebra
