#pragma once

#include "algebra/spaces.hpp"
#include "algebra/exact.hpp"
#include "algebra/coordinates.hpp"
#include "algebra/properties.hpp"

#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hb::algebra {

using ScalarValue = std::complex<double>;
struct Expression;
using Expr = std::shared_ptr<const Expression>;

// A mathematical leaf may own host coordinates or a numerical resident value.
// The algebra has no dependency on Runtime, a device, or a language binding.
struct LeafData {
    virtual ~LeafData() = default;
    virtual CoordinateRelationPtr support() const { return {}; }
};
struct DenseLeaf final : LeafData {
    std::vector<ScalarValue> values; // canonical, column major
    explicit DenseLeaf(std::vector<ScalarValue> data) : values(std::move(data)) {}
};
struct SparseLeaf final : LeafData {
    std::vector<ScalarValue> values;
    std::vector<std::size_t> columns, offsets;
    SparseLeaf(std::vector<ScalarValue> data, std::vector<std::size_t> cols,
               std::vector<std::size_t> rows)
        : values(std::move(data)), columns(std::move(cols)), offsets(std::move(rows)) {}
};
struct CallbackLeaf : LeafData {
    std::function<ScalarValue(double)> function;
    explicit CallbackLeaf(std::function<ScalarValue(double)> f) : function(std::move(f)) {}
};

// Symbols identify declared coherent amplitudes, not addresses or stored arrays.
// A placement keeps the symbol and adds its complete mathematical occurrence.
struct OperandSymbol { std::string identity; };
struct Operand : std::enable_shared_from_this<Operand> {
    std::shared_ptr<const OperandSymbol> symbol;
    std::vector<Space> occurrence;
    Operand(std::shared_ptr<const OperandSymbol> symbol,std::vector<Space> occurrence)
        :symbol(std::move(symbol)),occurrence(std::move(occurrence)){}
    bool operator==(const Operand& other) const;
};

// Children and endpoints are owned here. Python views never own another DAG.
// Default/empty Space is the internal OPEN marker, distinct from UNIT.
struct Expression : std::enable_shared_from_this<Expression> {
    std::string operation;
    std::vector<Expr> children;
    Space source, target;
    bool scoped = false;
    ScalarValue value = 0.;
    BigInt integer = 0;               // basis index, power, contiguous inclusion offset
    std::vector<std::size_t> indices; // tensor axes or explicit inclusion positions
    Rational frequency;             // exact Fourier frequency, including difference modes
    std::shared_ptr<const LeafData> leaf;
    std::shared_ptr<const Operand> operand;
    std::uint64_t id = 0;             // process-local cache identity, never physical identity
    bool timed = false, has_callback = false, has_resident = false, has_piecewise = false;
    // Mathematical annihilation can remove evaluation without removing an
    // owned child (for example A**0). Lifecycle management still sees that
    // child's callback declaration even though it must never be executed.
    bool owns_callback = false;
    MathematicalProperties facts;
    mutable PropertyCache property_proof;

    bool open() const noexcept;
    bool scalar() const noexcept;
    bool endomorphism() const;
    // The language view only needs these two endpoint facts to choose its
    // public type. It need not export and rewrap both physical spaces.
    unsigned linear_kind() const noexcept;
};

Expr make_expression(std::string operation, std::vector<Expr> children,
                     Space source, Space target, bool scoped = false,
                     ScalarValue value = 0., BigInt integer = 0,
                     std::vector<std::size_t> indices = {},
                     std::shared_ptr<const LeafData> leaf = {},
                     Rational frequency = Rational{});
Expr with_scope(const Expr& expr);
Expr with_properties(const Expr& expr, MathematicalProperties properties);
Expr with_operand(const Expr& expr, std::shared_ptr<const Operand> operand);
Expr as_placement(const Expr& expr, const Expr& original, std::vector<Space> occurrence);
Expr literal(ScalarValue value);
Expr scale_expression(const Expr& expression, const Expr& coefficient, bool divide = false);
Expr dagger_expression(const Expr& expression);
std::vector<Expr> basis_expressions(const Space& space);
// A computed scalar has a floating value but no exact coefficient certificate.
// In particular a rounded zero cannot remove mathematical support.
Expr numeric_scalar(ScalarValue value);
Expr zero_expression(const Space& space);
Expr identity_expression(const Space& space);
Expr inclusion_expression(const Space& ambient, const Space& local);
Expr tensor_expression(const Expr& left, const Expr& right);
Expr adjoint_expression(const Expr& expr);
Expr binary_expression(const std::string& operation, const Expr& left, const Expr& right);
Expr power_expression(const Expr& expr, const BigInt& exponent);
Expr freeze_expression(const Expr& expr, double time,
                       const std::function<Expr(const Expr&)>& resolve = {});

struct UnsupportedScalar : std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct ScalarDivisionByZero : std::domain_error { using std::domain_error::domain_error; };
struct ScalarInstruction {
    std::string operation;
    std::vector<std::size_t> operands;
    ScalarValue value = 0.;
    Expr callback;
};
struct ScalarProgram {
    std::vector<ScalarInstruction> instructions;
    std::vector<std::size_t> roots;
};
using ScalarResolver = std::function<Expr(const Expr&)>;
ScalarProgram scalar_programs(const std::vector<Expr>& expressions,
                              const ScalarResolver& resolve = {});
ScalarValue evaluate_scalar(const Expr& expr, std::optional<double> time = {},
                            const ScalarResolver& resolve = {});
bool scalar_is_real(const Expr& expr);

} // namespace hb::algebra
