#pragma once

#include "algebra/exact.hpp"
#include "algebra/expression.hpp"
#include <functional>
#include <map>
#include <optional>
#include <vector>

namespace hb::structure {

using algebra::Rational;
using algebra::ExactComplex;
using algebra::Expr;
using NumericModes = std::map<Rational, std::complex<double>>;
using ExactModes = std::map<Rational, ExactComplex>;
using ModesResolver = std::function<std::optional<NumericModes>(const Expr&)>;

ExactComplex exact_constant(const Expr& expression, algebra::ProofBudget& budget);
ExactComplex exact_constant(const Expr& expression);
std::optional<ExactModes> exact_scalar_modes(const Expr& expression, algebra::ProofBudget& budget);
std::optional<ExactModes> exact_scalar_modes(const Expr& expression);
std::optional<NumericModes> scalar_modes(const Expr& expression, const ModesResolver& resolve = {});
double fundamental_period(const std::vector<Rational>& frequencies);

struct OperatorTerm { Expr coefficient, action; };
using OperatorTerms = std::vector<OperatorTerm>;
OperatorTerms operator_terms(const Expr& expression, bool separate_summands = false, bool separate_time = true);
std::vector<Expr> linear_summands(const Expr& expression);
// Exact immutable expression equality within a bounded traversal. Numerical
// proximity and separately computed resident values are not equality proofs.
bool equal_expression(const Expr&, const Expr&, algebra::ProofBudget&);

} // namespace hb::structure
