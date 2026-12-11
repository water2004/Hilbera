#pragma once

#include "algebra/models.hpp"
#include "execution/context.hpp"
#include "dynamics/generator.hpp"

namespace hb::execution {

// One coarse operation keeps all native handles alive while holding the
// Runtime transaction. Mathematical preparation never crosses into Python.
double operation_tolerance(const Context&, const algebra::Space&, bool single_history = false);
bool validated_buffer(const Context&, const algebra::Expr&);
// Reuse the same immutable-state validation contract for array and product
// execution. Entries are weak and scoped to the selected Runtime Context.
bool known_valid_state(Context&, const algebra::Expr&, bool pure);
void remember_valid_state(Context&, const algebra::Expr&, bool pure);
// A joint state's density inputs must each be physical, before their trace
// phases or signs can cancel in the enclosing tensor product.
void validate_density_factors(Context&, const algebra::Expr&);
bool known_valid_density_factors(Context&, const algebra::Expr&);
void remember_valid_density_factors(Context&, const algebra::Expr&);
void validate_expression(Context&, const algebra::Expr&, bool pure, bool positive = false);
Resident state_resident(Context&, const algebra::Expr&, bool pure, bool positive = false);

struct DensityDiagnostics {
    Complex trace;
    double hermiticity_error, minimum_eigenvalue;
};
DensityDiagnostics density_diagnostics(Context&, const algebra::Expr&);
Complex trace_expression(Context&, const algebra::Expr&, const algebra::Space& space = {});
double norm_expression(Context&, const algebra::Expr&);
// Internal Hilbert-Schmidt reduction, including all product-sum Gram terms.
// The logarithm avoids overflow/underflow; numerical zero returns -infinity.
// An unresolved cancellation may materialize at most fallback_bytes of joint
// coefficients, and otherwise reports failure. This does not prove exact zero.
double log_frobenius_norm(Context&, const algebra::Expr&, std::size_t fallback_bytes = 8u << 20,
                         NormBound = NormBound::estimate);
algebra::Expr normalize_expression(Context&, const algebra::Expr&);
Complex expectation_expression(Context&, const algebra::Expr& state, const algebra::Expr& operation,
                               bool pure, bool positive = false);

struct OperationValue {
    algebra::Expr expression;
    bool pure = false, positive = false, normalized = false;
};
OperationValue partial_trace_expression(Context&, const algebra::Expr&, const algebra::Space& discarded,
                                       bool pure, bool density = false, bool positive = false);

StorageInfo instrument_storage_info(const algebra::InstrumentPtr&);
struct MeasurementOutcome {
    double probability = 0;
    OperationValue value;
};
std::vector<MeasurementOutcome> measurement_outcomes(Context&, const algebra::Expr& state,
    const algebra::InstrumentPtr&, bool pure, bool positive = false);
std::pair<std::size_t, OperationValue> measure(Context&, const algebra::Expr& state,
    const algebra::InstrumentPtr&, bool pure, bool positive = false, UniformCallback uniform = {});

} // namespace hb::execution
