#pragma once

#include "integration.hpp"
#include <functional>

namespace hb {

// Per-operation diagnostics, not solver policy inputs or a retained state.
struct ImplicitStatistics {
    bool used=false, declined=false;
    std::size_t accepted=0, rejected=0, matrices=0, actions=0, factorizations=0, solves=0;
    std::size_t corrections=0, refactorizations=0, workspace_bytes=0;
    double largest_stage_residual=0, largest_stage_budget_ratio=0;
};

using MatrixAt = std::function<const Array&(double)>;

// A precision/resource admission failure may return to an existing legal
// endpoint algorithm. Invalid mathematical inputs and arbitrary callback
// exceptions are never hidden by that fallback.
class ImplicitPrecisionFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// TR-BDF2 for a linear dissipative amplitude generator. The caller supplies
// A(t)+A(t)^H <= 0 on the COMPLETE space; this is not inferred from a few RHS
// probes. It implies ||(I-beta*h*A(t))^-1||_2 <= 1. All matrix evaluation,
// LU, residuals and step control stay in this Runtime. This endpoint method
// has no continuous extension and must not be used for event localization.
// reuse is an internal research/implementation choice, never a public option.
Array implicit_endpoint(Runtime&,const Array&,const Clock&,const MatrixAt&,
                        ImplicitStatistics&,bool reuse=true);

} // namespace hb
