#pragma once

#include "runtime/runtime.hpp"
#include <functional>
#include <optional>

namespace hb {

// A direct factorization on the complete coordinate domain. Strongly
// connected components only reorder equations; no right-hand-side support
// participates in analysis or permits an unexamined diagonal block.
class SparseLinearSolve {
public:
    static std::shared_ptr<SparseLinearSolve> prepare(Runtime&, std::size_t dimension,
        const std::vector<Index>& offsets, const std::vector<Index>& columns,
        const std::vector<Complex>& values, std::size_t byte_budget = 256u << 20);
    Array solve(Runtime&, const Array&,double rtol,double atol) const;
    std::size_t storage_bytes() const noexcept;
    std::size_t block_count() const noexcept;
    std::vector<Index> solution_support(const std::vector<Index>& rhs_support) const;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    explicit SparseLinearSolve(std::shared_ptr<Impl> impl):impl_(std::move(impl)){}
};

using LinearSolveAction = std::function<Array(const Array&)>;

struct IterativeSolveStats {
    std::size_t iterations=0, action_calls=0, preconditioner_calls=0;
    std::size_t restarts=0, workspace_bytes=0;
    double residual_norm=0., amplified_residual=0.;
};

// Restarted right-preconditioned FGMRES. The actual preconditioned vectors
// are retained, so the inverse action may change between iterations. Empty
// right_precondition means identity. The caller supplies a complete-domain
// inverse bound (and owns its mathematical/numerical provenance); convergence
// on one RHS is never an invertibility certificate. Both the ORIGINAL
// residual and its inverse-bound amplification are checked for every RHS.
// Tolerances are per RHS column; callers requiring a joint Frobenius budget
// must distribute atol across their columns or verify the joint residual.
// initial, when present, has rhs's shape. No implicit unit-scale error floor.
Array flexible_linear_solve(Runtime&,const LinearSolveAction& action,
    const LinearSolveAction& right_precondition,const Array& rhs,
    double inverse_norm_bound,double rtol,double atol,
    IterativeSolveStats* stats=nullptr,const Array* initial=nullptr);

// The caller has already proved A = I-R, ||R||_1 <= contraction < 1 on
// the complete matrix space. Krylov convergence does not establish that
// certificate. The supplied action remains matrix-free and device-resident.
Array certified_linear_solve(Runtime&,const std::function<Array(const Array&)>& action,
    const Array& rhs,std::size_t hilbert_dimension,double contraction,double rtol,double atol);

} // namespace hb
