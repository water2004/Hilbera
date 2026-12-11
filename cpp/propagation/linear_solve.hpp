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

// The caller has already proved A = I-R, ||R||_1 <= contraction < 1 on
// the complete matrix space. Krylov convergence does not establish that
// certificate. The supplied action remains matrix-free and device-resident.
Array certified_linear_solve(Runtime&,const std::function<Array(const Array&)>& action,
    const Array& rhs,std::size_t hilbert_dimension,double contraction,double rtol,double atol);

} // namespace hb
