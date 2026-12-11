#pragma once

#include "runtime/runtime.hpp"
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
    Array solve(Runtime&, const Array&) const;
    std::size_t storage_bytes() const noexcept;
    std::size_t block_count() const noexcept;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    explicit SparseLinearSolve(std::shared_ptr<Impl> impl):impl_(std::move(impl)){}
};

} // namespace hb
