#pragma once

#include "cpu_linalg.hpp"

namespace hb::cpu_detail {

template<class Real>
SparseFactorization factor_sparse_lu(std::size_t rows,
    const std::vector<Index>& offsets, const std::vector<Index>& columns,
    const std::vector<Complex>& values, std::size_t byte_budget);

template<class Real>
void solve_sparse_lu(const SparseFactorization&, Values<Real> rhs,
                     std::size_t rows, std::size_t columns, std::complex<Real>* output);

} // namespace hb::cpu_detail
