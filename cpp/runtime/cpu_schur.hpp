#pragma once

#include "runtime/cpu_linalg.hpp"

namespace hb::cpu_detail {

// Numerical kernels use the existing CPU storage views; the Runtime retains
// ownership. Schur output and validation are shared by every consumer.
template<class Real>
std::pair<double, double> schur_decomposition(Values<Real> input, std::size_t n,
    std::complex<Real>* triangular, std::complex<Real>* vectors);

template<class Real>
int sylvester_scale(Values<Real> a, std::size_t a_size, Values<Real> b, std::size_t b_size);

template<class Real>
void scaled_copy(Values<Real> input, std::size_t size, int power, std::complex<Real>* out);

template<class Real>
SylvesterFactorization factor_sylvester(const Array& a, Values<Real> a_values,
    const Array& b, Values<Real> b_values, const SchurDecomposition& left,
    const SchurDecomposition& right, Values<Real> left_triangular, Values<Real> left_vectors,
    Values<Real> right_triangular, Values<Real> right_vectors, int matrix_power);

template<class Real>
void solve_sylvester(const SylvesterFactorization& factorization, Values<Real> rhs,
                     std::size_t rows, std::size_t columns, std::complex<Real>* out);

} // namespace hb::cpu_detail
