#pragma once

#include "eigen_blas.hpp"
#include "runtime.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <array>
#include <type_traits>

namespace hb::cpu_detail {

template<class Real>
struct Values {
    using C = std::complex<Real>;
    const Real* real = nullptr;
    const C* complex = nullptr;
    bool is_complex = false;

    template<class T> T get(std::size_t index) const {
        if constexpr (std::is_same_v<T, Real>)
            return real[index];
        else
            return is_complex ? static_cast<T>(complex[index]) : T(real[index]);
    }

    double abs(std::size_t index) const {
        return is_complex ? std::abs(static_cast<Complex>(complex[index]))
                          : std::abs(static_cast<double>(real[index]));
    }
};

template<class Real>
struct Csr {
    using C = std::complex<Real>;
    std::size_t column_count = 0;
    bool contiguous_rows = false;
    std::vector<std::size_t> offsets, columns;
    std::vector<Real> real;
    std::vector<C> complex;
};

template<class Real, class T>
T scaled(std::complex<Real> weight, T value) {
    if constexpr (std::is_same_v<T, Real>) return weight.real() * value;
    else return weight.imag() == 0 ? weight.real() * value : weight * value;
}

template<class Real>
Csr<Real> make_csr(std::size_t rows, std::size_t cols, const std::vector<Index>& offsets,
                   const std::vector<Index>& columns, const std::vector<Complex>& values) {
    if (columns.size() != values.size())
        throw std::invalid_argument("CSR column and value counts must agree");
    if (offsets.size() != rows + 1 || offsets.front() != 0 ||
        offsets.back() != static_cast<Index>(values.size()) ||
        !std::is_sorted(offsets.begin(), offsets.end()))
        throw std::invalid_argument("invalid CSR row offsets");

    Csr<Real> csr;
    csr.column_count = cols;
    csr.offsets.assign(offsets.begin(), offsets.end());
    // A row whose columns are consecutive needs just its starting column.
    // Keep arbitrary, unsorted and duplicate indices in their original order.
    csr.contiguous_rows = rows < columns.size();
    for (std::size_t i = 0; i < rows; ++i) {
        for (auto p = csr.offsets[i]; p < csr.offsets[i + 1]; ++p) {
            if (columns[p] < 0 || static_cast<std::uint64_t>(columns[p]) >= cols)
                throw std::invalid_argument("CPU index out of bounds");
            if (p != csr.offsets[i] && columns[p] - columns[p - 1] != 1)
                csr.contiguous_rows = false;
        }
    }
    if (csr.contiguous_rows) {
        csr.columns.resize(rows);
        for (std::size_t i = 0; i < rows; ++i)
            if (csr.offsets[i] != csr.offsets[i + 1])
                csr.columns[i] = static_cast<std::size_t>(columns[csr.offsets[i]]);
    } else {
        csr.columns.assign(columns.begin(), columns.end());
    }
    if (std::any_of(values.begin(), values.end(), [](Complex value) { return value.imag() != 0; })) {
        csr.complex.assign(values.begin(), values.end());
    } else {
        csr.real.reserve(values.size());
        for (const auto value : values)
            csr.real.push_back(static_cast<Real>(value.real()));
    }
    return csr;
}

template<class Real, class Coeff, class Entry>
auto csr_product(Coeff coefficient, Entry x) {
    if constexpr (std::is_same_v<Coeff, std::complex<Real>> &&
                  std::is_same_v<Entry, std::complex<Real>>) {
        // Keep the real and imaginary components in adjacent SIMD lanes.
        return coefficient.real() * x + coefficient.imag() * std::complex<Real>(-x.imag(), x.real());
    } else {
        return coefficient * x;
    }
}

template<class Real, class T, class Coeff, class Entry>
void csr_multiply_values(const Csr<Real>& csr, const Coeff* values, const Entry* input,
                         std::size_t rhs_cols, T* dest, const T* previous,
                         std::complex<Real> product_scale, std::complex<Real> previous_scale) {
    const auto rows = csr.offsets.size() - 1;
    const bool accumulate = previous_scale != std::complex<Real>{};
    const auto store = [&](std::size_t index, T sum) {
        auto value = scaled(product_scale, sum);
        if (accumulate) value += scaled(previous_scale, previous[index]);
        dest[index] = value;
    };
    std::size_t j = 0;
    if (!csr.contiguous_rows) {
        // Amortize the indexed load across four RHS without repacking them.
        // Four independent accumulators fit in registers in the complex path.
        constexpr std::size_t width = 4;
        for (; rhs_cols - j >= width; j += width) {
            const auto* block = input + j * csr.column_count;
            for (std::size_t i = 0; i < rows; ++i) {
                std::array<T, width> sums{};
                for (auto p = csr.offsets[i]; p < csr.offsets[i + 1]; ++p) {
                    const auto* x = block + csr.columns[p];
                    for (std::size_t k = 0; k < width; ++k)
                        sums[k] += csr_product<Real>(values[p], x[k * csr.column_count]);
                }
                for (std::size_t k = 0; k < width; ++k)
                    store((j + k) * rows + i, sums[k]);
            }
        }
    }
    for (; j < rhs_cols; ++j) {
        const auto* column = input + j * csr.column_count;
        for (std::size_t i = 0; i < rows; ++i) {
            T sum{};
            const auto first = csr.offsets[i], end = csr.offsets[i + 1];
            if (csr.contiguous_rows && first != end) {
                const auto length = static_cast<Eigen::Index>(end - first);
                Eigen::Map<const Eigen::Array<Coeff, Eigen::Dynamic, 1>> a(values + first, length);
                Eigen::Map<const Eigen::Array<Entry, Eigen::Dynamic, 1>> b(column + csr.columns[i], length);
                sum = (a * b).sum();
            } else {
                for (auto p = first; p < end; ++p)
                    sum += csr_product<Real>(values[p], column[csr.columns[p]]);
            }
            store(j * rows + i, sum);
        }
    }
}

template<class Real, class T>
void csr_multiply(const Csr<Real>& csr, Values<Real> rhs, std::size_t rhs_cols,
                  T* dest, const T* previous, std::complex<Real> product_scale,
                  std::complex<Real> previous_scale) {
    // Resolve real/complex storage once, including real-by-complex loss terms.
    const auto multiply = [&](const auto* values, const auto* input) {
        csr_multiply_values(csr, values, input, rhs_cols, dest, previous, product_scale, previous_scale);
    };
    if constexpr (std::is_same_v<T, Real>) {
        multiply(csr.real.data(), rhs.real);
    } else if (csr.complex.empty()) {
        if (rhs.is_complex) multiply(csr.real.data(), rhs.complex);
        else multiply(csr.real.data(), rhs.real);
    } else {
        if (rhs.is_complex) multiply(csr.complex.data(), rhs.complex);
        else multiply(csr.complex.data(), rhs.real);
    }
}

template<class Real>
Factorization factor_lu(Values<Real> input, std::size_t rows);

template<class Real>
bool complex_lu(const Factorization& factorization);

template<class Real>
void solve_lu(const Factorization& factorization, Values<Real> rhs,
              std::size_t rows, std::size_t cols, Real* real, std::complex<Real>* complex);

bool general_eigenbasis(Values<double> input, std::size_t rows, Complex* values, Complex* vectors);
bool general_eigenbasis(Values<float> input, std::size_t rows,
                       std::complex<float>* values, std::complex<float>* vectors);
bool hermitian_eigenbasis(Values<double> input, std::size_t rows, Complex* values, Complex* vectors);
bool hermitian_eigenbasis(Values<float> input, std::size_t rows,
                         std::complex<float>* values, std::complex<float>* vectors);

} // namespace hb::cpu_detail
