#include "cpu_linalg.hpp"
#include "host_blas.hpp"

#include <cmath>
#include <limits>
#include <variant>

namespace hb::cpu_detail {
namespace {

template<class T> using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
template<class T> using RealOf = typename Eigen::NumTraits<T>::Real;

template<class T> bool finite(T x) { return std::isfinite(x); }
template<class Real> bool finite(std::complex<Real> x) {
    return std::isfinite(x.real()) && std::isfinite(x.imag());
}
template<class T> double component_max(T x) { return std::abs(double(x)); }
template<class Real> double component_max(std::complex<Real> x) {
    return std::max(std::abs(double(x.real())), std::abs(double(x.imag())));
}
template<class T> T scale_binary(T value, int power) { return std::scalbn(value, power); }
template<class Real> std::complex<Real> scale_binary(std::complex<Real> value, int power) {
    return {std::scalbn(value.real(), power), std::scalbn(value.imag(), power)};
}

// A representable power of two multiplies exactly before the same final
// rounding as scalbn. Resolve it once per matrix/RHS, retaining scalbn for
// exponents whose multiplier itself is unrepresentable (e.g. subnormal input).
template<class T> struct BinaryScale {
    int power;
    RealOf<T> factor;
    explicit BinaryScale(int exponent) : power(exponent), factor(std::scalbn(RealOf<T>{1}, exponent)) {}
    T operator()(T value) const {
        return factor != 0 && std::isfinite(factor) ? value * factor : scale_binary(value, power);
    }
};

int lapack_size(std::size_t value) {
    if (value > std::size_t((std::numeric_limits<int>::max)()))
        throw std::length_error("LU dimensions exceed LP64 integer range");
    return static_cast<int>(value);
}

template<class T> struct LapackLU {
    std::size_t dimension = 0;
    int matrix_power = 0;
    double infinity_norm = 0, reciprocal_condition = 1;
    // Keep the original, uniformly scaled coefficients for actual residuals
    // and refinement. Neither the factor nor its condition estimate is an
    // exact mathematical inverse certificate.
    std::vector<T> original, factors;
    std::vector<int> pivots;

    std::size_t storage_bytes() const {
        return (original.capacity() + factors.capacity()) * sizeof(T)
             + pivots.capacity() * sizeof(int);
    }
    void compute(const T* input, std::size_t n) {
        dimension = n;
        if (!n) return;
        const int order = lapack_size(n);
        double maximum = 0;
        for (std::size_t i = 0; i < n*n; ++i) {
            if (!finite(input[i])) throw std::runtime_error("factor matrix is nonfinite");
            maximum = std::max(maximum, component_max(input[i]));
        }
        if (!(maximum > 0)) throw std::runtime_error("matrix is numerically singular");
        matrix_power = -std::ilogb(maximum);
        const BinaryScale<T> matrix_scale(matrix_power);
        original.resize(n*n);
        for (std::size_t i = 0; i < n*n; ++i) {
            original[i] = matrix_scale(input[i]);
            if (input[i] != T{} && original[i] == T{})
                throw std::runtime_error("dense coefficient scaling underflows selected precision");
        }
        factors = original;
        pivots.resize(n);
        double one_norm = 0;
        std::vector<double> row_norms(n, 0);
        for (std::size_t j = 0; j < n; ++j) {
            double column_norm = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto magnitude = std::abs(original[i+n*j]);
                column_norm += magnitude;
                row_norms[i] += magnitude;
            }
            one_norm = std::max(one_norm, column_norm);
        }
        infinity_norm = *std::max_element(row_norms.begin(), row_norms.end());
        const int info = host_blas::lu_factor(order, factors.data(), pivots.data());
        if (info < 0) throw std::runtime_error("LAPACK LU factorization argument failure");
        if (info > 0 || !std::all_of(factors.begin(), factors.end(), [](const T& x) { return finite(x); }))
            throw std::runtime_error("matrix is numerically singular (LU pivot failure)");
        reciprocal_condition = host_blas::lu_condition(order, factors.data(), one_norm);
        // Test the complete numerical factor, including when every RHS is
        // zero. GETRF pivot success alone does not resolve near singularity.
        const double tolerance = std::numeric_limits<RealOf<T>>::epsilon();
        if (!std::isfinite(reciprocal_condition) || reciprocal_condition <= tolerance)
            throw std::runtime_error("matrix is numerically singular at the selected precision (LU condition estimate)");
    }

    template<class Read, class Write>
    void solve(std::size_t columns, Read read, Write write) const {
        if (!dimension || !columns) return;
        const auto n = dimension;
        const int order = lapack_size(n);
        // Three RHS arrays share an 8 MiB scratch target. A single long RHS
        // remains valid; no n-by-n inverse is formed to estimate conditioning.
        const auto width = std::max(std::size_t{1}, std::min(columns, (8u << 20) / sizeof(T) / n / 3));
        const Eigen::Map<const Matrix<T>> coefficients(original.data(), order, order);
        const double eps = std::numeric_limits<RealOf<T>>::epsilon();
        for (std::size_t first = 0; first < columns; first += width) {
            const auto count = std::min(width, columns-first);
            const int nrhs = lapack_size(count);
            Matrix<T> b(order, nrhs), solution(order, nrhs), residual(order, nrhs);
            std::vector<int> rhs_power(count, 0);
            std::vector<double> rhs_norm(count, 0);
            for (std::size_t j = 0; j < count; ++j) {
                double maximum = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const T value = read(i, first+j);
                    if (!finite(value)) throw std::runtime_error("nonfinite CPU LU right-hand side");
                    b(i,j) = value;
                    maximum = std::max(maximum, component_max(value));
                }
                // Independent power-of-two scaling preserves tiny columns
                // beside large ones, and avoids overflowing a complex modulus
                // when both finite components are close to the type limit.
                rhs_power[j] = maximum > 0 ? -std::ilogb(maximum) : 0;
                const BinaryScale<T> rhs_scale(rhs_power[j]);
                for (std::size_t i = 0; i < n; ++i) {
                    const T previous = b(i,j);
                    b(i,j) = rhs_scale(b(i,j));
                    if (previous != T{} && b(i,j) == T{})
                        throw std::runtime_error("dense RHS scaling underflows selected precision");
                    rhs_norm[j] = std::max(rhs_norm[j], double(std::abs(b(i,j))));
                }
            }
            solution = b;
            if (host_blas::lu_solve(order, nrhs, factors.data(), pivots.data(), solution.data()))
                throw std::runtime_error("LAPACK LU solve failed");
            double worst = 0;
            for (int refinement = 0; ; ++refinement) {
                if (!solution.allFinite()) throw std::runtime_error("nonfinite CPU LU solution");
                residual.noalias() = -coefficients * solution;
                residual += b;
                if (!residual.allFinite()) throw std::runtime_error("CPU LU residual is nonfinite");
                worst = 0;
                for (std::size_t j = 0; j < count; ++j) {
                    const double xnorm = solution.col(j).cwiseAbs().maxCoeff();
                    const double defect = residual.col(j).cwiseAbs().maxCoeff();
                    const double denominator = infinity_norm*xnorm + rhs_norm[j];
                    if (!std::isfinite(denominator)) throw std::runtime_error("CPU LU backward-error scale is nonfinite");
                    const double error = denominator > 0 ? defect/denominator : defect;
                    if (!std::isfinite(error)) throw std::runtime_error("CPU LU backward error is nonfinite");
                    worst = std::max(worst, error);
                }
                if (worst <= 8*eps || refinement == 3) break;
                if (host_blas::lu_solve(order, nrhs, factors.data(), pivots.data(), residual.data()))
                    throw std::runtime_error("LAPACK LU refinement failed");
                solution += residual;
            }
            if (worst > 64*eps*std::max(std::size_t{1}, n))
                throw std::runtime_error("CPU LU solution failed its backward-error check");
            for (std::size_t j = 0; j < count; ++j) {
                const BinaryScale<T> output_scale(matrix_power-rhs_power[j]);
                for (std::size_t i = 0; i < n; ++i) {
                    const T value = output_scale(solution(i,j));
                    if (!finite(value)) throw std::runtime_error("nonfinite CPU LU solution");
                    if (solution(i,j) != T{} && value == T{})
                        throw std::runtime_error("dense LU solution underflows selected precision");
                    write(i, first+j, value);
                }
            }
        }
    }
};

template<class Real> using LU = std::variant<LapackLU<Real>, LapackLU<std::complex<Real>>>;
template<class Real> const LU<Real>& get_lu(const Factorization& factorization) {
    // CPU precision is part of a numerical factor's ownership. Never cast a
    // factor from another precision (or CUDA) into this representation.
    if (!factorization.storage ||
        !std::get_deleter<std::default_delete<LU<Real>>>(factorization.storage))
        throw std::invalid_argument("invalid CPU LU factorization or precision");
    return *static_cast<const LU<Real>*>(factorization.storage.get());
}
} // namespace

template<class Real>
Factorization factor_lu(Values<Real> input, std::size_t rows) {
    auto factor = std::shared_ptr<LU<Real>>(new LU<Real>, std::default_delete<LU<Real>>{});
    if (input.is_complex) factor->template emplace<LapackLU<std::complex<Real>>>().compute(input.complex, rows);
    else std::get<LapackLU<Real>>(*factor).compute(input.real, rows);
    std::size_t bytes = sizeof(LU<Real>);
    double rcond = 1;
    std::visit([&](const auto& value) { bytes += value.storage_bytes(); rcond = value.reciprocal_condition; }, *factor);
    return {std::move(factor), rows, bytes, rcond};
}

template<class Real>
bool complex_lu(const Factorization& factorization) {
    return std::holds_alternative<LapackLU<std::complex<Real>>>(get_lu<Real>(factorization));
}

template<class Real>
void solve_lu(const Factorization& factorization, Values<Real> rhs,
              std::size_t rows, std::size_t cols, Real* real, std::complex<Real>* complex) {
    using C = std::complex<Real>;
    const auto& factor = get_lu<Real>(factorization);
    if (rows != factorization.dimension) throw std::invalid_argument("solve dimension mismatch");
    if (const auto* lu = std::get_if<LapackLU<Real>>(&factor)) {
        if (rhs.is_complex) {
            if (cols > (std::numeric_limits<std::size_t>::max)()/2)
                throw std::length_error("complex RHS batch size overflow");
            // One real GETRS/GEMM batch consumes both parts. Each component
            // keeps its own scale, backward error and refinement check.
            lu->solve(2*cols, [&](auto i,auto j) {
                const auto value = rhs.complex[i+rows*(j/2)];
                return j%2 ? value.imag() : value.real();
            }, [&](auto i,auto j,Real value) {
                auto& entry = complex[i+rows*(j/2)];
                if (j%2) entry.imag(value); else entry.real(value);
            });
        } else lu->solve(cols, [&](auto i,auto j) { return rhs.real[i+rows*j]; },
                [&](auto i,auto j,Real x) { real[i+rows*j] = x; });
    } else std::get<LapackLU<C>>(factor).solve(cols,
        [&](auto i,auto j) { return rhs.template get<C>(i+rows*j); },
        [&](auto i,auto j,C x) { complex[i+rows*j] = x; });
}

template Factorization factor_lu<float>(Values<float>, std::size_t);
template Factorization factor_lu<double>(Values<double>, std::size_t);
template bool complex_lu<float>(const Factorization&);
template bool complex_lu<double>(const Factorization&);
template void solve_lu<float>(const Factorization&, Values<float>, std::size_t, std::size_t,
                              float*, std::complex<float>*);
template void solve_lu<double>(const Factorization&, Values<double>, std::size_t, std::size_t,
                               double*, Complex*);

} // namespace hb::cpu_detail
