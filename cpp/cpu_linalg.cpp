#include "cpu_linalg.hpp"

#include <Eigen/LU>

#include <cmath>
#include <limits>
#include <variant>

namespace hb::cpu_detail {
namespace {

template<class T> using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
template<class T> using FullLU = Eigen::FullPivLU<Matrix<T>>;
template<class T> using PartialLU = Eigen::PartialPivLU<Matrix<T>>;
template<class Real> using LU = std::variant<std::monostate, FullLU<Real>, FullLU<std::complex<Real>>,
                                            PartialLU<Real>, PartialLU<std::complex<Real>>>;

constexpr std::size_t partial_pivot_min_rows = 512;

template<class T> Eigen::Map<Matrix<T>> matrix(T* data, std::size_t rows, std::size_t cols) {
    return {data, static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols)};
}

template<class T> Eigen::Map<const Matrix<T>> matrix(const T* data, std::size_t rows, std::size_t cols) {
    return {data, static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols)};
}

template<class Real> const LU<Real>& get_lu(const Factorization& factorization) {
    if (!factorization.storage) throw std::invalid_argument("missing CPU factorization");
    return *static_cast<const LU<Real>*>(factorization.storage.get());
}

template<class T>
void check_partial_lu(const PartialLU<T>& lu, Eigen::Map<const Matrix<T>> original) {
    const auto singular = "matrix is numerically singular";
    // PartialPivLU assumes full rank. Reject zero pivots before estimating conditioning.
    if (!lu.matrixLU().allFinite() || (lu.matrixLU().diagonal().array().abs() == 0).any())
        throw std::runtime_error(singular);
    const auto tolerance = std::numeric_limits<double>::epsilon() * lu.rows();
    const auto rcond = lu.rcond();
    if (!std::isfinite(rcond) || rcond <= tolerance)
        throw std::runtime_error(singular);

    // Check normalized backward error on a deterministic RHS without forming an inverse.
    using Vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    Vector rhs(lu.rows());
    for (Eigen::Index i = 0; i < rhs.size(); ++i)
        rhs[i] = (i % 7 - 3) / 3.0;
    const Vector x = lu.solve(rhs);
    const Vector residual = original * x - rhs;
    const double scale = original.cwiseAbs().rowwise().sum().maxCoeff() * x.template lpNorm<Eigen::Infinity>() + 1;
    if (!x.allFinite() || !residual.allFinite() || !std::isfinite(scale) ||
        residual.template lpNorm<Eigen::Infinity>() > 8 * tolerance * scale)
        throw std::runtime_error(singular);
}

} // namespace

template<class Real>
Factorization factor_lu(Values<Real> input, std::size_t rows) {
    auto lu = std::make_shared<LU<Real>>();
    if (rows) {
        const auto compute = [&](const auto* data) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
            const auto source = matrix(data, rows, rows);
            if constexpr (std::is_same_v<Real, double>) {
                if (rows >= partial_pivot_min_rows) {
                    check_partial_lu(lu->template emplace<PartialLU<T>>(source), source);
                    return;
                }
            }
            const auto& factor = lu->template emplace<FullLU<T>>(source);
            if (!factor.matrixLU().allFinite() || !factor.isInvertible())
                throw std::runtime_error("matrix is numerically singular");
        };
        if (input.is_complex) compute(input.complex);
        else compute(input.real);
    }
    return {std::move(lu)};
}

template<class Real>
bool complex_lu(const Factorization& factorization) {
    using C = std::complex<Real>;
    const auto& factor = get_lu<Real>(factorization);
    return std::holds_alternative<FullLU<C>>(factor) || std::holds_alternative<PartialLU<C>>(factor);
}

template<class Real>
void solve_lu(const Factorization& factorization, Values<Real> rhs,
              std::size_t rows, std::size_t cols, Real* real, std::complex<Real>* complex) {
    using C = std::complex<Real>;
    const auto check_rows = [&](std::size_t expected) {
        if (rows != expected) throw std::invalid_argument("solve dimension mismatch");
    };
    const auto& factor = get_lu<Real>(factorization);
    const auto solve_real = [&](const auto& lu, bool checked) {
        check_rows(lu.rows());
        if (!cols) return;
        if (rhs.is_complex) {
            const auto src = matrix(rhs.complex, rows, cols);
            auto dest = matrix(complex, rows, cols);
            dest.real() = lu.solve(src.real());
            dest.imag() = lu.solve(src.imag());
            if (checked && !dest.allFinite()) throw std::runtime_error("nonfinite CPU LU solution");
        } else {
            auto dest = matrix(real, rows, cols);
            dest = lu.solve(matrix(rhs.real, rows, cols));
            if (checked && !dest.allFinite()) throw std::runtime_error("nonfinite CPU LU solution");
        }
    };
    const auto solve_complex = [&](const auto& lu, bool checked) {
        check_rows(lu.rows());
        if (!cols) return;
        auto dest = matrix(complex, rows, cols);
        if (rhs.is_complex) dest = lu.solve(matrix(rhs.complex, rows, cols));
        else {
            const Matrix<C> src = matrix(rhs.real, rows, cols).template cast<C>();
            dest = lu.solve(src);
        }
        if (checked && !dest.allFinite()) throw std::runtime_error("nonfinite CPU LU solution");
    };
    if (const auto* lu = std::get_if<FullLU<Real>>(&factor)) return solve_real(*lu, false);
    if (const auto* lu = std::get_if<FullLU<C>>(&factor)) return solve_complex(*lu, false);
    if constexpr (std::is_same_v<Real, double>) {
        if (const auto* lu = std::get_if<PartialLU<Real>>(&factor)) return solve_real(*lu, true);
        if (const auto* lu = std::get_if<PartialLU<C>>(&factor)) return solve_complex(*lu, true);
    }
    check_rows(0);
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
