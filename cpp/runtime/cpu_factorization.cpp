#include "runtime/cpu_factorization.hpp"
#include "runtime/host_blas.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace hb::cpu_detail {
namespace {
template<class T> using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

int lapack_size(std::size_t size) {
    // Complex GEQP3 and GESVD require respectively 2*n and 5*k real scratch
    // slots. Restrict before any LP64 integer product reaches those routines.
    if (!size || size > std::size_t((std::numeric_limits<int>::max)())/5)
        throw std::length_error("QR/SVD dimensions exceed nonempty LP64 workspace range");
    return static_cast<int>(size);
}
template<class T> double maximum_component(T value) {
    return std::max(std::abs(double(std::real(value))), std::abs(double(std::imag(value))));
}
template<class Real> Real binary_scale(Real value, int power) {
    const Real result = std::scalbn(value, power);
    if (!std::isfinite(result) || (value != 0 && result == 0))
        throw std::runtime_error("QR/SVD scale cannot be represented in selected precision");
    return result;
}
template<class Real> std::complex<Real> binary_scale(std::complex<Real> value, int power) {
    return {binary_scale(value.real(), power), binary_scale(value.imag(), power)};
}
template<class Derived> double stable_norm(const Eigen::MatrixBase<Derived>& matrix) {
    double scale = 0;
    for (Eigen::Index i = 0; i < matrix.size(); ++i) {
        if (!std::isfinite(std::real(matrix.derived().data()[i])) ||
            !std::isfinite(std::imag(matrix.derived().data()[i])))
            return std::numeric_limits<double>::infinity();
        scale = std::max(scale, maximum_component(matrix.derived().data()[i]));
    }
    if (scale == 0) return 0;
    long double sum = 0;
    for (Eigen::Index i = 0; i < matrix.size(); ++i) {
        const Complex value = static_cast<Complex>(matrix.derived().data()[i]) / scale;
        sum += std::norm(value);
    }
    return scale * std::sqrt(static_cast<double>(sum));
}
template<class Real, class Entry>
int scaled_input(Values<Real> input, Matrix<Entry>& matrix) {
    double maximum = 0;
    for (Eigen::Index i = 0; i < matrix.size(); ++i) {
        const auto value = input.template get<Entry>(i);
        if (!std::isfinite(std::real(value)) || !std::isfinite(std::imag(value)))
            throw std::runtime_error("QR/SVD input is nonfinite");
        maximum = std::max(maximum, maximum_component(value));
    }
    const int power = maximum > 0 ? -std::ilogb(maximum) : 0;
    for (Eigen::Index i = 0; i < matrix.size(); ++i)
        matrix.data()[i] = binary_scale(input.template get<Entry>(i), power);
    return power;
}
template<class Real, class Entry>
auto& lapack_workspace(FactorizationWorkspace<Real>& workspace) {
    if constexpr (std::is_same_v<Real, Entry>) return workspace.real;
    else return workspace.complex;
}
template<class Derived> double orthogonality(const Eigen::MatrixBase<Derived>& basis) {
    using Entry = typename Derived::Scalar;
    Matrix<Entry> defect = basis.adjoint() * basis;
    defect.diagonal().array() -= Entry(1);
    return stable_norm(defect);
}
template<class Real>
void accept(FactorizationDiagnostics& diagnostics, std::size_t rows, std::size_t cols) {
    const double eps = std::numeric_limits<Real>::epsilon();
    // This is a numerical reliability allowance for reconstruction and basis
    // products, not an interval enclosure or exact factorization certificate.
    diagnostics.rounding_allowance = 8 * eps * std::max(rows, cols);
    const double tolerance = 16 * diagnostics.rounding_allowance;
    if (!std::isfinite(diagnostics.relative_residual) ||
        !std::isfinite(diagnostics.orthogonality_error) ||
        diagnostics.relative_residual > tolerance || diagnostics.orthogonality_error > tolerance)
        throw std::runtime_error("QR/SVD factors failed reconstruction or orthogonality check");
}
template<class Real, class Entry>
double reconstruction_residual(Values<Real> input, Matrix<Entry>& reconstruction,
    int power, const std::vector<Index>& permutation = {}) {
    long double norm_squared = 0;
    const auto rows = reconstruction.rows(), cols = reconstruction.cols();
    for (Eigen::Index j = 0; j < cols; ++j) {
        const auto source = permutation.empty() ? j : permutation[j];
        for (Eigen::Index i = 0; i < rows; ++i) {
            const auto original = binary_scale(input.template get<Entry>(i + rows*source), power);
            norm_squared += std::norm(static_cast<Complex>(original));
            reconstruction(i, j) -= original;
        }
    }
    const double norm = std::sqrt(static_cast<double>(norm_squared));
    const double defect = stable_norm(reconstruction);
    return norm > 0 ? defect / norm : defect;
}
}

template<class Real, class Entry>
FactorizationDiagnostics qr_decomposition(Values<Real> input, std::size_t rows,
    std::size_t cols, Entry* orthogonal, Entry* triangular,
    std::vector<Index>& permutation, bool pivoted, FactorizationWorkspace<Real>& workspace) {
    const int m = lapack_size(rows), n = lapack_size(cols), k = std::min(m, n);
    permutation.clear();
    Matrix<Entry> factors(m, n);
    const int power = scaled_input(input, factors);
    std::vector<Entry> tau(k);
    std::vector<int> pivots(pivoted ? n : 0, 0);
    auto& work = lapack_workspace<Real, Entry>(workspace);
    const typename FactorizationWorkspace<Real>::RetentionScope scratch_scope{workspace};
    const std::shared_lock lock(host_blas::thread_limit);
    if (host_blas::qr_factor(m, n, factors.data(), tau.data(), pivoted ? pivots.data() : nullptr,
                             work, workspace.auxiliary))
        throw std::runtime_error("LAPACK QR factorization failed");
    if (pivoted) {
        permutation.resize(n);
        for (int j = 0; j < n; ++j) permutation[j] = pivots[j] - 1;
    }
    Eigen::Map<Matrix<Entry>> q(orthogonal, m, k), r(triangular, k, n);
    r.setZero();
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < std::min(k, j+1); ++i) r(i, j) = factors(i, j);
    if (host_blas::qr_vectors(m, k, k, factors.data(), tau.data(), work))
        throw std::runtime_error("LAPACK explicit QR basis generation failed");
    q = factors.leftCols(k);
    if (!q.allFinite() || !r.allFinite()) throw std::runtime_error("nonfinite QR factors");
    Matrix<Entry> residual = q * r;
    FactorizationDiagnostics diagnostics;
    diagnostics.relative_residual = reconstruction_residual(input, residual, power, permutation);
    diagnostics.orthogonality_error = orthogonality(q);
    accept<Real>(diagnostics, rows, cols);
    for (Eigen::Index i = 0; i < r.size(); ++i) r.data()[i] = binary_scale(r.data()[i], -power);
    return diagnostics;
}

template<class Real, class Entry>
FactorizationDiagnostics svd_decomposition(Values<Real> input, std::size_t rows,
    std::size_t cols, Entry* left, Real* values, Entry* right, bool full,
    FactorizationWorkspace<Real>& workspace) {
    const int m = lapack_size(rows), n = lapack_size(cols), k = std::min(m, n);
    const int left_columns = full ? m : k, right_columns = full ? n : k;
    Matrix<Entry> factors(m, n), right_adjoint(right_columns, n);
    const int power = scaled_input(input, factors);
    Eigen::Map<Matrix<Entry>> u(left, m, left_columns), v(right, n, right_columns);
    auto& work = lapack_workspace<Real, Entry>(workspace);
    const typename FactorizationWorkspace<Real>::RetentionScope scratch_scope{workspace};
    const std::shared_lock lock(host_blas::thread_limit);
    const int info = host_blas::singular_value_decomposition(m, n, factors.data(), values,
        left, right_adjoint.data(), full, work, workspace.auxiliary);
    if (info != 0) throw std::runtime_error(info < 0 ? "LAPACK SVD argument failure"
                                                   : "LAPACK SVD failed to converge");
    v = right_adjoint.adjoint();
    if (!u.allFinite() || !v.allFinite()) throw std::runtime_error("nonfinite SVD factors");
    Matrix<Entry> weighted = u.leftCols(k);
    for (int j = 0; j < k; ++j) {
        if (!(values[j] >= 0) || !std::isfinite(values[j]) || (j && values[j] > values[j-1]))
            throw std::runtime_error("LAPACK SVD returned invalid singular values");
        weighted.col(j) *= values[j];
    }
    Matrix<Entry> residual = weighted * v.leftCols(k).adjoint();
    FactorizationDiagnostics diagnostics;
    diagnostics.relative_residual = reconstruction_residual(input, residual, power);
    diagnostics.orthogonality_error = std::max(orthogonality(u), orthogonality(v));
    accept<Real>(diagnostics, rows, cols);
    const double threshold = std::numeric_limits<Real>::epsilon() * std::max(m, n) * double(values[0]);
    diagnostics.reciprocal_condition_estimate = values[0] > 0 ? double(values[k-1])/values[0] : 0;
    for (int i = 0; i < k; ++i) {
        if (values[i] > threshold) ++diagnostics.numerical_rank;
        values[i] = binary_scale(values[i], -power);
    }
    // Compute the diagnostic in double even for single-precision storage. It
    // does not determine how many singular components are retained.
    diagnostics.rank_threshold = std::scalbn(threshold, -power);
    return diagnostics;
}

#define HB_INSTANTIATE(Real, Entry) \
template FactorizationDiagnostics qr_decomposition(Values<Real>, std::size_t, std::size_t, Entry*, Entry*, \
    std::vector<Index>&, bool, FactorizationWorkspace<Real>&); \
template FactorizationDiagnostics svd_decomposition(Values<Real>, std::size_t, std::size_t, Entry*, Real*, Entry*, \
    bool, FactorizationWorkspace<Real>&);
HB_INSTANTIATE(float, float)
HB_INSTANTIATE(double, double)
HB_INSTANTIATE(float, std::complex<float>)
HB_INSTANTIATE(double, std::complex<double>)
#undef HB_INSTANTIATE

} // namespace hb::cpu_detail
