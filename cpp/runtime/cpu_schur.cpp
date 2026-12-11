#include "runtime/cpu_schur.hpp"
#include "runtime/host_blas.hpp"

#include <cmath>
#include <limits>

namespace hb::cpu_detail {
namespace {

template<class Real> using C = std::complex<Real>;
template<class Real> using Matrix = Eigen::Matrix<C<Real>, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
template<class Real> using ConstMatrix = Eigen::Map<const Matrix<Real>>;

int lapack_size(std::size_t size) {
    if (!size || size > std::size_t((std::numeric_limits<int>::max)()))
        throw std::length_error("structured equation dimensions exceed nonempty LP64 range");
    return static_cast<int>(size);
}
template<class Real> bool finite(C<Real> value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}
template<class Real> double maximum_component(C<Real> value) {
    return std::max(std::abs(double(value.real())), std::abs(double(value.imag())));
}
template<class Real> C<Real> binary_scale(C<Real> value, int power) {
    const C<Real> result{std::scalbn(value.real(), power), std::scalbn(value.imag(), power)};
    if (!finite(result)) throw std::runtime_error("structured equation scale overflows selected precision");
    if ((value.real() != 0 && result.real() == 0) || (value.imag() != 0 && result.imag() == 0))
        throw std::runtime_error("structured equation scale underflows selected precision");
    return result;
}
template<class Real> double maximum(Values<Real> input, std::size_t size) {
    double result = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const auto value = input.template get<C<Real>>(i);
        if (!finite(value)) throw std::runtime_error("nonfinite structured equation input");
        result = std::max(result, maximum_component(value));
    }
    return result;
}
template<class Derived> double stable_norm(const Eigen::MatrixBase<Derived>& a) {
    double scale = 0;
    for (Eigen::Index i = 0; i < a.size(); ++i) scale = std::max(scale, maximum_component(a.derived().data()[i]));
    if (scale == 0) return 0;
    long double sum = 0;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        const auto value = static_cast<Complex>(a.derived().data()[i]) / scale;
        sum += std::norm(value);
    }
    return scale * std::sqrt(static_cast<double>(sum));
}

template<class Real> struct Sylvester {
    std::size_t rows = 0, cols = 0;
    int matrix_power = 0;
    Array original_a, original_b;
    SchurDecomposition left, right;
    const C<Real>* a = nullptr;
    const C<Real>* b = nullptr;
    const C<Real>* ta = nullptr;
    const C<Real>* qa = nullptr;
    const C<Real>* tb = nullptr;
    const C<Real>* qb = nullptr;
    double operator_norm = 0, backward_scale = 0, reciprocal_condition = 0;

    // Q_A^H C Q_B -> triangular solve -> Q_A Y Q_B^H. Keeping the same
    // Schur objects (rather than recomputing eigenvectors) also handles defects.
    Matrix<Real> inverse(const Matrix<Real>& rhs, bool adjoint = false) const {
        const int m = lapack_size(rows), n = lapack_size(cols);
        const ConstMatrix<Real> q_a(qa, m, m), q_b(qb, n, n);
        Matrix<Real> work(m, n), result(m, n);
        work.noalias() = q_a.adjoint() * rhs;
        result.noalias() = work * q_b;
        Real scale = 1;
        const int info = host_blas::triangular_sylvester(m, n, ta, tb, result.data(), adjoint, scale);
        if (info < 0) throw std::runtime_error("LAPACK TRSYL argument failure");
        if (info > 0) throw std::runtime_error("Sylvester equation is singular or numerically unresolved");
        if (!(scale > 0) || !std::isfinite(scale) || scale > 1)
            throw std::runtime_error("invalid LAPACK TRSYL scale");
        // TRSYL returns a solution of scale*C. Dividing is required, not
        // multiplying. Never silently accept its perturbed or scaled equation.
        if (scale != 1) for (Eigen::Index i = 0; i < result.size(); ++i) {
            const auto previous = result.data()[i];
            result.data()[i] /= scale;
            if (!finite(result.data()[i]) || (previous != C<Real>{} && result.data()[i] == C<Real>{}))
                throw std::runtime_error("Sylvester solution cannot undo LAPACK scaling");
        }
        if (!result.allFinite()) throw std::runtime_error("nonfinite triangular Sylvester solution");
        work.noalias() = q_a * result;
        result.noalias() = work * q_b.adjoint();
        if (!result.allFinite()) throw std::runtime_error("nonfinite Sylvester solution");
        return result;
    }

    void condition() {
        const auto m = rows, n = cols;
        const int size = lapack_size(m * n);
        // Exact induced one-norm of the stored Kronecker sum, without forming
        // it: its shared diagonal is A_ii+B_jj, not |A_ii|+|B_jj|.
        std::vector<double> a_columns(m, 0), b_rows(n, 0);
        double a_infinity = 0, b_one = 0;
        for (std::size_t j = 0; j < m; ++j) {
            double row_sum = 0;
            for (std::size_t i = 0; i < m; ++i) {
                if (i != j) a_columns[j] += std::abs(static_cast<Complex>(a[i+m*j]));
                row_sum += std::abs(static_cast<Complex>(a[j+m*i]));
            }
            a_infinity = std::max(a_infinity, row_sum);
        }
        for (std::size_t j = 0; j < n; ++j) {
            double column_sum = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (i != j) b_rows[j] += std::abs(static_cast<Complex>(b[j+n*i]));
                column_sum += std::abs(static_cast<Complex>(b[i+n*j]));
            }
            b_one = std::max(b_one, column_sum);
        }
        for (std::size_t j = 0; j < n; ++j) for (std::size_t i = 0; i < m; ++i)
            operator_norm = std::max(operator_norm, a_columns[i] + b_rows[j] +
                std::abs(static_cast<Complex>(a[i+m*i]) + static_cast<Complex>(b[j+n*j])));
        backward_scale = a_infinity + b_one;
        if (!(operator_norm > 0) || !std::isfinite(operator_norm))
            throw std::runtime_error("Sylvester equation is singular or nonfinite");

        // The full operator and its adjoint act in LACN2. Diagonal spectral
        // separation alone misses the sensitivity of nonnormal Sylvester maps.
        std::vector<C<Real>> v(m*n), x(m*n);
        int state[3]{}, kase = 0;
        Real estimate = 0;
        for (int iteration = 0; ; ++iteration) {
            if constexpr (std::is_same_v<Real, double>)
                host_blas::lacn2(&size, v.data(), x.data(), &estimate, &kase, state);
            else host_blas::lacn2_single(&size, v.data(), x.data(), &estimate, &kase, state);
            if (!kase) break;
            if (iteration > 32) throw std::runtime_error("Sylvester condition estimation did not terminate");
            const Matrix<Real> value = inverse(ConstMatrix<Real>(x.data(), m, n), kase == 2);
            std::copy_n(value.data(), m*n, x.data());
        }
        const double condition_product = operator_norm * static_cast<double>(estimate);
        reciprocal_condition = condition_product > 0 ? std::min(1., 1. / condition_product) : 0;
        if (!std::isfinite(condition_product) ||
            !(reciprocal_condition > std::numeric_limits<Real>::epsilon()))
            throw std::runtime_error("Sylvester equation is numerically singular or ill-conditioned");
    }

    void solve(Values<Real> rhs, std::size_t columns, C<Real>* out) const {
        const auto m = rows, n = cols, size = m*n;
        const ConstMatrix<Real> coefficient_a(a, m, m), coefficient_b(b, n, n);
        const double eps = std::numeric_limits<Real>::epsilon();
        for (std::size_t column = 0; column < columns; ++column) {
            Matrix<Real> source(m, n);
            double scale = 0;
            for (std::size_t i = 0; i < size; ++i) {
                const auto value = rhs.template get<C<Real>>(column*size+i);
                if (!finite(value)) throw std::runtime_error("nonfinite Sylvester right-hand side");
                source.data()[i] = value;
                scale = std::max(scale, maximum_component(value));
            }
            const int rhs_power = scale > 0 ? -std::ilogb(scale) : 0;
            for (std::size_t i = 0; i < size; ++i) source.data()[i] = binary_scale(source.data()[i], rhs_power);
            auto result = inverse(source);
            Matrix<Real> residual(m, n), work(m, n);
            double error = 0;
            const double rhs_norm = source.cwiseAbs().maxCoeff();
            for (int refinement = 0; ; ++refinement) {
                residual.noalias() = coefficient_a * result;
                work.noalias() = result * coefficient_b;
                residual += work;
                residual = source - residual;
                if (!residual.allFinite()) throw std::runtime_error("nonfinite Sylvester residual");
                const double denominator = backward_scale * double(result.cwiseAbs().maxCoeff()) + rhs_norm;
                const double defect = residual.cwiseAbs().maxCoeff();
                error = denominator > 0 ? defect / denominator : defect;
                if (!std::isfinite(error)) throw std::runtime_error("nonfinite Sylvester backward error");
                if (error <= 8*eps || refinement == 3) break;
                result += inverse(residual);
                if (!result.allFinite()) throw std::runtime_error("nonfinite refined Sylvester solution");
            }
            if (error > 64*eps*std::max(m, n))
                throw std::runtime_error("Sylvester solution failed original-equation residual check");
            for (std::size_t i = 0; i < size; ++i)
                out[column*size+i] = binary_scale(result.data()[i], matrix_power-rhs_power);
        }
    }
};

template<class Real> const Sylvester<Real>& get_sylvester(const SylvesterFactorization& factor) {
    if (!factor.storage || !std::get_deleter<std::default_delete<Sylvester<Real>>>(factor.storage))
        throw std::invalid_argument("invalid CPU Sylvester factorization or precision");
    return *static_cast<const Sylvester<Real>*>(factor.storage.get());
}
}

template<class Real>
std::pair<double, double> schur_decomposition(Values<Real> input, std::size_t size,
    C<Real>* triangular, C<Real>* vectors) {
    const int n = lapack_size(size);
    const double scale = maximum(input, size*size);
    const int power = scale > 0 ? -std::ilogb(scale) : 0;
    scaled_copy(input, size*size, power, triangular);
    const Matrix<Real> original = ConstMatrix<Real>(triangular, n, n);
    const std::shared_lock lock(host_blas::thread_limit);
    const int info = host_blas::schur(n, triangular, vectors);
    if (info < 0) throw std::runtime_error("LAPACK Schur argument failure");
    if (info > 0) throw std::runtime_error("LAPACK Schur decomposition did not converge");
    const ConstMatrix<Real> t(triangular, n, n), q(vectors, n, n);
    if (!t.allFinite() || !q.allFinite()) throw std::runtime_error("nonfinite Schur decomposition");
    Matrix<Real> residual(n, n), work(n, n);
    residual.noalias() = original * q;
    work.noalias() = q * t;
    residual -= work;
    const double original_norm = stable_norm(original);
    const double defect = stable_norm(residual);
    const double relative = original_norm > 0 ? defect/original_norm : defect;
    work.noalias() = q.adjoint() * q;
    for (int i = 0; i < n; ++i) work(i, i) -= C<Real>{1};
    const double orthogonal = stable_norm(work);
    const double tolerance = 128 * std::numeric_limits<Real>::epsilon() * size;
    if (!std::isfinite(relative) || relative > tolerance || !std::isfinite(orthogonal) || orthogonal > tolerance)
        throw std::runtime_error("Schur decomposition failed residual or unitarity validation");
    for (std::size_t i = 0; i < size*size; ++i) triangular[i] = binary_scale(triangular[i], -power);
    return {relative, orthogonal};
}

template<class Real>
int sylvester_scale(Values<Real> a, std::size_t a_size, Values<Real> b, std::size_t b_size) {
    const double scale = std::max(maximum(a, a_size), maximum(b, b_size));
    if (!(scale > 0)) throw std::runtime_error("Sylvester equation is singular");
    return -std::ilogb(scale);
}

template<class Real>
void scaled_copy(Values<Real> input, std::size_t size, int power, C<Real>* out) {
    for (std::size_t i = 0; i < size; ++i) out[i] = binary_scale(input.template get<C<Real>>(i), power);
}

template<class Real>
SylvesterFactorization factor_sylvester(const Array& a, Values<Real> a_values,
    const Array& b, Values<Real> b_values, const SchurDecomposition& left,
    const SchurDecomposition& right, Values<Real> left_triangular, Values<Real> left_vectors,
    Values<Real> right_triangular, Values<Real> right_vectors, int matrix_power) {
    const auto m = a.rows, n = b.rows;
    lapack_size(m); lapack_size(n);
    if (m > std::size_t((std::numeric_limits<int>::max)())/n)
        throw std::length_error("Sylvester condition-estimator dimension exceeds LP64 range");
    auto factor = std::shared_ptr<Sylvester<Real>>(new Sylvester<Real>, std::default_delete<Sylvester<Real>>{});
    factor->rows = m; factor->cols = n; factor->matrix_power = matrix_power;
    factor->original_a = a; factor->original_b = b; factor->left = left; factor->right = right;
    factor->a = a_values.complex; factor->b = b_values.complex;
    factor->ta = left_triangular.complex; factor->qa = left_vectors.complex;
    factor->tb = right_triangular.complex; factor->qb = right_vectors.complex;
    if (!factor->a || !factor->b || !factor->ta || !factor->qa || !factor->tb || !factor->qb)
        throw std::invalid_argument("Sylvester preparation requires complex Schur storage");
    const std::shared_lock lock(host_blas::thread_limit);
    factor->condition();
    const auto bytes = sizeof(Sylvester<Real>) + (a.size()+b.size())*sizeof(C<Real>) + left.bytes + right.bytes;
    return {factor, m, n, bytes, factor->reciprocal_condition};
}

template<class Real>
void solve_sylvester(const SylvesterFactorization& factorization, Values<Real> rhs,
                     std::size_t rows, std::size_t columns, C<Real>* out) {
    const auto& factor = get_sylvester<Real>(factorization);
    if (rows != factor.rows*factor.cols) throw std::invalid_argument("Sylvester RHS dimension mismatch");
    const std::shared_lock lock(host_blas::thread_limit);
    factor.solve(rhs, columns, out);
}

#define HB_INSTANTIATE(Real) \
template std::pair<double,double> schur_decomposition(Values<Real>,std::size_t,C<Real>*,C<Real>*); \
template int sylvester_scale(Values<Real>,std::size_t,Values<Real>,std::size_t); \
template void scaled_copy(Values<Real>,std::size_t,int,C<Real>*); \
template SylvesterFactorization factor_sylvester(const Array&,Values<Real>,const Array&,Values<Real>, \
    const SchurDecomposition&,const SchurDecomposition&,Values<Real>,Values<Real>,Values<Real>,Values<Real>,int); \
template void solve_sylvester(const SylvesterFactorization&,Values<Real>,std::size_t,std::size_t,C<Real>*);
HB_INSTANTIATE(float)
HB_INSTANTIATE(double)
#undef HB_INSTANTIATE

} // namespace hb::cpu_detail
