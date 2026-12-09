#include "sparse_exponential.hpp"
#include "runtime/eigen_blas.hpp"

#include <unsupported/Eigen/MatrixFunctions>

#include <algorithm>
#include <cmath>
#include <limits>

namespace hb::detail {

// Restarted Arnoldi with the two-term local error estimate of EXPOKIT
// (Sidje, ACM TOMS 24(1), 1998). A rejected step reuses its Krylov basis.
std::pair<Array, std::size_t> sparse_exponential_action(
    Runtime& rt, const Array& state, double duration, double rtol, double atol,
    const SparseExponentialAction& apply, std::size_t basis_size, double cycle_budget,
    double log_norm, double semigroup_cap) {
    constexpr std::size_t max_trials = 1000000;
    const auto m = std::min(state.rows, basis_size);
    const auto pitch = m + 2;
    auto output = rt.empty(state.rows, state.cols);
    auto basis = rt.empty(state.rows, m + 1);
    auto hessenberg = rt.zeros(pitch, m);
    auto products = rt.empty(m, 1);
    auto work = rt.empty(state.rows, 1);
    const double min_normal = rt.fp32 ? double(std::numeric_limits<float>::min())
                                      : std::numeric_limits<double>::min();
    Array scaled_norm;
    const auto norm = [&](const Array& x) {
        const double square = rt.dot(x, x).real();
        if (std::isfinite(square) && square >= min_normal)
            return std::sqrt(square);
        // A squared norm can underflow or overflow on a finite vector.
        // Only an actual zero residual proves an invariant Krylov subspace.
        const double magnitude = rt.max_abs(x);
        if (!std::isfinite(magnitude))
            throw std::runtime_error("nonfinite sparse Arnoldi norm");
        if (!magnitude)
            return 0.;
        if (!scaled_norm.storage)
            scaled_norm = rt.empty(x.rows, x.cols);
        const double scale = std::max(magnitude, min_normal);
        rt.linear(scaled_norm, {x}, {1. / scale});
        const double value = scale * std::sqrt(rt.dot(scaled_norm, scaled_norm).real());
        if (!std::isfinite(value))
            throw std::runtime_error("unrepresentable sparse Arnoldi norm");
        return value;
    };

    for (std::size_t col = 0; col < state.cols; ++col) {
        auto current = output.view(state.rows, 1, col * state.rows);
        rt.linear(current, {state.view(state.rows, 1, col * state.rows)}, {1});
        double remaining = duration, step = duration;
        std::size_t trials = 0;
        const double input_magnitude = rt.max_abs(current);
        while (remaining > 0) {
            const double magnitude = remaining == duration ? input_magnitude : rt.max_abs(current);
            if (!std::isfinite(magnitude))
                throw std::runtime_error("nonfinite sparse exponential state");
            if (magnitude == 0)
                break;
            const double scale = std::max(magnitude, min_normal);
            auto first = basis.view(state.rows, 1);
            rt.linear(first, {current}, {1.0 / scale});
            const double beta = norm(first);
            rt.linear(first, {first}, {1.0 / beta});

            std::size_t k = 0;
            bool invariant = false;
            double residual = 0;
            for (; k < m;) {
                const auto v = basis.view(state.rows, 1, k * state.rows);
                const auto q = basis.view(state.rows, k + 1);
                auto h = hessenberg.view(k + 1, 1, k * pitch);
                auto correction = products.view(k + 1, 1);
                apply(work, v);
                // Two classical Gram-Schmidt passes use contiguous GEMVs,
                // with no scalar host transfers for the projection coefficients.
                rt.gemm(h, q, work, true, false, 1, 0);
                rt.gemm(work, q, h, false, false, -1, 1);
                rt.gemm(correction, q, work, true, false, 1, 0);
                rt.gemm(work, q, correction, false, false, -1, 1);
                rt.linear(h, {h, correction}, {1, 1});
                residual = norm(work);
                ++k;
                invariant = residual == 0 || k == state.rows;
                if (invariant)
                    break;
                auto subdiagonal = hessenberg.view(1, 1, (k - 1) * pitch + k);
                rt.fill(subdiagonal, residual);
                auto next = basis.view(state.rows, 1, k * state.rows);
                const double normalizer = std::max(residual, min_normal);
                rt.linear(next, {work}, {1.0 / normalizer});
                if (residual < min_normal)
                    rt.linear(next, {next}, {min_normal / residual});
            }
            double avnorm = 0;
            if (!invariant) {
                apply(work, basis.view(state.rows, 1, k * state.rows));
                avnorm = norm(work);
            }
            const auto raw = rt.download(hessenberg);
            const auto n = k + (invariant ? 0 : 2);
            std::vector<Complex> projected(n * n);
            for (std::size_t j = 0; j < k; ++j) {
                std::copy_n(raw.data() + j * pitch, j + 1, projected.data() + j * n);
                if (j + 1 < k)
                    projected[j + 1 + j * n] = raw[j + 1 + j * pitch];
            }
            if (!invariant) {
                // The two extra rows integrate the last Arnoldi residual and
                // estimate the first term omitted by the corrected action.
                projected[k + (k - 1) * n] = residual;
                projected[k + 1 + k * n] = 1;
            }
            // Only the small projected matrix crosses the host boundary.
            Eigen::Map<Eigen::MatrixXcd> matrix(projected.data(), n, n);
            // A full basis spans the state only if it retained numerical rank.
            // A near breakdown can generate repeated directions: in that case
            // the final orthogonalization still leaves a large residual even
            // though the number of vectors equals the ambient dimension.
            if (invariant && residual > 0 && std::isfinite(cycle_budget)) {
                const double epsilon = rt.fp32 ? std::numeric_limits<float>::epsilon()
                                               : std::numeric_limits<double>::epsilon();
                if (residual > 8 * k * epsilon * matrix.col(k - 1).stableNorm())
                    return {col ? output : Array{}, col};
            }
            // For the corrected Arnoldi action, the remaining forcing is
            // A v_{k+1} times the integral of the last Hessenberg component.
            // Restrict its ODE to successive trailing principal blocks:
            // each new component is forced through one subdiagonal. Their
            // product gives h^(k+1)/(k+1)! after the final two integrals
            // (Jawecki, Auzinger & Koch, BIT 2020, sec. 5).
            const bool certified = !invariant && (std::isfinite(log_norm) || std::isfinite(semigroup_cap));
            if (!invariant && !certified) {
                if (std::isfinite(cycle_budget))
                    return {col ? output : Array{}, col};
                throw std::runtime_error("cannot bound non-invariant Krylov amplification");
            }
            double log_defect = 0, projected_growth = 0;
            if (certified) {
                log_defect = std::log(avnorm) - std::lgamma(k + 2.);
                for (std::size_t j = 0; j < k; ++j)
                    log_defect += std::log(std::abs(matrix(j + 1, j)));
                if (std::isfinite(semigroup_cap) && log_norm > 0) {
                    // A trace-norm contraction has a dimension-dependent
                    // 2-norm cap. Bound its small *projected* subproblems
                    // separately via the Hermitian part, retaining cancellation.
                    for (std::size_t i = 0; i < k; ++i) {
                        double radius = 0;
                        for (std::size_t j = 0; j < k; ++j)
                            if (i != j)
                                radius += std::abs(0.5 * matrix(i, j) + 0.5 * std::conj(matrix(j, i)));
                        projected_growth = std::max(projected_growth, matrix(i, i).real() + radius);
                    }
                    projected_growth = std::min(projected_growth, log_norm);
                }
            }
            double carrier = 0;
            if (invariant && n > 1) {
                const double center = matrix.diagonal().imag().mean();
                const double bound = matrix.cwiseAbs().colwise().sum().maxCoeff();
                if (std::abs(center) > bound * 0.5) {
                    Eigen::MatrixXcd centered = matrix;
                    centered.diagonal().array() -= Complex(0, center);
                    if (centered.cwiseAbs().colwise().sum().maxCoeff() <= bound * 0.5) {
                        matrix = centered;
                        carrier = center;
                    }
                }
            }
            Eigen::MatrixXcd exp(n, n);
            for (;;) {
                if (++trials > max_trials)
                    throw std::runtime_error("sparse exponential trial limit exceeded");
                step = std::min(step, remaining);
                if (!(step > 0) || (step < remaining && remaining - step == remaining))
                    throw std::runtime_error("sparse exponential step underflow");
                if (n == 1) {
                    exp(0, 0) = std::exp(step * projected.front());
                } else {
                    const std::shared_lock lock(host_blas::thread_limit);
                    exp = (step * matrix).exp();
                }
                if (carrier)
                    exp.col(0) *= std::exp(Complex(0, carrier * step));
                // An invariant orthonormal basis preserves the norm of its
                // projected coefficients. Reject impossible growth before
                // casting them to state precision, including an overflow.
                const double log_growth = std::min(step * log_norm, std::log(semigroup_cap));
                if (invariant && std::isfinite(cycle_budget) && std::isfinite(log_growth) &&
                    (!exp.col(0).allFinite() || std::log(exp.col(0).stableNorm()) > log_growth + std::log1p(rtol)))
                    return {col ? output : Array{}, col};
                if (!exp.col(0).allFinite()) {
                    step *= 0.25;
                    continue;
                }
                const auto weights = exp.col(0);
                double error = 0;
                if (!invariant) {
                    const double first_error = std::abs(weights[k]);
                    const double second_error = std::abs(weights[k + 1]) * avnorm;
                    error = first_error > 10 * second_error ? second_error
                        : first_error > second_error ? second_error * (first_error / (first_error - second_error))
                        : second_error;
                }
                const auto columns = k + (invariant ? 0 : 1);
                auto coefficients = rt.upload(columns, 1, weights.data());
                rt.gemm(work, basis.view(state.rows, columns), coefficients, false, false, beta, 0);
                const double candidate = rt.max_abs(work);
                // Allocate the requested tolerance in proportion to elapsed time.
                // A tiny input column can represent a rare branch. Price its
                // absolute error relative to its initial coordinate scale, not to a unit
                // input; retain that reference through every restart.
                const double absolute = atol * (std::min(1., input_magnitude) / scale);
                const double budget = 0.5 * (absolute + rtol * candidate)
                    * (step / duration) / beta;
                double log_ratio = error == 0 ? -std::numeric_limits<double>::infinity() :
                    std::log(error) - std::log(budget);
                if (certified && avnorm > 0) {
                    // Transport each local defect to the *final* time. The
                    // projected and trailing blocks have log norm <= mu_2(A).
                    // Alternatively use a known full semigroup norm cap and
                    // the projected log norm for this step alone.
                    const double transport = std::min(std::max(0., log_norm) * remaining,
                        std::log(semigroup_cap) + projected_growth * step);
                    const double log_bound = log_defect + (k + 1) * std::log(step) + transport;
                    log_ratio = std::max(log_ratio, log_bound - std::log(budget));
                }
                const double growth = std::clamp(0.8 * std::exp(-log_ratio / k), 0.1, 4.0);
                if (std::isfinite(candidate) && log_ratio <= 0) {
                    // The accepted projected step measures the bandwidth seen by
                    // this input. If repeated orthogonalization would cost more
                    // than the independently bounded block polynomial, switch
                    // before advancing this column. Earlier columns may have
                    // had an invariant subspace and are already complete.
                    if (!invariant && remaining == duration && step < remaining &&
                        remaining / (step * growth) > cycle_budget)
                        return {col ? output : Array{}, col};
                    rt.linear(current, {work}, {scale});
                    remaining -= step;
                    step *= growth;
                    break;
                }
                // A rejected step this short has already lost the work
                // comparison. Do not shrink it to unrepresentable times
                // just to establish a first *accepted* cost observation.
                if (!invariant && remaining == duration && remaining / step > cycle_budget)
                    return {col ? output : Array{}, col};
                step *= std::isfinite(growth) ? std::min(growth, 0.8) : 0.25;
            }
        }
    }
    return {output, state.cols};
}

} // namespace hb::detail
