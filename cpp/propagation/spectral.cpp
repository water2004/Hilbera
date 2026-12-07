#include "spectral.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace hb {
namespace {

Array inverse_eigenbasis(Runtime& r, const Array& vectors, const Array& identity) {
    try {
        return r.solve(r.factor(vectors), identity);
    } catch (const std::runtime_error& error) {
        const std::string diagnostic(error.what());
        if (diagnostic.find("singular") == std::string::npos && diagnostic.find("nonfinite") == std::string::npos)
            throw;
        return {};
    }
}

double euclidean_norm_bound(Runtime& r, const Array& matrix) {
    return std::sqrt(r.one_norm(matrix)) * std::sqrt(r.one_norm(runtime_ops::transform(r, matrix, true, false)));
}

std::vector<Complex> column_norm_squares(Runtime& r, const Array& value) {
    auto result = r.empty(1, value.cols);
    auto entry = result.view(1, 1);
    auto column = value.view(value.rows, 1);
    r.gemm_batch(entry, column, column, true, false, 1, 0,
                 value.cols, 1, value.rows, value.rows);
    return r.download(result);
}

} // namespace

SpectralAmplitude::SpectralAmplitude(Runtime& r, const Array& generator) {
    const auto n = generator.rows;
    if (!n || n > r.eigenbasis_limit())
        return;
    auto basis = r.eigenbasis(generator);
    if (!basis.values.storage || !basis.vectors.storage)
        return;

    auto& V = basis.vectors;
    auto identity = runtime_ops::identity(r, n);
    auto inverse = inverse_eigenbasis(r, V, identity);
    if (!inverse.storage)
        return;
    inverse_norm_ = euclidean_norm_bound(r, inverse);
    condition_ = euclidean_norm_bound(r, V) * inverse_norm_;

    auto error = std::move(identity);
    r.gemm(error, V, inverse, false, false, 1, -1);
    inverse_defect_ = euclidean_norm_bound(r, error);
    r.gemm(error, generator, V, false, false, 1, 0);
    auto column = error.view(n, 1), eigenvector = V.view(n, 1), rate = basis.values.view(1, 1);
    r.gemm_batch(column, eigenvector, rate, false, false, -1, 1, n, n, n, 1);
    const auto residuals = r.download(r.absolute_column_sums(error));
    const auto values = r.download(basis.values);
    if (!std::isfinite(condition_) || !std::isfinite(inverse_defect_))
        return;
    modes_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double magnitude = std::abs(values[i]), residual = residuals[i].real();
        if (!std::isfinite(magnitude) || !std::isfinite(residual))
            return;
        growth_ = std::max(growth_, values[i].real());
        modes_.push_back({values[i].real(), magnitude, residual});
    }
    values_ = std::move(basis.values);
    vectors_ = std::move(V);
    inverse_ = std::move(inverse);
}

double SpectralAmplitude::error_bound(double duration) const {
    if (!values_.storage)
        return std::numeric_limits<double>::infinity();
    // Duhamel's formula with a contractive drift. A decaying mode bounds its
    // integrated residual by its own lifetime, even for a stiff long interval.
    double residual_square = 0, phase_scale = 0;
    for (const auto& mode : modes_) {
        const double span = mode.real < 0 ? std::min(duration, -1 / mode.real) : duration;
        const double defect = span * mode.residual;
        residual_square += defect * defect;
        phase_scale = std::max(phase_scale, mode.magnitude * std::exp(std::min(0.0, mode.real) * duration));
    }
    const double eps = std::numeric_limits<double>::epsilon();
    const double rounding = eps * condition_ * (8 * modes_.size() + 4 * duration * phase_scale);
    return std::exp(growth_ * duration) * (inverse_defect_ + inverse_norm_ * std::sqrt(residual_square) + rounding);
}

Array SpectralAmplitude::matrix(Runtime& r, double duration) const {
    const auto n = vectors_.rows;
    auto scaled = r.empty(n, n), result = r.empty(n, n);
    r.diagonal_exp(scaled, values_, inverse_, duration);
    r.gemm(result, vectors_, scaled, false, false, 1, 0);
    return result;
}

SpectralDensity::SpectralDensity(std::shared_ptr<Runtime> engine, const SparseArray& generator,
                                 std::size_t hilbert_dimension)
    : runtime_(std::move(engine)) {
    auto& r = *runtime_;
    const auto n = generator.rows;
    if (!n || n != generator.cols || n > r.eigenbasis_limit())
        return;
    std::lock_guard lock(r.mutex);
    auto identity = runtime_ops::identity(r, n);
    auto dense = r.empty(n, n);
    r.spmm(dense, generator, identity, 1, 0);
    auto basis = r.eigenbasis(dense);
    dense = {};
    if (!basis.values.storage || !basis.vectors.storage)
        return;
    auto& V = basis.vectors;
    auto inverse = inverse_eigenbasis(r, V, identity);
    if (!inverse.storage)
        return;

    inverse_norm_ = r.one_norm(inverse);
    basis_norm_ = r.one_norm(V);
    basis_trace_bound_ = basis_norm_;
    if (!std::isfinite(basis_norm_ * inverse_norm_))
        return;
    auto error = std::move(identity);
    r.gemm(error, V, inverse, false, false, 1, -1);
    inverse_defect_ = r.one_norm(error);

    // Compare against the actual CSR operator, including all weak couplings.
    r.spmm(error, generator, V, 1, 0);
    auto column = error.view(n, 1), eigenvector = V.view(n, 1);
    auto rate = basis.values.view(1, 1);
    r.gemm_batch(column, eigenvector, rate, false, false, -1, 1, n, n, n, 1);
    rate_defect_ = r.one_norm(error);
    fastest_ = r.max_abs(basis.values);
    for (auto value : r.download(basis.values))
        growth_ = std::max(growth_, value.real());
    if (!std::isfinite(inverse_defect_) || !std::isfinite(rate_defect_) || !std::isfinite(fastest_))
        return;
    residuals_ = r.absolute_column_sums(error);
    if (hilbert_dimension) {
        // The packed coordinates preserve the Frobenius norm. For a d-by-d
        // operator, min(entrywise 1-norm, sqrt(d) Frobenius) bounds trace norm.
        // Only 1-D metadata of the fixed eigenbasis leaves the device here.
        const double rank_bound = double(hilbert_dimension);
        auto bounds = r.download(residuals_);
        const auto squares = column_norm_squares(r, error);
        for (std::size_t i = 0; i < n; ++i) {
            const double norm_square = squares[i].real();
            if (norm_square > 0 && std::isfinite(norm_square))
                bounds[i] = std::min(bounds[i].real(), std::sqrt(rank_bound * norm_square));
        }
        residuals_ = r.upload(1, n, bounds.data());
        const auto basis_squares = column_norm_squares(r, V);
        double maximum = 0;
        for (auto z : basis_squares)
            maximum = std::max(maximum, z.real());
        if (maximum > 0 && std::isfinite(maximum))
            basis_trace_bound_ = std::min(basis_norm_, std::sqrt(rank_bound * maximum));
    }
    values_ = std::move(basis.values);
    vectors_ = std::move(V);
    inverse_ = std::move(inverse);
}

double SpectralDensity::operator_error(double duration) const {
    const double eps = runtime_ops::storage_epsilon(*runtime_);
    const double phase_eps = 4 * std::numeric_limits<double>::epsilon() * duration;
    const double growth = std::exp(growth_ * duration);
    const double defect = growth * (rate_defect_ * duration + basis_norm_ * (8 * eps + phase_eps * fastest_));
    return inverse_defect_ + inverse_norm_ * defect;
}

std::optional<Array> SpectralDensity::matrix(double duration, double rtol) {
    if (!values_.storage || !(operator_error(duration) <= rtol))
        return std::nullopt;
    auto& r = *runtime_;
    std::lock_guard lock(r.mutex);
    const auto n = vectors_.rows;
    auto scaled = r.empty(n, n), result = r.empty(n, n);
    r.diagonal_exp(scaled, values_, inverse_, duration);
    r.gemm(result, vectors_, scaled, false, false, 1, 0);
    return result;
}

std::optional<Array> SpectralDensity::apply(const Array& state, double duration, double rtol) {
    if (!values_.storage)
        return std::nullopt;
    auto& r = *runtime_;
    // Variation of constants with a trace-norm contractive generator.
    const double eps = runtime_ops::storage_epsilon(r);
    const double phase_eps = 4 * std::numeric_limits<double>::epsilon() * duration;
    const double error_bound = operator_error(duration);
    if (!std::isfinite(error_bound))
        return std::nullopt;
    const bool whole_space = error_bound <= rtol;
    std::lock_guard lock(r.mutex);
    if (!whole_space && state.cols > 1) {
        // The projected amplitudes, phases and reconstruction error each need
        // one temporary per RHS. Bound these just as for other batched actions.
        const auto width = runtime_ops::batch_width(r, 3 * vectors_.rows, state.cols);
        if (width < state.cols) {
            auto result = r.empty(state.rows, state.cols);
            for (std::size_t j = 0; j < state.cols; j += width) {
                const auto count = std::min(width, state.cols - j);
                auto chunk = apply(state.view(state.rows, count, j * state.rows), duration, rtol);
                if (!chunk)
                    return std::nullopt;
                auto destination = result.view(state.rows, count, j * state.rows);
                runtime_ops::copy_to(r, destination, *chunk);
            }
            return result;
        }
    }
    auto projected = r.empty(state.rows, state.cols);
    r.gemm(projected, inverse_, state, false, false, 1, 0);
    auto phased = r.empty(state.rows, state.cols);
    r.diagonal_exp(phased, values_, projected, duration);
    if (!whole_space) {
        // V and its inverse act on the entire batch. Only the certificate is
        // per column: a large RHS must not hide an error in a smaller one.
        struct Certificate { double defect, limit; };
        std::vector<Certificate> certificates;
        certificates.reserve(state.cols);
        for (std::size_t j = 0; j < state.cols; ++j) {
            const auto offset = j * state.rows;
            const auto input = state.view(state.rows, 1, offset);
            const auto modes = projected.view(state.rows, 1, offset);
            const double defect = r.spectral_residual(residuals_, values_, modes, duration);
            const double limit = rtol * r.one_norm(input);
            if (!(defect <= limit))
                return std::nullopt;
            certificates.push_back({defect, limit});
        }
        auto initial_residual = r.copy(state);
        r.gemm(initial_residual, vectors_, projected, false, false, 1, -1);
        auto derivative = r.empty(state.rows, 1);
        const auto rate = values_.view(1, 1);
        for (std::size_t j = 0; j < state.cols; ++j) {
            const auto offset = j * state.rows;
            const auto endpoint = phased.view(state.rows, 1, offset);
            auto out = derivative.view(1, 1);
            r.gemm_batch(out, rate, endpoint.view(1, 1), false, false, 1, 0,
                         state.rows, 1, 1, 1);
            const double rounding = basis_trace_bound_ * (8 * eps * r.one_norm(endpoint) +
                                                          phase_eps * r.one_norm(derivative));
            const auto residual = initial_residual.view(state.rows, 1, offset);
            if (!(certificates[j].defect + rounding + r.one_norm(residual) <= certificates[j].limit))
                return std::nullopt;
        }
    }
    auto result = r.empty(state.rows, state.cols);
    r.gemm(result, vectors_, phased, false, false, 1, 0);
    return result;
}

} // namespace hb
