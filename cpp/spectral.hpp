#pragma once

#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace hb {

// An optional bounded acceleration for a constant CP, trace-nonincreasing
// density generator. The original sparse action remains the fallback.
class SpectralDensity {
public:
    SpectralDensity(std::shared_ptr<Runtime> engine, const SparseArray& generator)
        : runtime_(std::move(engine)) {
        auto& r = *runtime_;
        const auto n = generator.rows;
        if (!n || n != generator.cols || n > r.eigenbasis_limit())
            return;
        std::lock_guard lock(r.mutex);
        auto identity = r.zeros(n, n);
        auto diag = r.empty(n, 1);
        r.fill(diag, 1);
        std::vector<Index> indices(n);
        for (std::size_t i = 0; i < n; ++i)
            indices[i] = static_cast<Index>(i * (n + 1));
        r.scatter(identity, diag, r.indices(indices));
        auto dense = r.empty(n, n);
        r.spmm(dense, generator, identity, 1, 0);
        auto basis = r.eigenbasis(dense);
        if (!basis.values.storage || !basis.vectors.storage)
            return;
        auto& V = basis.vectors;
        Array inverse;
        try {
            inverse = r.solve(r.factor(V), identity);
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("singular") == std::string::npos)
                throw;
            return;
        }
        dense = {};

        inverse_norm_ = r.one_norm(inverse);
        basis_norm_ = r.one_norm(V);
        if (!std::isfinite(basis_norm_ * inverse_norm_))
            return;
        auto error = r.copy(identity);
        r.gemm(error, V, inverse, false, false, 1, -1);
        inverse_defect_ = r.one_norm(error);

        // Reuse the same source coordinates to compare every eigenvector
        // against the original CSR generator, not against its dense copy.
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
        values_ = std::move(basis.values);
        vectors_ = std::move(V);
        inverse_ = std::move(inverse);
    }

    std::optional<Array> apply(const Array& state, double duration, double rtol) {
        if (!values_.storage)
            return std::nullopt;
        auto& r = *runtime_;
        // The CP, trace-nonincreasing semigroup is contractive in trace
        // norm. Bound the residual of V exp(t D) V^-1 using entry 1-norms.
        const double eps = r.fp32 ? std::numeric_limits<float>::epsilon()
                                 : std::numeric_limits<double>::epsilon();
        const double growth = std::exp(growth_ * duration);
        const double rounding = basis_norm_ * growth * (8 * eps +
            4 * std::numeric_limits<double>::epsilon() * duration * fastest_);
        const double error_bound = rate_defect_ * duration * growth + rounding;
        if (!std::isfinite(error_bound))
            return std::nullopt;
        const bool whole_space = inverse_defect_ + inverse_norm_ * error_bound <= rtol;
        if (!whole_space && state.cols > 32)
            return std::nullopt;
        std::lock_guard lock(r.mutex);
        auto projected = r.empty(state.rows, state.cols);
        r.gemm(projected, inverse_, state, false, false, 1, 0);
        if (!whole_space) {
            // Take each populated mode's residual with its actual decay in
            // the variation-of-constants integral, not the worst-case mode.
            const double limit = rtol * r.one_norm(state);
            const double propagation_defect = rounding * r.one_norm(projected) +
                r.spectral_residual(residuals_, values_, projected, duration);
            if (!(propagation_defect <= limit))
                return std::nullopt;
            auto initial_residual = r.copy(state);
            r.gemm(initial_residual, vectors_, projected, false, false, 1, -1);
            if (!(propagation_defect + r.one_norm(initial_residual) <= limit))
                return std::nullopt;
        }
        auto phased = r.empty(state.rows, state.cols);
        auto result = r.empty(state.rows, state.cols);
        r.diagonal_exp(phased, values_, projected, duration);
        r.gemm(result, vectors_, phased, false, false, 1, 0);
        return result;
    }

private:
    std::shared_ptr<Runtime> runtime_;
    Array values_, vectors_, inverse_, residuals_;
    double basis_norm_ = 0, inverse_norm_ = 0;
    double inverse_defect_ = 0, rate_defect_ = 0, growth_ = 0, fastest_ = 0;
};

} // namespace hb
