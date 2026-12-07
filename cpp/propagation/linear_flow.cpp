#include "linear_flow.hpp"
#include "harmonic_flow.hpp"
#include "exponential.hpp"
#include "integration.hpp"
#include "periodic.hpp"

namespace hb {

using runtime_ops::check_finite;
using runtime_ops::identity;

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes, double period)
    : runtime_(std::move(runtime)) {
    if (!runtime_)
        throw std::invalid_argument("linear flow requires a runtime");
    std::lock_guard lock(runtime_->mutex);
    flow_ = std::make_unique<HarmonicFlow>(*runtime_, modes, period);
}

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, Array base,
                       std::vector<std::tuple<double, double, Array>> feed,
                       std::vector<Index> source, std::vector<Index> target)
    : runtime_(std::move(runtime)) {
    if (!runtime_)
        throw std::invalid_argument("feed-forward flow requires a runtime");
    std::lock_guard lock(runtime_->mutex);
    flow_ = std::make_unique<HarmonicFlow>(*runtime_, std::move(base), std::move(feed), source, target);
}

LinearFlow::~LinearFlow() = default;

std::optional<Array> LinearFlow::matrix(const Options& options) const {
    if (!flow_->has_feed())
        return std::nullopt;
    auto& rt = *runtime_;
    const Clock clock(options, rt);
    std::lock_guard lock(rt.mutex);
    auto basis = identity(rt, flow_->dimension());
    return clock.duration ? flow_->exact_matrix(basis, clock.start, clock.duration, true) : basis;
}

Array LinearFlow::apply(const Array& state, const Options& options) const {
    auto& rt = *runtime_;
    const Clock clock(options, rt);
    if (!state.rows || (flow_->dimension() && state.rows != flow_->dimension()))
        throw std::invalid_argument("linear flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || flow_->empty())
        return rt.copy(state);
    auto out = flow_->advance(state, clock);
    check_finite(rt, out);
    return out;
}

struct SparseFlow::Impl {
    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0;
    double fastest = 0, norm_bound, entries = 0;
    std::vector<std::pair<double, SparseArray>> modes;

    Impl(std::shared_ptr<Runtime> rt, std::vector<std::pair<double, SparseArray>> input, double bound)
        : runtime(std::move(rt)), norm_bound(bound) {
        if (!runtime)
            throw std::invalid_argument("sparse flow requires a runtime");
        if (!(bound >= 0))
            throw std::invalid_argument("a sparse exponential needs a nonnegative norm bound");
        modes.reserve(input.size());
        for (auto& [frequency, matrix] : input) {
            if (!std::isfinite(frequency) ||
                !(matrix.rows && matrix.rows == matrix.cols) || (dim && dim != matrix.rows) ||
                (matrix.entries && !matrix.storage))
                throw std::invalid_argument("sparse modes require finite frequencies and square CSR matrices");
            dim = matrix.rows;
            if (!matrix.entries)
                continue;
            entries += matrix.entries;
            modes.emplace_back(frequency, std::move(matrix));
            fastest = std::max(fastest, std::abs(frequency));
        }
    }

    void action(Array& out, const Array& in, double time, double scale) const {
        bool first = true;
        for (const auto& [frequency, matrix] : modes) {
            const Complex weight = frequency == 0 ? Complex(scale) : scale * phase(frequency, time);
            runtime->spmm(out, matrix, in, weight, first ? 0 : 1);
            first = false;
        }
    }
};

SparseFlow::SparseFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, SparseArray>> modes,
                       double one_norm_bound)
    : impl_(std::make_unique<Impl>(std::move(runtime), std::move(modes), one_norm_bound)) {}

SparseFlow::~SparseFlow() = default;

Array SparseFlow::apply(const Array& state, const Options& options) const {
    const auto& impl = *impl_;
    auto& rt = *impl.runtime;
    Clock clock(options, rt);
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("sparse flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || impl.modes.empty())
        return rt.copy(state);

    Array result;
    if (!impl.fastest) {
        const auto action = [&](Array& out, const Array& in, double scale) {
            impl.action(out, in, 0, scale);
        };
        result = exponential_action(rt, state, impl.norm_bound, clock.duration, action,
                                    clock.rtol, clock.atol, impl.entries / impl.dim);
    } else {
        clock.max_step = std::min(clock.max_step, harmonic_step_phase / impl.fastest);
        const auto action = [&](Array& out, const Array& in, double time) {
            impl.action(out, in, time, 1);
        };
        Integrator integrator(rt, state);
        result = integrator.run(state, 0, clock, action, [](const Array&) { return 0.0; }).state;
    }
    check_finite(rt, result);
    return result;
}

} // namespace hb
