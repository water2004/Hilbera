#include "generator.hpp"
#include "evolution.hpp"
#include "no_jump.hpp"
#include "propagation/periodic.hpp"
#include "propagation/exponential.hpp"
#include "operators/density_ops.hpp"

namespace hb {

using runtime_ops::check_finite;
using runtime_ops::storage_epsilon;

namespace {
constexpr std::size_t max_trajectory_jumps = 1000000;
} // namespace

Array Generator::once(const Array& state, const Options& options, bool mixed, UniformCallback uniform,
                      const NoJumpFlow* waiting_flow) const {
    auto& evolution = *evolution_;
    auto& kernel = evolution.kernel;
    auto& rt = kernel.rt();
    Clock clock(options, rt);
    const auto d = state.rows;
    if (!d || !state.cols || (kernel.dimension() && d != kernel.dimension()) || (mixed && state.cols != d))
        throw std::invalid_argument("trajectory propagation requires ket columns or a square density matrix");
    std::lock_guard lock(rt.mutex);
    kernel.begin_operation();
    check_finite(rt, state);
    if (clock.duration == 0)
        return rt.copy(state);

    const auto flat = mixed ? state.view(d * d, 1) : state;
    const SurvivalWeight weight = [&](const Array& x) {
        const Complex w = mixed ? rt.trace(x.view(d, d)) : rt.dot(x, x);
        if (!std::isfinite(w.real()) || !std::isfinite(w.imag()))
            throw std::runtime_error("nonfinite trajectory weight");
        return w.real();
    };
    const auto normalize = [&](Array& out, const Array& x, double w) {
        if (!(w > 0))
            throw std::runtime_error("nonpositive trajectory weight");
        rt.linear(out, {x}, {1 / (mixed ? w : std::sqrt(w))});
        check_finite(rt, out);
    };
    const auto draw = [&]() {
        const double u = uniform ? uniform() : rt.uniform();
        if (!std::isfinite(u) || !(u >= 0 && u < 1))
            throw std::invalid_argument("trajectory random values must be in [0, 1)");
        return u;
    };

    const auto* prepared = waiting_flow;
    if (prepared && !prepared->matches(rt, d))
        throw std::invalid_argument("no-jump flow must use the trajectory runtime and amplitude dimension");
    const bool structured = prepared && prepared->useful() && kernel.supports_prepared_wait();
    if (structured)
        kernel.check_waiting_hamiltonian(clock.left);
    if (!structured && prepared && prepared->fastest())
        clock.max_step = std::min(clock.max_step, harmonic_step_phase / prepared->fastest());

    const std::vector<bool> no_recycle;
    LindbladKernel::Action action(kernel, GeneratorMode::no_jump, mixed, no_recycle);
    const bool constant = kernel.dimension() && action.constant();
    const auto* rates = constant ? kernel.stationary_rates(true, clock.left) : nullptr;
    // A prepared drift can reuse its blocks even when a full exponential fits.
    const auto* sparse_drift = constant && !rates && !structured && !mixed ? action.proven_drift() : nullptr;
    if (sparse_drift && !std::isfinite(sparse_drift->norm_bound()))
        sparse_drift = nullptr;
    // Roundoff in a single-precision scaled-and-squared propagator can
    // overwhelm the survival variation between nearby root trials. A time
    // error then rotates all surviving amplitudes. Compare the usual
    // normwise roundoff scale to the requested tolerance before pricing
    // a dense endpoint for a sampled, constant drift.
    const bool sensitive_crossing = rt.fp32 && sparse_drift && kernel.channel_count() &&
        storage_epsilon(rt) * sparse_drift->norm_bound() * clock.duration > clock.rtol;
    const bool exact = rates || (!structured && constant && !sensitive_crossing &&
                                 evolution.wants_propagator(action, state.cols, clock));
    if (exact)
        sparse_drift = nullptr;
    if (sparse_drift)
        kernel.require_h(clock.left);
    auto coords = rt.empty(flat.rows, flat.cols);
    const auto shaped = [&](const Array& value) { return mixed ? value.view(d, d) : value; };
    if (!kernel.dimension()) {
        normalize(coords, flat, weight(flat));
        return shaped(coords);
    }

    auto waiting = exact ? rt.empty(flat.rows, flat.cols) : Array{};
    std::unique_ptr<Integrator> integrator;
    if (!constant && !structured)
        integrator = std::make_unique<Integrator>(rt, flat);
    Array candidate, diagonal_scratch;
    const auto channels = kernel.channel_count();
    std::vector<double> probabilities(channels);
    Array initial = flat;
    double elapsed = 0;
    for (std::size_t jump = 0; jump < max_trajectory_jumps; ++jump) {
        const double initial_weight = weight(initial);
        if (!(initial_weight > 0))
            throw std::runtime_error("nonpositive initial trajectory weight");
        const double threshold = channels
            ? std::min(std::max(draw(), std::numeric_limits<double>::min()) * initial_weight,
                       std::nextafter(initial_weight, 0.0))
            : -1;
        Integrator::Result end;
        if (sparse_drift) {
            end = propagate_sparse_drift(rt, *sparse_drift, initial, elapsed, clock, initial_weight, threshold, weight);
        } else if (structured && !exact) {
            end = prepared->wait(initial, mixed, elapsed, clock, initial_weight, threshold, weight);
        } else if (rates) {
            end = diagonal_wait(rt, waiting, diagonal_scratch, *rates, initial, mixed, elapsed,
                                clock, initial_weight, threshold);
        } else if (exact) {
            const auto apply = [&](Array& out, double duration, bool remember) {
                evolution.apply_exponential(out, initial, action, duration, remember);
            };
            end = wait_on_propagator(rt, waiting, elapsed, clock, initial_weight, threshold, apply, weight);
        } else if (constant) {
            // Constant mixed and matrix-free drifts retain an exponential
            // action even when a dense sandwich would exceed its workspace.
            const double rtol = std::max(8 * storage_epsilon(rt), clock.rtol / 16);
            const auto apply = [&](Array& target, const Array& in, double scale) {
                action(target, in, clock.left);
                if (scale != 1)
                    rt.linear(target, {target}, {scale});
            };
            const auto propagate = [&](Array& out, double delay, bool) {
                out = exponential_action(rt, initial, std::numeric_limits<double>::infinity(), delay,
                                         apply, rtol, clock.atol, -1, FieldExtents::contraction());
            };
            end = wait_on_propagator(rt, waiting, elapsed, clock, initial_weight, threshold, propagate, weight);
        } else {
            end = integrator->run(initial, elapsed, clock, std::ref(action), weight, threshold);
        }
        if (!end.event) {
            normalize(coords, end.state, weight(end.state));
            return shaped(coords);
        }
        if (!(end.time > elapsed))
            throw std::runtime_error("jump time could not be resolved at this precision");

        const double jump_time = clock.at(end.time);
        if (!candidate.storage)
            candidate = rt.empty(flat.rows, flat.cols);
        double total = 0;
        std::size_t chosen = 0;
        for (std::size_t i = 0; i < channels; ++i) {
            action.jump(candidate, end.state, i, jump_time);
            const double p = weight(candidate);
            if (p < -std::max(1e-12, 16 * storage_epsilon(rt)))
                throw std::runtime_error("negative collapse probability");
            probabilities[i] = std::max(0.0, p);
            if (p > 0)
                chosen = i;
            total += probabilities[i];
        }
        if (!(total > 0) || !std::isfinite(total))
            throw std::runtime_error("jump located at zero or invalid total rate");
        double target = draw() * total;
        for (std::size_t i = 0; i < probabilities.size(); ++i) {
            if (target < probabilities[i]) {
                chosen = i;
                break;
            }
            target -= probabilities[i];
        }
        if (chosen + 1 != channels)
            action.jump(candidate, end.state, chosen, jump_time);
        normalize(coords, candidate, probabilities[chosen]);
        if (end.time >= clock.duration)
            return shaped(coords);
        initial = coords;
        elapsed = end.time;
    }
    throw std::runtime_error("propagation exceeded the trajectory jump limit");
}

} // namespace hb
