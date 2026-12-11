#include "generator.hpp"
#include "evolution.hpp"
#include "no_jump.hpp"
#include "trajectory_loop.hpp"
#include "propagation/periodic.hpp"
#include "propagation/exponential.hpp"
#include "operators/density_ops.hpp"

#include <map>

namespace hb {

using runtime_ops::check_finite;
using runtime_ops::storage_epsilon;

Array Generator::once(const Array& state, const Options& options, bool mixed, UniformCallback uniform,
                      const NoJumpFlow* waiting_flow, JumpObserver observe) const {
    auto& evolution = *evolution_;
    auto& kernel = evolution.kernel;
    auto& rt = kernel.rt();
    Clock clock(options, rt);
    const auto d = state.rows;
    if (!d || !state.cols || (kernel.dimension() && d != kernel.dimension()) || (mixed && state.cols != d))
        throw std::invalid_argument("trajectory propagation requires ket columns or a square density matrix");
    std::lock_guard lock(rt.mutex);
    StorageUpdate storage{*this};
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
    const bool structured = prepared && prepared->useful() &&
        (kernel.supports_prepared_wait() || prepared->checks_hamiltonian());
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
    const auto wait = [&](const Array& initial, double elapsed, double initial_weight, double threshold) {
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
        return end;
    };
    const auto apply_jump = [&](const Array& initial, std::size_t channel, double time) {
        if (!candidate.storage)
            candidate = rt.empty(flat.rows, flat.cols);
        action.jump(candidate, initial, channel, time);
        return candidate;
    };
    const auto normalized = [&](const Array& initial, double probability) {
        normalize(coords, initial, probability);
        return coords;
    };
    return shaped(sample_trajectory(flat, clock, kernel.channel_count(),
        std::max(1e-12, 16 * storage_epsilon(rt)), wait, weight, normalized, apply_jump, draw, observe,options.trajectory));

}

namespace {

struct ProductState {
    std::vector<Complex> coefficients;
    std::vector<std::vector<Array>> terms;
    // A dense fallback is the exact same state. It is retained once created,
    // including when destructive interference makes a Gram reduction ill-conditioned.
    mutable Array dense;
};

using ArrayKey = std::tuple<const void*, std::size_t, std::size_t, std::size_t>;
ArrayKey array_key(const Array& value) {
    return {value.storage.get(), value.offset, value.rows, value.cols};
}

struct ProductExecution {
    Runtime& rt;
    const std::vector<std::shared_ptr<NoJumpFlow>>& flows;
    const Indices& restore;
    std::size_t dimension, factor_elements;

    const Array& materialize(const ProductState& state) const {
        if (state.dense.storage)
            return state.dense;
        auto out = rt.zeros(dimension, 1);
        for (std::size_t k = 0; k < state.terms.size(); ++k) {
            auto term = state.terms[k].front();
            for (std::size_t i = 1; i < state.terms[k].size(); ++i) {
                const auto& factor = state.terms[k][i];
                auto next = rt.empty(term.rows * factor.rows, 1);
                rt.kron(next, term, factor);
                term = std::move(next);
            }
            if (restore.storage) {
                auto canonical = rt.empty(dimension, 1);
                rt.gather(canonical, term, restore, false);
                term = std::move(canonical);
            }
            rt.linear(out, {out, term}, {1, state.coefficients[k]});
        }
        state.dense = std::move(out);
        return state.dense;
    }

    void coalesce(ProductState& state, std::size_t previous_rank) const {
        std::map<std::vector<ArrayKey>, std::size_t> positions;
        std::vector<Complex> coefficients;
        std::vector<std::vector<Array>> terms;
        for (std::size_t i = 0; i < state.terms.size(); ++i) {
            std::vector<ArrayKey> keys;
            for (const auto& part : state.terms[i])
                keys.push_back(array_key(part));
            const auto [entry, inserted] = positions.emplace(std::move(keys), terms.size());
            if (inserted) {
                coefficients.push_back(state.coefficients[i]);
                terms.push_back(state.terms[i]);
            } else {
                coefficients[entry->second] += state.coefficients[i];
            }
        }
        state.coefficients.clear();
        state.terms.clear();
        for (std::size_t i = 0; i < terms.size(); ++i) {
            if (coefficients[i] != Complex{}) {
                state.coefficients.push_back(coefficients[i]);
                state.terms.push_back(std::move(terms[i]));
            }
        }
        // Different summands of one local collapse amplitude share all of
        // their spectators. Add that complete local amplitude before pricing
        // rank growth; L1_A + L2_A cannot create A/spectator entanglement.
        for (std::size_t axis = 0; axis < flows.size() && state.terms.size() > 1; ++axis) {
            std::map<std::vector<ArrayKey>, std::vector<std::size_t>> shared;
            for (std::size_t i = 0; i < state.terms.size(); ++i) {
                std::vector<ArrayKey> key;
                for (std::size_t k = 0; k < flows.size(); ++k)
                    if (k != axis)
                        key.push_back(array_key(state.terms[i][k]));
                shared[std::move(key)].push_back(i);
            }
            std::vector<Complex> compact_coefficients;
            std::vector<std::vector<Array>> compact_terms;
            for (const auto& [key, indices] : shared) {
                auto parts = state.terms[indices.front()];
                auto coefficient = state.coefficients[indices.front()];
                if (indices.size() > 1) {
                    std::vector<Array> local;
                    std::vector<Complex> weights;
                    for (const auto i : indices) {
                        local.push_back(state.terms[i][axis]);
                        weights.push_back(state.coefficients[i]);
                    }
                    auto combined = rt.empty(parts[axis].rows, 1);
                    rt.linear(combined, local, weights);
                    parts[axis] = std::move(combined);
                    coefficient = 1;
                }
                compact_coefficients.push_back(coefficient);
                compact_terms.push_back(std::move(parts));
            }
            state.coefficients = std::move(compact_coefficients);
            state.terms = std::move(compact_terms);
        }
        const auto rank = state.terms.size();
        // Only actual rank growth changes the representation decision. An
        // unchanged local action must not erase known factors just because a
        // small Gram reduction costs more than this call's dense reduction.
        // A growing coherent jump still compares its full Gram work, without
        // a Hilbert-dimension cutoff or dropping nonzero terms.
        if (rank > previous_rank && double(rank) * rank * factor_elements >= dimension) {
            materialize(state);
            state.coefficients.clear();
            state.terms.clear();
        }
    }

    double weight(const ProductState& state) const {
        if (state.dense.storage)
            return rt.dot(state.dense, state.dense).real();
        using Wide = std::complex<long double>;
        long double sum = 0, magnitude = 0;
        std::map<std::pair<ArrayKey, ArrayKey>, Complex> overlaps;
        for (std::size_t i = 0; i < state.terms.size(); ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                const auto a = state.coefficients[i], b = state.coefficients[j];
                Wide entry = std::conj(Wide(a.real(), a.imag())) * Wide(b.real(), b.imag());
                for (std::size_t k = 0; k < flows.size(); ++k) {
                    const auto& left = state.terms[i][k];
                    const auto& right = state.terms[j][k];
                    const auto key = std::make_pair(array_key(left), array_key(right));
                    auto found = overlaps.find(key);
                    if (found == overlaps.end())
                        found = overlaps.emplace(key, rt.dot(left, right)).first;
                    const auto value = found->second;
                    entry *= Wide(value.real(), value.imag());
                }
                const long double value = (i == j ? 1 : 2) * entry.real();
                sum += value;
                magnitude += std::abs(value);
            }
        }
        if (!std::isfinite(sum) || !std::isfinite(magnitude))
            throw std::runtime_error("nonfinite structured trajectory weight");
        // Exact destructive interference is valid, but subtracting large
        // Gram terms cannot certify its small norm accurately. Retain the
        // ordinary coordinate sum, without dropping terms or singular values.
        if (magnitude && sum <= 64 * storage_epsilon(rt) * magnitude)
            return rt.dot(materialize(state), state.dense).real();
        return static_cast<double>(sum);
    }

    ProductState normalize(ProductState state, double probability) const {
        if (!(probability > 0))
            throw std::runtime_error("nonpositive trajectory weight");
        const double scale = 1 / std::sqrt(probability);
        if (state.dense.storage) {
            auto out = rt.empty(dimension, 1);
            rt.linear(out, {state.dense}, {scale});
            return {{}, {}, out};
        }
        for (auto& coefficient : state.coefficients)
            coefficient *= scale;
        return state;
    }

    ProductState propagate(const ProductState& state, double start, double duration, const Clock& clock) const {
        ProductState out{state.coefficients, state.terms, {}};
        std::vector<std::map<ArrayKey, Array>> prepared(flows.size());
        for (auto& term : out.terms) {
            for (std::size_t k = 0; k < flows.size(); ++k) {
                if (!flows[k])
                    continue;
                const auto key = array_key(term[k]);
                auto found = prepared[k].find(key);
                if (found == prepared[k].end()) {
                    auto value = flows[k]->propagate(term[k], {start, duration,
                        clock.rtol / (16 * flows.size()), clock.atol / (16 * flows.size()), clock.max_step});
                    found = prepared[k].emplace(key, std::move(value)).first;
                }
                term[k] = found->second;
            }
        }
        return out;
    }
};

} // namespace

Generator::ProductResult Generator::once_factored(
    std::vector<Complex> coefficients, std::vector<std::vector<Array>> terms,
    const Options& options, const std::vector<std::shared_ptr<NoJumpFlow>>& local_flows,
    const Indices& restore, const std::vector<Instruction>& jump_code,
    const std::vector<std::vector<ProductOperator>>& jump_channels,
    std::vector<ScalarCallback> callbacks, UniformCallback uniform,
    const NoJumpFlow* waiting_flow, JumpObserver observe) const {
    auto& kernel = evolution_->kernel;
    auto& rt = kernel.rt();
    std::lock_guard lock(rt.mutex);
    StorageUpdate storage{*this};
    Clock clock(options, rt);
    if (rt.fp32)
        throw std::invalid_argument("factored trajectory survival currently requires fp64");
    if (terms.empty() || coefficients.size() != terms.size() || local_flows.empty() ||
        jump_channels.size() != kernel.channel_count())
        throw std::invalid_argument("invalid factored trajectory state or channels");
    std::size_t dimension = 1, factor_elements = 0;
    for (const auto& term : terms) {
        if (term.size() != local_flows.size())
            throw std::invalid_argument("factored state and drift partition disagree");
        for (std::size_t k = 0; k < term.size(); ++k) {
            if (term[k].cols != 1 || term[k].rows != terms.front()[k].rows ||
                (local_flows[k] && !local_flows[k]->matches(rt, term[k].rows)))
                throw std::invalid_argument("local ket and drift dimensions disagree");
            check_finite(rt, term[k]);
        }
    }
    for (const auto& value : terms.front()) {
        if (dimension > std::numeric_limits<std::size_t>::max() / value.rows)
            throw std::invalid_argument("factored trajectory dimension overflow");
        dimension *= value.rows;
        factor_elements += value.rows;
    }
    if ((kernel.dimension() && kernel.dimension() != dimension) || !waiting_flow ||
        !waiting_flow->matches(rt, dimension) || !waiting_flow->useful() ||
        (restore.storage && restore.size != dimension))
        throw std::invalid_argument("factored trajectory and complete generator disagree");
    kernel.begin_operation();
    kernel.check_waiting_hamiltonian(clock.left);
    const auto timed = timed_registers(jump_code, callbacks);
    std::vector<bool> live(jump_code.size(), false);
    for (const auto& channel : jump_channels) {
        for (const auto& [coefficient, root, actions] : channel) {
            if (actions.size() != local_flows.size() || root >= static_cast<Index>(live.size()))
                throw std::invalid_argument("invalid product jump term");
            if (root >= 0)
                live[root] = true;
        }
    }
    ScalarProgram program(jump_code, std::move(live));
    const std::vector<bool> no_recycle;
    LindbladKernel::Action ordinary(kernel, GeneratorMode::no_jump, false, no_recycle);
    ProductExecution execution{rt, local_flows, restore, dimension, factor_elements};
    ProductState initial{std::move(coefficients), std::move(terms), {}};
    if (clock.duration == 0)
        return {std::move(initial.coefficients), std::move(initial.terms), std::nullopt};
    execution.coalesce(initial, initial.terms.size());
    const auto weight = [&](const ProductState& value) { return execution.weight(value); };
    const auto normalize = [&](ProductState value, double probability) {
        return execution.normalize(std::move(value), probability);
    };
    const auto draw = [&]() {
        const double value = uniform ? uniform() : rt.uniform();
        if (!std::isfinite(value) || !(value >= 0 && value < 1))
            throw std::invalid_argument("trajectory random values must be in [0, 1)");
        return value;
    };
    struct End { ProductState state; double time; bool event; };
    const auto wait = [&](const ProductState& state, double elapsed, double initial_weight, double threshold) -> End {
        if (state.dense.storage) {
            const auto result = waiting_flow->wait(state.dense, false, elapsed, clock, initial_weight, threshold,
                [&](const Array& value) { return rt.dot(value, value).real(); });
            return {{{}, {}, result.state}, result.time, result.event};
        }
        const double remaining = clock.duration - elapsed;
        auto out = execution.propagate(state, clock.start + elapsed, remaining, clock);
        const double survival = weight(out);
        if (!std::isfinite(survival) || survival > initial_weight * (1 + std::max(64 * storage_epsilon(rt), 16 * clock.rtol)))
            throw std::runtime_error("non-physical no-jump survival probability");
        if (threshold < 0 || survival > threshold)
            return {std::move(out), clock.duration, false};
        double last = remaining;
        const auto evaluate = [&](double delay) {
            out = execution.propagate(state, clock.start + elapsed, delay, clock);
            last = delay;
            return weight(out);
        };
        const double event = survival_crossing(0, remaining, initial_weight, survival, threshold, evaluate,
            2 * storage_epsilon(rt) * threshold, 8 * std::numeric_limits<double>::epsilon());
        if (last != event)
            evaluate(event);
        return {std::move(out), elapsed + event, true};
    };
    double evaluated = std::numeric_limits<double>::quiet_NaN();
    const auto apply_jump = [&](const ProductState& state, std::size_t channel, double time) {
        if (state.dense.storage) {
            auto out = rt.empty(dimension, 1);
            ordinary.jump(out, state.dense, channel, time);
            return ProductState{{}, {}, out};
        }
        if (time != evaluated || program.uses_callbacks()) {
            program.evaluate(rt, time, callbacks);
            evaluated = time;
        }
        ProductState out;
        OperatorAction::Scratch scratch;
        const auto& operators = jump_channels[channel];
        std::map<std::pair<const OperatorAction*, ArrayKey>, Array> memo;
        for (std::size_t i = 0; i < state.terms.size(); ++i) {
            for (const auto& [coefficient, root, actions] : operators) {
                auto term = state.terms[i];
                for (std::size_t k = 0; k < actions.size(); ++k) {
                    if (!actions[k])
                        continue;
                    const auto& action = *actions[k];
                    const auto key = std::make_pair(&action, array_key(term[k]));
                    auto found = memo.find(key);
                    if (found == memo.end()) {
                        auto result = rt.empty(action.rows(), 1);
                        action.apply(rt, result, term[k], false, scratch);
                        found = memo.emplace(key, std::move(result)).first;
                    }
                    term[k] = found->second;
                }
                if (root >= 0) {
                    auto scaled = rt.empty(term.front().rows, 1);
                    rt.series(scaled, {{term.front(), root}}, program.registers());
                    term.front() = std::move(scaled);
                }
                out.coefficients.push_back(coefficient * state.coefficients[i]);
                out.terms.push_back(std::move(term));
            }
        }
        execution.coalesce(out, state.terms.size());
        return out;
    };
    auto result = sample_trajectory(std::move(initial), clock, kernel.channel_count(),
        std::max(1e-12, 16 * storage_epsilon(rt)), wait, weight, normalize, apply_jump, draw, observe,options.trajectory);
    return {std::move(result.coefficients), std::move(result.terms),
        result.dense.storage ? std::optional<Array>(result.dense) : std::nullopt};
}

} // namespace hb
