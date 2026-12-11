#include "no_jump.hpp"
#include "generator.hpp"
#include "operators/density_ops.hpp"
#include "operators/operator_action.hpp"
#include "propagation/exponential.hpp"
#include "propagation/harmonic_flow.hpp"
#include "propagation/periodic.hpp"

#include <map>
#include <numeric>

namespace hb {

using runtime_ops::copy_to;
using runtime_ops::identity;
using runtime_ops::storage_epsilon;

Integrator::Result wait_on_propagator(Runtime& rt, Array& waiting, double elapsed, const Clock& clock,
                                      double initial_weight, double threshold, const WaitingAction& apply,
                                      const SurvivalWeight& weight, std::optional<double> endpoint_weight) {
    const double remaining = clock.duration - elapsed;
    if (!endpoint_weight) {
        apply(waiting, remaining, elapsed == 0);
        endpoint_weight = weight(waiting);
    }
    const double survival = *endpoint_weight;
    if (survival > initial_weight * (1 + std::max(64 * storage_epsilon(rt), 16 * clock.rtol)))
        throw std::runtime_error("non-physical no-jump survival probability");
    if (threshold < 0 || survival > threshold)
        return {waiting, clock.duration, false};

    // State storage limits the survival accuracy, but an early exit at
    // several FP32 ulps can move a fast coherent phase at the jump.
    const double probability_tolerance = (rt.fp32 ? 0.5 : 2) * storage_epsilon(rt) * threshold;
    double last = remaining;
    const double event = survival_crossing(0, remaining, initial_weight, survival, threshold,
        [&](double probe) {
            apply(waiting, probe, false);
            last = probe;
            return weight(waiting);
        }, probability_tolerance, 8 * std::numeric_limits<double>::epsilon());
    if (last != event)
        apply(waiting, event, false);
    return {waiting, elapsed + event, true};
}

Integrator::Result diagonal_wait(Runtime& rt, Array& out, Array& scratch, const Array& rates,
                                 const Array& state, bool mixed, double elapsed, const Clock& clock,
                                 double initial_weight, double threshold) {
    const auto input = mixed ? state.view(rates.rows, rates.rows) : state;
    const auto mass = [&](DecayPart part, double t) {
        return rt.diagonal_decay_sum(rates, input, mixed, t, part);
    };
    const double remaining = clock.duration - elapsed;
    const double min_normal = rt.fp32 ? std::numeric_limits<float>::min() : std::numeric_limits<double>::min();
    double delay = remaining, survival = initial_weight;
    bool event = false;
    if (threshold >= 0) {
        // S(h) = dark + sum_j p_j exp(2 Re(g_j) h) over decaying rows.
        // Near the plateau, subtract dark from the target before summing.
        // Near the start, compare the lost probability using expm1.
        const double dark = mass(DecayPart::stationary, 0);
        const double target = threshold - dark, loss = initial_weight - threshold;
        survival = dark;
        if (target > 0) {
            const bool early = loss < target;
            const auto probe = [&](double t) {
                return early ? -mass(DecayPart::lost, t) : mass(DecayPart::remaining, t);
            };
            const double goal = early ? -loss : target;
            const double end = probe(remaining);
            if (!std::isfinite(end))
                throw std::runtime_error("nonfinite diagonal survival probability");
            if (end <= goal) {
                const auto eps = std::numeric_limits<double>::epsilon();
                delay = survival_crossing(0, remaining, early ? 0 : initial_weight - dark,
                                          end, goal, probe, 2 * eps * std::abs(goal), 4 * eps);
                event = true;
                survival = threshold;
            } else {
                survival = early ? initial_weight + end : dark + end;
                if (survival > initial_weight * (1 + std::max(64 * storage_epsilon(rt), 16 * clock.rtol)))
                    throw std::runtime_error("non-physical no-jump survival probability");
            }
        }
        // A floor already above the threshold excludes a jump. Only a tiny
        // floor needs the actual endpoint mass for the scaling below.
        if (target <= 0 && dark < min_normal)
            survival += mass(DecayPart::remaining, remaining);
    }

    unsigned pieces = 1;
    double factor = 1;
    if (survival > 0 && survival < std::sqrt(min_normal)) {
        // Even a representable survival can underflow after multiplication
        // by a small jump rate. Rescale the state by a common factor after
        // locating the event; it cancels from all conditional probabilities.
        // Distribute it over the interval to avoid underflow before scaling.
        const double log_weight = std::log(survival / initial_weight);
        pieces = static_cast<unsigned>(std::ceil(2 * log_weight / std::log(min_normal)));
        factor = std::exp(-log_weight / pieces / (mixed ? 1 : 2));
    }
    auto in = state;
    for (unsigned j = 0; j < pieces; ++j) {
        if (mixed)
            apply_diagonal_sandwich(rt, out, in, rates, delay / pieces, scratch);
        else
            rt.diagonal_exp(out, rates, in, delay / pieces);
        if (factor != 1)
            rt.linear(out, {out}, {factor});
        in = out;
    }
    return {out, event ? elapsed + delay : clock.duration, event};
}

Integrator::Result propagate_sparse_drift(Runtime& rt, const OperatorAction& drift, const Array& state,
                                          double elapsed, const Clock& clock, double initial_weight,
                                          double threshold, const SurvivalWeight& weight) {
    const double remaining = clock.duration - elapsed;
    // An error in survival moves the event in time, which can amplify the
    // phase error at the jump when the coherent motion is much faster than decay.
    const double rtol = threshold < 0 ? clock.rtol : std::max(8 * storage_epsilon(rt), clock.rtol / 16);
    const auto scale = contractive_scale(remaining * drift.norm_bound(), rtol, rt.fp32);
    OperatorAction::Scratch scratch;
    const auto apply = [&](Array& out, const Array& in, double alpha) {
        drift.apply(rt, out, in, false, scratch, alpha);
    };
    const double row_work = drift.row_work();
    const auto propagate = [&](Array& out, double duration, bool) {
        out = exponential_action(rt, state, drift.norm_bound(), duration, apply, rtol, clock.atol,
                                 row_work, FieldExtents::contraction());
    };
    Array next;
    if (threshold < 0) {
        propagate(next, remaining, false);
        return {next, clock.duration, false};
    }
    if (!scale.steps)
        return wait_on_propagator(rt, next, elapsed, clock, initial_weight, threshold, propagate, weight);
    const auto plan = krylov_plan(state.rows, row_work, rtol, double(scale.steps) * scale.degree);
    if (plan.cycles > 1) {
        auto [trial, completed] = krylov_action(rt, state, drift.norm_bound(), remaining, apply,
                                                rtol, clock.atol, plan, FieldExtents::contraction());
        if (completed == state.cols)
            return wait_on_propagator(rt, trial, elapsed, clock, initial_weight, threshold, propagate,
                                      weight, weight(trial));
        // Repeated probes must not silently redo a cost-rejected polynomial
        // from the interval start. Localize on the accepted Taylor step below.
    }

    next = rt.empty(state.rows, state.cols);
    auto current = rt.copy(state);
    double left = elapsed, left_weight = initial_weight;
    TaylorStep polynomial(rt, state);
    for (std::size_t j = 1; j <= scale.steps; ++j) {
        const double right = (j == scale.steps) ? clock.duration : elapsed + remaining * (double(j) / scale.steps);
        const double step = right - left;
        polynomial.apply(next, current, step, scale.degree, apply);
        const double survival = weight(next);
        if (survival <= threshold) {
            // Locate the jump from this left endpoint, not by repeatedly
            // propagating the whole no-jump interval from its initial state.
            Clock segment = clock;
            segment.duration = step;
            auto result = wait_on_propagator(rt, next, 0, segment, left_weight, threshold,
                [&](Array& out, double h, bool) { polynomial.apply(out, current, h, scale.degree, apply); },
                weight, survival);
            result.time += left;
            return result;
        }
        left_weight = survival;
        std::swap(current, next);
        left = right;
    }
    if (left_weight > initial_weight * (1 + std::max(64 * storage_epsilon(rt), 16 * clock.rtol)))
        throw std::runtime_error("non-physical no-jump survival probability");
    return {current, clock.duration, false};
}

struct NoJumpFlow::Impl {
    struct Factor {
        std::shared_ptr<Impl> flow;
        Indices gather, restore;
    };

    struct Block {
        std::unique_ptr<HarmonicFlow> flow;
        Indices positions;
        Array id;
        double carrier = 0;
        std::size_t offset = 0;
        bool exact = false;
    };

    struct PeriodMap {
        double start, rtol, atol, max_step;
        std::uint64_t count;
        std::vector<std::pair<Array, Array>> blocks;
    };

    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Generator> generator;
    std::size_t dim = 0, compact_size = 0;
    double period, fastest = 0, driven_fastest = 0;
    double scalar_loss = -1;
    bool useful = false;
    Indices diagonal_positions;
    Array diagonal_ones, compact_identity;
    std::vector<double> diagonal_frequencies;
    std::vector<Array> diagonal_rates;
    std::vector<Block> blocks;
    std::vector<Factor> factors;
    std::vector<PeriodMap> period_cache;

    std::size_t storage_bytes() const {
        const auto item=runtime->fp32?8:16;
        std::size_t bytes=sizeof(*this)+(diagonal_ones.size()+compact_identity.size())*item
            +diagonal_positions.size*sizeof(Index)+diagonal_frequencies.capacity()*sizeof(double)
            +diagonal_rates.capacity()*sizeof(Array)+blocks.capacity()*sizeof(Block)
            +factors.capacity()*sizeof(Factor)+period_cache.capacity()*sizeof(PeriodMap);
        for(const auto& rates:diagonal_rates)bytes+=rates.size()*item;
        for(const auto& block:blocks)bytes+=block.flow->storage_bytes()+block.positions.size*sizeof(Index)+block.id.size()*item;
        for(const auto& factor:factors)bytes+=factor.flow->storage_bytes()+(factor.gather.size+factor.restore.size)*sizeof(Index);
        for(const auto& period:period_cache){
            bytes+=period.blocks.capacity()*sizeof(std::pair<Array,Array>);
            for(const auto& block:period.blocks)bytes+=(block.first.size()+block.second.size())*item;
        }
        return bytes;
    }

    Impl(std::shared_ptr<Runtime> rt, std::size_t dimension, std::shared_ptr<Generator> value)
        : runtime(std::move(rt)), generator(std::move(value)), dim(dimension),
          period(std::numeric_limits<double>::infinity()), useful(true) {
        if (!runtime || !dim || !generator || !generator->matches(*runtime, dim))
            throw std::invalid_argument("local no-jump generator and runtime disagree");
    }

    Impl(std::shared_ptr<Runtime> rt, std::size_t dimension,
         std::vector<NoJumpFlow::LocalDrift> local)
        : runtime(std::move(rt)), dim(dimension), period(std::numeric_limits<double>::infinity()) {
        if (!runtime || !dim || local.empty())
            throw std::invalid_argument("a product no-jump flow needs a runtime and local generators");
        std::lock_guard lock(runtime->mutex);
        for (auto& [n, values, gather, restore] : local) {
            if (!NoJumpFlow::fits(n, 1) || values.size() != n * n || dim % n ||
                gather.size != dim || restore.size != dim)
                throw std::invalid_argument("local no-jump generator and tensor axes disagree");
            factors.push_back({std::make_shared<Impl>(runtime, n, std::move(values)), gather, restore});
        }
        finish_factors();
    }

    Impl(std::shared_ptr<Runtime> rt, std::size_t dimension,
         std::vector<NoJumpFlow::LocalFlow> local)
        : runtime(std::move(rt)), dim(dimension), period(std::numeric_limits<double>::infinity()) {
        if (!runtime || !dim || local.empty())
            throw std::invalid_argument("a product no-jump flow needs a runtime and local generators");
        std::lock_guard lock(runtime->mutex);
        for (auto& [flow, gather, restore] : local) {
            if (!flow || flow->impl_->runtime != runtime || !flow->impl_->dim || dim % flow->impl_->dim ||
                gather.size != dim || restore.size != dim)
                throw std::invalid_argument("local no-jump generator and tensor axes disagree");
            factors.push_back({flow->impl_, gather, restore});
        }
        finish_factors();
    }

    void finish_factors() {
        useful = std::all_of(factors.begin(), factors.end(), [](const Factor& f) { return f.flow->useful; });
        double loss = 0;
        for (const auto& factor : factors) {
            fastest = std::max(fastest, factor.flow->fastest);
            driven_fastest = std::max(driven_fastest, factor.flow->driven_fastest);
            if (factor.flow->scalar_loss < 0)
                loss = -std::numeric_limits<double>::infinity();
            else
                loss += factor.flow->scalar_loss;
        }
        if (std::isfinite(loss))
            scalar_loss = loss;
    }

    Impl(std::shared_ptr<Runtime> rt, std::size_t n, std::vector<Complex> constant)
        : runtime(std::move(rt)), dim(n), period(std::numeric_limits<double>::infinity()) {
        std::map<double, std::vector<Complex>> host;
        host.emplace(0, std::move(constant));
        prepare_blocks(host);
    }

    Impl(std::shared_ptr<Runtime> rt, const std::vector<std::pair<double, Array>>& modes, double p)
        : runtime(std::move(rt)), period(p) {
        if (!runtime || !(period > 0))
            throw std::invalid_argument("no-jump flow requires a runtime and a positive period or infinity");
        for (const auto& [w, matrix] : modes) {
            if (!std::isfinite(w) || !matrix.storage || !matrix.rows || matrix.rows != matrix.cols ||
                (dim && dim != matrix.rows))
                throw std::invalid_argument("no-jump modes require finite frequencies and matching square matrices");
            dim = matrix.rows;
            fastest = std::max(fastest, std::abs(w));
        }
        if (!NoJumpFlow::fits(dim, modes.size()))
            return;

        auto& r = *runtime;
        std::lock_guard lock(r.mutex);
        std::map<double, std::vector<Complex>> host;
        for (const auto& [w, matrix] : modes) {
            auto entries = r.download(matrix);
            if (auto [it, inserted] = host.try_emplace(w, std::move(entries)); !inserted) {
                for (std::size_t i = 0; i < entries.size(); ++i)
                    it->second[i] += entries[i];
            }
        }
        prepare_blocks(host);
    }

    void prepare_blocks(const std::map<double, std::vector<Complex>>& host) {
        auto& r = *runtime;
        // If A + A^dagger is one constant scalar, the original global
        // threshold already determines the waiting time without a root solve.
        const auto base = host.find(0);
        const double loss = base == host.end() ? 0 : -2 * base->second[0].real();
        bool scalar = std::isfinite(loss) && loss >= 0;
        for (const auto& [w, entries] : host) {
            const auto dual = host.find(-w);
            for (std::size_t j = 0; j < dim && scalar; ++j) {
                for (std::size_t i = 0; i < dim && scalar; ++i) {
                    const auto adjoint = dual == host.end() ? Complex{} : std::conj(dual->second[j + i * dim]);
                    scalar = entries[i + j * dim] + adjoint == Complex(w == 0 && i == j ? -loss : 0);
                }
            }
        }
        if (scalar)
            scalar_loss = loss;

        std::vector<std::size_t> parent(dim);
        std::iota(parent.begin(), parent.end(), 0);
        const auto root = [&](std::size_t i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        for (const auto& [w, entries] : host) {
            for (std::size_t j = 0; j < dim; ++j) {
                for (std::size_t i = 0; i < dim; ++i) {
                    const auto value = entries[i + j * dim];
                    if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                        throw std::invalid_argument("no-jump mode matrices must be finite");
                    if (value != Complex{})
                        parent[root(i)] = root(j);
                }
            }
        }
        std::vector<std::vector<std::size_t>> connected(dim);
        for (std::size_t i = 0; i < dim; ++i)
            connected[root(i)].push_back(i);

        std::vector<std::size_t> diagonal;
        for (const auto& rows : connected) {
            const std::size_t n = rows.size();
            if (n == 0)
                continue;
            if (n == 1) {
                diagonal.push_back(rows.front());
                continue;
            }
            if (!fits_dense_exponential(r, n, host.size() + 2))
                return;

            Block block;
            std::vector<std::pair<double, Array>> local;
            std::vector<Index> positions;
            for (auto j : rows)
                for (auto i : rows)
                    positions.push_back(static_cast<Index>(i + j * dim));
            for (const auto& [w, entries] : host) {
                std::vector<Complex> values;
                for (auto i : positions)
                    values.push_back(entries[i]);
                if (w == 0) {
                    double low = values[0].imag(), high = low;
                    for (std::size_t i = 1; i < n; ++i) {
                        low = std::min(low, values[i + i * n].imag());
                        high = std::max(high, values[i + i * n].imag());
                    }
                    block.carrier = low / 2 + high / 2;
                    for (std::size_t i = 0; i < n; ++i)
                        values[i + i * n] -= Complex(0, block.carrier);
                }
                if (std::any_of(values.begin(), values.end(), [](Complex z) { return z != Complex{}; }))
                    local.emplace_back(w, r.upload(n, n, values.data()));
            }
            block.flow = std::make_unique<HarmonicFlow>(r, local, period);
            block.positions = r.indices(positions);
            block.id = identity(r, n);
            block.exact = block.flow->has_exact_action();
            block.flow->allow_contractive_spectrum();
            if (!block.exact) {
                block.offset = compact_size;
                compact_size += n * n;
                driven_fastest = std::max(driven_fastest, block.flow->bandwidth());
            }
            blocks.push_back(std::move(block));
        }

        if (!diagonal.empty()) {
            std::vector<Index> positions;
            for (auto i : diagonal)
                positions.push_back(static_cast<Index>(i + i * dim));
            diagonal_positions = r.indices(positions);
            diagonal_ones = r.empty(diagonal.size(), 1);
            r.fill(diagonal_ones, 1);
            for (const auto& [w, entries] : host) {
                std::vector<Complex> values;
                for (auto i : positions)
                    values.push_back(entries[i]);
                if (std::any_of(values.begin(), values.end(), [](Complex z) { return z != Complex{}; })) {
                    diagonal_frequencies.push_back(w);
                    diagonal_rates.push_back(r.upload(diagonal.size(), 1, values.data()));
                }
            }
        }

        useful = !compact_size || !diagonal.empty() || blocks.size() > 1 ||
                 blocks.front().carrier != 0 || std::isfinite(period);
        if (useful && compact_size) {
            compact_identity = r.empty(compact_size, 1);
            for (const auto& block : blocks) {
                if (!block.exact) {
                    auto target = compact_identity.view(block.id.rows, block.id.cols, block.offset);
                    copy_to(r, target, block.id);
                }
            }
        }
    }

    struct Workspace {
        Impl& owner;
        bool mixed;
        double spectral_budget;
        Array amplitude, integral, diagonal, sandwich;
        std::vector<Complex> weights;

        Workspace(Impl& impl, bool is_mixed, double budget)
            : owner(impl), mixed(is_mixed), spectral_budget(budget), amplitude(impl.runtime->empty(impl.dim, impl.dim)) {
            if (owner.diagonal_positions.size) {
                integral = owner.runtime->empty(owner.diagonal_positions.size, 1);
                diagonal = owner.runtime->empty(integral.rows, 1);
                weights.resize(owner.diagonal_frequencies.size());
            }
        }

        const Array& propagator(const Array& compact, double start, double duration, bool retain) {
            auto& rt = *owner.runtime;
            rt.fill(amplitude, 0);
            const auto& frequencies = owner.diagonal_frequencies;
            if (owner.diagonal_positions.size) {
                if (frequencies.empty()) {
                    rt.scatter(amplitude, owner.diagonal_ones, owner.diagonal_positions);
                } else if (frequencies.size() == 1 && frequencies[0] == 0) {
                    rt.diagonal_exp(diagonal, owner.diagonal_rates.front(), owner.diagonal_ones, duration);
                    rt.scatter(amplitude, diagonal, owner.diagonal_positions);
                } else {
                    for (std::size_t i = 0; i < frequencies.size(); ++i) {
                        const double w = frequencies[i], half = w * (duration * 0.5);
                        const double scale = half == 0 ? duration : duration * (std::sin(half) / half);
                        weights[i] = scale * phase(w, start) * phase(w, duration * 0.5);
                    }
                    rt.linear(integral, owner.diagonal_rates, weights);
                    rt.diagonal_exp(diagonal, integral, owner.diagonal_ones, 1);
                    rt.scatter(amplitude, diagonal, owner.diagonal_positions);
                }
            }
            for (auto& block : owner.blocks) {
                const auto n = block.id.rows;
                auto transition = block.id;
                if (!block.exact) {
                    transition = compact.view(n, n, block.offset);
                } else {
                    transition = block.flow->exact_matrix(block.id, start, duration, retain, spectral_budget);
                }
                if (block.carrier != 0) {
                    auto shifted = rt.empty(n, n);
                    rt.linear(shifted, {transition}, {phase(block.carrier, duration)});
                    transition = std::move(shifted);
                }
                rt.scatter(amplitude, transition, block.positions);
            }
            return amplitude;
        }

        void apply(Array& out, const Array& in, const Array& compact, double start, double duration, bool retain) {
            auto& rt = *owner.runtime;
            propagator(compact, start, duration, retain);
            if (mixed)
                apply_sandwich(rt, out, in, amplitude, amplitude, true, sandwich, 0);
            else
                rt.gemm(out, amplitude, in, false, false, 1, 0);
        }
    };

    const PeriodMap& period_map(double start, const Clock& clock, std::uint64_t count,
                                PeriodMap* temporary) {
        for (const auto& memo : period_cache) {
            if (memo.start == start && memo.rtol / memo.count <= clock.rtol / count &&
                memo.atol / memo.count <= clock.atol / count && memo.max_step <= clock.max_step)
                return memo;
        }
        PeriodMap maps{start, clock.rtol, clock.atol, clock.max_step, count, {}};
        for (auto& block : blocks) {
            if (block.exact)
                continue;
            std::vector<Complex> anchors;
            for (double w : block.flow->angular_frequencies())
                anchors.push_back(phase(w, start));
            const auto solve = [&](double factor) {
                return block.flow->adaptive(block.id, period_step(*runtime, clock, period, count, factor), anchors);
            };
            maps.blocks.emplace_back(solve(coarse_period_factor), solve(fine_period_factor));
        }
        if (temporary) {
            *temporary = std::move(maps);
            return *temporary;
        }
        if (period_cache.size() == 4)
            period_cache.erase(period_cache.begin());
        period_cache.push_back(std::move(maps));
        return period_cache.back();
    }

    std::pair<double, Array> periodic_prefix(Workspace& work, const Array& state, const Clock& clock,
                                            double elapsed, double threshold, const SurvivalWeight& weight, bool retain_endpoint) {
        // Reuse the same monodromy for repeated preparations at the initial phase.
        // After a jump the phase is generally different, so let the localizer run.
        const double whole = std::floor(clock.duration / period);
        if (elapsed != 0 || whole < 1 || whole >= 0x1p53 || !period_power_worthwhile(whole, 1, 1))
            return {};
        const auto count = static_cast<std::uint64_t>(whole);
        std::uint64_t budget = 1;
        while (budget < count)
            budget *= 2;
        if (clock.rtol * coarse_period_factor / budget < 8 * storage_epsilon(*runtime))
            return {};
        for (const auto& block : blocks) {
            if (!block.exact) {
                for (double w : block.flow->angular_frequencies()) {
                    const double at_end = clock.start + whole * period;
                    if (!std::isfinite(w * period) || !std::isfinite(w * at_end) ||
                        !periodic_phase_matches(w, period, whole, clock.rtol) ||
                        std::abs(phase(w, at_end) - phase(w, clock.start)) > clock.rtol * 0.125)
                        return {};
                }
            }
        }
        try {
            auto& rt = *runtime;
            auto frames = rt.empty(compact_size, 1), coarse = rt.empty(state.rows, state.cols);
            auto fine = rt.empty(state.rows, state.cols), error = rt.empty(state.rows, state.cols);
            const auto trial = [&](const PeriodMap& memo, Array& out, std::uint64_t n, bool refined) {
                std::size_t i = 0;
                for (auto& block : blocks) {
                    if (block.exact)
                        continue;
                    const auto& pair = memo.blocks[i++];
                    auto matrix = apply_period_power(rt, refined ? pair.second : pair.first, n, block.id);
                    auto into = frames.view(block.id.rows, block.id.cols, block.offset);
                    copy_to(rt, into, matrix);
                }
                work.apply(out, state, frames, clock.start, double(n) * period, retain_endpoint && n == count);
            };
            std::uint64_t lo = 0;
            Array last;
            const double margin = 64 * storage_epsilon(rt) * weight(state);
            // Only skip whole periods with both an endpoint error check and
            // survival above threshold. Refine the reusable period rather than
            // abandoning it when a superposition exposes a larger error.
            while (clock.rtol * coarse_period_factor / budget > 8 * storage_epsilon(rt)) {
                PeriodMap temporary;
                const auto& memo = period_map(clock.start, clock, budget, retain_endpoint ? nullptr : &temporary);
                std::uint64_t hi = count + 1, n = count;
                while (n > lo && n < hi) {
                    if (double(n) * period > clock.duration)
                        return {};
                    trial(memo, coarse, n, false);
                    trial(memo, fine, n, true);
                    rt.linear(error, {coarse, fine}, {1, -1});
                    if (!(rt.error(coarse, fine, error, clock.rtol, clock.atol) <= 0.125))
                        break;
                    const double a = weight(coarse), b = weight(fine);
                    if (threshold < 0 || std::min(a, b) > threshold + 8 * std::abs(a - b) + margin) {
                        lo = n;
                        if (!last.storage)
                            last = rt.empty(state.rows, state.cols);
                        copy_to(rt, last, fine);
                    } else {
                        hi = n;
                    }
                    n = lo + (hi - lo) / 2;
                }
                if (n == lo || budget > std::numeric_limits<std::uint64_t>::max() / 8)
                    break;
                budget *= 8;
            }
            return {double(lo) * period, last};
        } catch (const std::runtime_error&) {
            return {};
        }
    }

    Integrator::Result wait(const Array& state, bool mixed, double elapsed, Clock clock,
                            double initial_weight, double threshold, const SurvivalWeight& weight) {
        auto& rt = *runtime;
        clock.event_search=clock.event_search||threshold>=0;
        if (generator) {
            Array out;
            const auto apply = [&](Array& target, double duration, bool) {
                Options options{clock.start + elapsed, duration, clock.rtol / 16, clock.atol / 16, clock.max_step};
                options.event_search=clock.event_search;
                if (!mixed) {
                    target = generator->amplitude(state, options);
                } else {
                    auto matrix = generator->amplitude(runtime_ops::identity(rt, dim), options);
                    auto left = rt.empty(dim, dim);
                    target = rt.empty(state.rows, state.cols);
                    rt.gemm(left, matrix, state.view(dim, dim), false, false, 1, 0);
                    auto square = target.view(dim, dim);
                    rt.gemm(square, left, matrix, false, true, 1, 0);
                }
            };
            return wait_on_propagator(rt, out, elapsed, clock, initial_weight, threshold, apply, weight);
        }
        // Leave room for norm evaluation and, for density input, both sides
        // of the amplitude action. Tensor factors share the same budget.
        const double spectral_budget = clock.rtol / (mixed ? 32 : 16);
        if (std::isfinite(period) && fastest > 0 && std::abs(clock.start) > period) {
            // Only the periodic drift clock is rebased. Generator still evaluates
            // every collapse operator at the original absolute event time.
            const double remainder = std::remainder(clock.start, period);
            const auto anchor = phase(fastest, clock.start) * std::conj(phase(fastest, remainder));
            const double start = remainder + std::arg(anchor) / fastest;
            const auto same_phase = [&](double w) {
                return std::abs(phase(w, start) - phase(w, clock.start)) <= 0.125 * clock.rtol;
            };
            if (std::all_of(diagonal_frequencies.begin(), diagonal_frequencies.end(), same_phase) &&
                std::all_of(blocks.begin(), blocks.end(), [&](const Block& block) {
                    const auto& frequencies = block.flow->angular_frequencies();
                    return std::all_of(frequencies.begin(), frequencies.end(), same_phase);
                }))
                clock = Clock({start, clock.duration, clock.rtol, clock.atol, clock.max_step}, rt);
        }
        bool known_jump = false;
        if (scalar_loss >= 0 && threshold >= 0) {
            if (scalar_loss > 0 && threshold > 0) {
                const double logarithm = threshold >= initial_weight * 0.5
                    ? -std::log1p((threshold - initial_weight) / initial_weight)
                    : std::log(initial_weight) - std::log(threshold);
                const double delay = logarithm / scalar_loss;
                if (delay <= clock.duration - elapsed) {
                    clock.duration = elapsed + delay;
                    if (!(clock.duration > elapsed))
                        throw std::runtime_error("jump time could not be resolved at this precision");
                    known_jump = true;
                }
            }
            threshold = -1;
        }
        if (!factors.empty()) {
            auto out = rt.empty(state.rows, state.cols);
            std::array<Array, 2> work;
            const auto buffers = mixed ? 1 : std::min(factors.size() - 1, work.size());
            for (std::size_t i = 0; i < buffers; ++i)
                work[i] = rt.empty(state.rows, state.cols);
            std::vector<Workspace> local;
            local.reserve(factors.size());
            for (auto& factor : factors)
                local.emplace_back(*factor.flow, false, spectral_budget / factors.size());
            OperatorAction::Scratch scratch;
            const auto product = [&](Array& target, double duration, bool retain) {
                auto input = mixed ? state.view(dim, dim) : state;
                for (std::size_t i = 0; i < factors.size(); ++i) {
                    auto& factor = factors[i];
                    Array exponential;
                    if (!factor.flow->fastest && !factor.flow->generator) {
                        exponential = local[i].propagator({}, 0, duration, retain && !known_jump);
                    } else {
                        auto local_clock = Clock({clock.start + elapsed, duration,
                            clock.rtol / factors.size(), clock.atol / factors.size(), clock.max_step}, rt);
                        local_clock.event_search=clock.event_search;
                        const auto id = runtime_ops::identity(rt, factor.flow->dim);
                        exponential = factor.flow->wait(id, false, 0, local_clock, double(id.rows), -1,
                            [&](const Array& x) { return rt.dot(x, x).real(); }).state;
                    }
                    const OperatorAction lift(OperatorAction(exponential), dim / exponential.rows,
                                              factor.gather, factor.restore);
                    if (mixed) {
                        // Each local U acts on both indices of the joint operator,
                        // retaining cross-factor coherences for the joint survival trace.
                        auto left = work[0].view(dim, dim), rho = target.view(dim, dim);
                        lift.apply(rt, left, input, false, scratch);
                        rt.transform(rho, left, true, true);
                        lift.apply(rt, left, rho, false, scratch);
                        rt.transform(rho, left, true, true);
                        input = rho;
                    } else {
                        auto& output = i + 1 == factors.size() ? target : work[i % work.size()];
                        lift.apply(rt, output, input, false, scratch);
                        input = output;
                    }
                }
            };
            // One survival weight and one threshold for the whole state.
            auto result = wait_on_propagator(rt, out, elapsed, clock, initial_weight, threshold, product, weight);
            result.event = result.event || known_jump;
            return result;
        }
        Workspace workspace(*this, mixed, spectral_budget);
        auto out = rt.empty(state.rows, state.cols);
        if (!compact_size) {
            const auto exact = [&](Array& target, double duration, bool retain) {
                workspace.apply(target, state, {}, clock.start + elapsed, duration, retain && !known_jump);
            };
            auto result = wait_on_propagator(rt, out, elapsed, clock, initial_weight, threshold, exact, weight);
            result.event = result.event || known_jump;
            return result;
        }

        if (threshold >= 0) {
            // Survival errors are converted to time errors, which can affect
            // relative phases between fast exact blocks and driven blocks.
            clock.rtol = std::max(8 * storage_epsilon(rt), clock.rtol * 0.125);
            clock.atol = std::max(std::numeric_limits<double>::min(), clock.atol * 0.125);
        }

        auto [prefix, advanced] = periodic_prefix(workspace, state, clock, elapsed, threshold, weight, !known_jump);
        const double begin = elapsed + prefix;
        const Array& input = advanced.storage ? advanced : state;
        if (begin >= clock.duration)
            return {input, clock.duration, known_jump};

        struct Driven {
            const Block& block;
            HarmonicFlow::Action action;
        };
        std::vector<Driven> driven;
        for (const auto& block : blocks) {
            if (!block.exact)
                driven.push_back({block, HarmonicFlow::Action(*block.flow)});
        }
        const auto rhs = [&](Array& slope, const Array& frames, double time) {
            for (auto& active : driven) {
                const auto n = active.block.id.rows, offset = active.block.offset;
                auto target = slope.view(n, n, offset);
                active.action(target, frames.view(n, n, offset), time);
            }
        };
        const auto reconstruct = [&](const Array& frames, double time, bool retain) {
            workspace.apply(out, input, frames, clock.start + begin, time - begin, retain);
        };
        auto local = clock;
        local.max_step = std::min(clock.max_step, harmonic_step_phase / driven_fastest);
        Integrator integrator(rt, compact_identity);
        auto result = integrator.run(compact_identity, begin, local, rhs, [&](const Array& frames, double time) {
            // Adaptive steps and root trials must not evict reusable endpoints.
            reconstruct(frames, time, false);
            return weight(out);
        }, threshold);
        reconstruct(result.state, result.time, begin == 0 && !result.event && !known_jump);
        return {out, result.time, result.event || known_jump};
    }
};

NoJumpFlow::NoJumpFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes, double period)
    : impl_(std::make_shared<Impl>(std::move(runtime), modes, period)) {}

NoJumpFlow::NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension,
                      std::vector<LocalDrift> factors)
    : impl_(std::make_shared<Impl>(std::move(runtime), dimension, std::move(factors))) {}

NoJumpFlow::NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension,
                      std::vector<LocalFlow> factors)
    : impl_(std::make_shared<Impl>(std::move(runtime), dimension, std::move(factors))) {}

NoJumpFlow::NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension,
                      std::shared_ptr<Generator> generator)
    : impl_(std::make_shared<Impl>(std::move(runtime), dimension, std::move(generator))) {}

NoJumpFlow::~NoJumpFlow() = default;
std::size_t NoJumpFlow::storage_bytes() const { return sizeof(*this)+impl_->storage_bytes(); }
void NoJumpFlow::observe_storage(std::function<void(std::size_t)> observer) {
    storage_observer_=std::move(observer);observed_bytes_=0;storage_updated();
}
void NoJumpFlow::storage_updated() const noexcept {
    if(!storage_observer_)return;
    const auto bytes=storage_bytes();
    // Store before calling the owner: an eviction may synchronously update
    // another budget which reads this shared flow again.
    if(bytes!=observed_bytes_){observed_bytes_=bytes;storage_observer_(bytes);}
}

bool NoJumpFlow::fits(std::size_t dimension, std::size_t modes) noexcept {
    // Host proof uses complex doubles for every mode, including on FP32
    // runtimes. Budget simultaneous downloaded modes, block/augmented
    // mode copies and square staging (positions, basis and workspace).
    constexpr std::size_t capacity = (8 * 1024 * 1024) / sizeof(Complex);
    return dimension && modes <= capacity / 3 &&
           dimension <= capacity / dimension / (3 * modes + 5);
}

bool NoJumpFlow::matches(const Runtime& runtime, std::size_t dimension) const noexcept {
    return impl_->runtime.get() == &runtime && (!impl_->dim || impl_->dim == dimension);
}

bool NoJumpFlow::useful() const noexcept { return impl_->useful; }
bool NoJumpFlow::checks_hamiltonian() const noexcept {
    return bool(impl_->generator) || (!impl_->factors.empty() && std::all_of(
        impl_->factors.begin(), impl_->factors.end(), [](const Impl::Factor& value) { return bool(value.flow->generator); }));
}
double NoJumpFlow::fastest() const noexcept { return impl_->fastest; }

Array NoJumpFlow::propagate(const Array& state, const Options& options) const {
    auto& rt = *impl_->runtime;
    std::lock_guard lock(rt.mutex);
    StorageUpdate storage{*this};
    if (!state.storage || state.rows != impl_->dim)
        throw std::invalid_argument("no-jump state and flow dimensions disagree");
    Clock clock(options, rt);
    const auto weight = [&](const Array& x) { return rt.dot(x, x).real(); };
    return impl_->wait(state, false, 0, clock, weight(state), -1, weight).state;
}

Integrator::Result NoJumpFlow::wait(const Array& state, bool mixed, double elapsed, Clock clock,
                                   double initial_weight, double threshold,
                                   const SurvivalWeight& weight) const {
    StorageUpdate storage{*this};
    return impl_->wait(state, mixed, elapsed, clock, initial_weight, threshold, weight);
}

} // namespace hb
