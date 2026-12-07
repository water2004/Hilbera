#include "linear_flow.hpp"
#include "dynamics/dynamics.hpp"
#include "operators/density_ops.hpp"
#include "exponential.hpp"
#include "sparse_exponential.hpp"
#include "spectral.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>

namespace hb {
using runtime_ops::check_finite;
using runtime_ops::copy_to;
using runtime_ops::identity;

namespace {
constexpr std::size_t cache_limit = 12;
bool finite(Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

constexpr double quarter_pi = 0.78539816339744830962;

Complex phase(double frequency, double time) {
    const double angle = frequency * time;
    if (!std::isfinite(angle))
        throw std::runtime_error("nonfinite Fourier phase");
    return {std::cos(angle), std::sin(angle)};
}

} // namespace

struct LinearFlow::Impl {
    struct Endpoint {
        double duration;
        Array base;
        std::vector<Array> transfer;
        double spectral_error = 0;
    };

    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0, cache_capacity = cache_limit;
    double fastest = 0, period;
    Array base;
    std::vector<Complex> diagonal;
    std::vector<double> frequencies, carriers;
    std::vector<Array> modes;
    Indices source, target, transfer_index;
    std::vector<Array> feed_blocks;
    std::vector<Endpoint> cache;
    std::optional<SpectralAmplitude> amplitude_spectrum;

    Impl(std::shared_ptr<Runtime> rt, const std::vector<std::pair<double, Array>>& input, double p)
        : runtime(std::move(rt)), period(p) {
        if (!runtime || !(period > 0))
            throw std::invalid_argument("linear flow requires a runtime and a positive period or infinity");
        std::map<double, Array> merged;
        for (const auto& [frequency, value] : input) {
            if (!std::isfinite(frequency) || !value.storage || !value.rows || value.rows != value.cols ||
                (dim && dim != value.rows))
                throw std::invalid_argument("Fourier modes must have finite frequencies and matching square matrices");
            dim = value.rows;
            const auto existing = merged.find(frequency);
            if (existing == merged.end())
                merged.emplace(frequency, runtime->copy(value));
            else
                runtime->linear(existing->second, {existing->second, value}, {1, 1});
        }
        for (auto& [frequency, value] : merged) {
            const double magnitude = runtime->max_abs(value);
            if (!std::isfinite(magnitude))
                throw std::invalid_argument("Fourier mode matrices must be finite");
            if (magnitude == 0)
                continue;
            if (frequency == 0) {
                base = std::move(value);
            } else {
                modes.push_back(std::move(value));
                frequencies.push_back(frequency);
                fastest = std::max(fastest, std::abs(frequency));
            }
        }
        constexpr std::size_t byte_limit = 8 * 1024 * 1024;
        if (dim && dim <= exponential_limit) {
            auto drift = base.storage ? runtime->download(base) : std::vector<Complex>(dim * dim);
            bool diagonal_base = true;
            for (std::size_t col = 0; col < dim; ++col)
                for (std::size_t row = 0; row < dim; ++row)
                    diagonal_base = diagonal_base && (row == col || drift[row + col * dim] == Complex{});
            if (diagonal_base && base.storage) {
                for (std::size_t i = 0; i < dim; ++i)
                    diagonal.push_back(drift[i + i * dim]);
            }
            if (!modes.empty() && modes.size() <= byte_limit / (dim * dim * sizeof(Complex))) {
                prepare_feed(drift);
                const std::size_t entry = dim * dim + source.size * target.size * feed_blocks.size();
                cache_capacity = std::min(cache_limit, byte_limit / (entry * sizeof(Complex)));
            }
        }
    }

    void prepare_feed(const std::vector<Complex>& drift) {
        auto& rt = *runtime;
        std::vector<std::vector<Complex>> harmonic;
        std::vector<bool> src(dim), dst(dim);
        for (const auto& mode : modes) {
            harmonic.push_back(rt.download(mode));
            for (std::size_t col = 0; col < dim; ++col) {
                for (std::size_t row = 0; row < dim; ++row) {
                    if (harmonic.back()[row + col * dim] != Complex{}) {
                        dst[row] = true;
                        src[col] = true;
                    }
                }
            }
        }
        // Harmonic outputs close forward under the base, inputs close backward.
        // They must stay disjoint, otherwise a harmonic can feed another harmonic.
        bool changed;
        do {
            changed = false;
            for (std::size_t col = 0; col < dim; ++col) {
                for (std::size_t row = 0; row < dim; ++row) {
                    if (drift[row + col * dim] == Complex{})
                        continue;
                    if (dst[col] && !dst[row]) {
                        dst[row] = true;
                        changed = true;
                    }
                    if (src[row] && !src[col]) {
                        src[col] = true;
                        changed = true;
                    }
                }
            }
        } while (changed);

        std::vector<Index> inputs, outputs;
        for (std::size_t i = 0; i < dim; ++i) {
            if (src[i] && dst[i])
                return;
            if (src[i])
                inputs.push_back(i);
            if (dst[i])
                outputs.push_back(i);
        }
        const std::size_t split = outputs.size(), n = split + inputs.size();
        std::vector<Complex> block(n * n);
        for (std::size_t j = 0; j < split; ++j)
            for (std::size_t i = 0; i < split; ++i)
                block[i + j * n] = drift[outputs[i] + outputs[j] * dim];
        for (std::size_t j = split; j < n; ++j)
            for (std::size_t i = split; i < n; ++i)
                block[i + j * n] = drift[inputs[i - split] + inputs[j - split] * dim];
        std::vector<Array> prepared;
        std::vector<double> centers;
        for (std::size_t k = 0; k < harmonic.size(); ++k) {
            for (std::size_t j = split; j < n; ++j)
                for (std::size_t i = 0; i < split; ++i)
                    block[i + j * n] = harmonic[k][outputs[i] + inputs[j - split] * dim];

            // Remove a common imaginary scalar in double precision before
            // casting the block. A resonant, fast carrier need not be squared.
            std::vector<long double> imag(n);
            for (std::size_t i = 0; i < n; ++i)
                imag[i] = static_cast<long double>(block[i + i * n].imag()) + (i >= split ? frequencies[k] : 0);
            const auto extrema = std::minmax_element(imag.begin(), imag.end());
            const double center = static_cast<double>(*extrema.first / 2 + *extrema.second / 2);
            auto centered = block;
            for (std::size_t i = 0; i < n; ++i) {
                const double value = static_cast<double>(imag[i] - center);
                if (!std::isfinite(value) || (rt.fp32 && std::abs(value) > std::numeric_limits<float>::max()))
                    return;
                centered[i + i * n].imag(value);
            }
            prepared.push_back(rt.upload(n, n, centered.data()));
            centers.push_back(center);
        }
        set_feed_indices(inputs, outputs);
        feed_blocks = std::move(prepared);
        carriers = std::move(centers);
    }

    void set_feed_indices(const std::vector<Index>& inputs, const std::vector<Index>& outputs) {
        auto& rt = *runtime;
        const auto n = inputs.size() + outputs.size();
        std::vector<Index> transfer;
        transfer.reserve(inputs.size() * outputs.size());
        for (std::size_t j = outputs.size(); j < n; ++j)
            for (std::size_t i = 0; i < outputs.size(); ++i)
                transfer.push_back(static_cast<Index>(i + j * n));
        source = rt.indices(inputs);
        target = rt.indices(outputs);
        transfer_index = rt.indices(transfer);
    }

    Endpoint endpoint(double duration, bool retain = true, double spectral_budget = 0) {
        for (std::size_t i = 0; i < cache.size(); ++i) {
            if (cache[i].duration == duration && cache[i].spectral_error <= spectral_budget) {
                auto result = cache[i];
                std::rotate(cache.begin() + i, cache.begin() + i + 1, cache.end());
                return result;
            }
        }
        auto& rt = *runtime;
        Endpoint result{duration, {}, {}};
        if (!diagonal.empty()) {
            std::vector<Complex> factors(dim * dim);
            for (std::size_t i = 0; i < dim; ++i)
                factors[i + i * dim] = std::exp(diagonal[i] * duration);
            result.base = rt.upload(dim, dim, factors.data());
            check_finite(rt, result.base);
        } else if (base.storage) {
            const double defect = amplitude_spectrum ? amplitude_spectrum->error_bound(duration)
                                                      : std::numeric_limits<double>::infinity();
            if (defect <= spectral_budget) {
                result.base = amplitude_spectrum->matrix(rt, duration);
                result.spectral_error = defect;
            } else {
                result.base = exponential(rt, base, duration);
            }
        }
        if (!feed_blocks.empty()) {
            // The off-diagonal block of this exponential is the convolution
            // with the harmonic drive, including at shifted spectral coincidences.
            for (std::size_t i = 0; i < feed_blocks.size(); ++i) {
                auto transfer = rt.empty(target.size, source.size);
                rt.gather(transfer, exponential(rt, feed_blocks[i], duration), transfer_index, false);
                rt.linear(transfer, {transfer}, {phase(carriers[i], duration)});
                result.transfer.push_back(std::move(transfer));
            }
        }
        if (retain && cache_capacity) {
            if (cache.size() == cache_capacity)
                cache.erase(cache.begin());
            cache.push_back(result);
        }
        return result;
    }

    Array exact(const Array& state, double start, double duration, bool retain = true) {
        auto& rt = *runtime;
        const auto propagator = endpoint(duration, retain);
        auto out = rt.empty(state.rows, state.cols);
        if (propagator.base.storage)
            rt.gemm(out, propagator.base, state, false, false, 1, 0);
        else
            copy_to(rt, out, state);
        if (!propagator.transfer.empty()) {
            auto inputs = rt.empty(source.size, state.cols);
            auto correction = rt.empty(target.size, state.cols);
            for (std::size_t col = 0; col < state.cols; ++col) {
                auto column = inputs.view(source.size, 1, col * source.size);
                rt.gather(column, state.view(dim, 1, col * dim), source, false);
            }
            for (std::size_t i = 0; i < propagator.transfer.size(); ++i) {
                rt.gemm(correction, propagator.transfer[i], inputs, false, false,
                        phase(frequencies[i], start), i ? 1 : 0);
            }
            for (std::size_t col = 0; col < state.cols; ++col) {
                auto column = correction.view(target.size, 1, col * target.size);
                auto output = out.view(dim, 1, col * dim);
                rt.gather(column, output, target, true);
                rt.scatter(output, column, target);
            }
        }
        return out;
    }

    Array adaptive(const Array& state, Clock clock, const std::vector<Complex>& anchors = {}) {
        auto& rt = *runtime;
        if (clock.duration == 0)
            return rt.copy(state);
        if (fastest) {
            // Avoid sampling the same phase on every stage of an oversized trial step.
            clock.max_step = std::min(clock.max_step, quarter_pi / fastest);
        }
        auto matrix = rt.empty(dim, dim);
        std::vector<Array> arrays = modes;
        if (base.storage)
            arrays.push_back(base);
        std::vector<Complex> weights(arrays.size(), 1);
        double previous = std::numeric_limits<double>::quiet_NaN();
        const auto action = [&](Array& out, const Array& in, double time) {
            if (time != previous) {
                for (std::size_t i = 0; i < frequencies.size(); ++i) {
                    weights[i] = phase(frequencies[i], time);
                    if (!anchors.empty())
                        weights[i] *= anchors[i];
                }
                rt.linear(matrix, arrays, weights);
                previous = time;
            }
            rt.gemm(out, matrix, in, false, false, 1, 0);
        };
        Integrator integrator(rt, state);
        auto result = integrator.run(state, 0, clock, action, [](const Array&) { return 0.0; }).state;
        check_finite(rt, result);
        return result;
    }

    Array powered(Array power, std::uint64_t cycles, const Array& state) {
        auto& rt = *runtime;
        if (cycles > 1)
            power = rt.copy(power);
        auto out = rt.copy(state), work = rt.empty(state.rows, state.cols);
        auto square = rt.empty(dim, dim);
        while (cycles) {
            if (cycles & 1) {
                rt.gemm(work, power, out, false, false, 1, 0);
                std::swap(work, out);
            }
            cycles >>= 1;
            if (cycles) {
                rt.gemm(square, power, power, false, false, 1, 0);
                std::swap(power, square);
            }
        }
        return out;
    }

    Array periodic(const Array& state, const Clock& clock) {
        const double count = std::floor(clock.duration / period);
        if (!std::isfinite(period) || count < 4 || count > 1e9 || dim > 32)
            return {};
        const double tail = std::fma(-count, period, clock.duration);
        if (tail < 0 || tail >= period)
            return {};
        auto& rt = *runtime;
        std::vector<Complex> anchors;
        for (const auto frequency : frequencies) {
            if (count * std::abs(phase(frequency, period) - Complex(1)) > clock.rtol * 0.05)
                return {};
            anchors.push_back(phase(frequency, clock.start));
        }
        const auto id = identity(rt, dim);
        const auto endpoint = [&](double tightness) {
            const double rtol = clock.rtol * tightness / count;
            const double atol = std::max(std::numeric_limits<double>::min(), clock.atol * tightness / count);
            const Clock cycle({0, period, rtol, atol, clock.max_step}, rt);
            auto repeated = powered(adaptive(id, cycle, anchors), static_cast<std::uint64_t>(count), state);
            return adaptive(repeated, Clock({0, tail, rtol, atol, clock.max_step}, rt), anchors);
        };
        if (clock.rtol * 0.5 / count < 8 * epsilon(rt))
            return {};
        // Compare two tolerances after powering and applying the tail so the
        // check includes amplification by nonnormal or unstable period maps.
        try {
            auto coarse = endpoint(0.5), fine = endpoint(0.0625);
            auto delta = rt.empty(state.rows, state.cols);
            rt.linear(delta, {coarse, fine}, {1, -1});
            if (rt.error(coarse, fine, delta, clock.rtol, clock.atol) <= 0.25)
                return fine;
        } catch (const std::runtime_error&) {
            // A failure of the optional acceleration is not a failure of the flow.
        }
        return {};
    }
};

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes, double period) {
    if (!runtime)
        throw std::invalid_argument("linear flow requires a runtime");
    std::lock_guard lock(runtime->mutex);
    impl_ = std::make_unique<Impl>(runtime, modes, period);
}

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, Array base,
                       std::vector<std::tuple<double, double, Array>> feed,
                       std::vector<Index> source, std::vector<Index> target) {
    if (!runtime || !base.storage || !base.rows || base.rows != base.cols ||
        source.empty() || target.empty() || feed.empty())
        throw std::invalid_argument("feed-forward flow requires a square base and nonempty feed blocks");
    std::vector<bool> used(base.rows);
    for (const auto* set : {&source, &target}) {
        for (auto i : *set) {
            if (i < 0 || static_cast<std::size_t>(i) >= base.rows || used[i])
                throw std::invalid_argument("feed coordinates must be disjoint and within the base");
            used[i] = true;
        }
    }
    std::lock_guard lock(runtime->mutex);
    const std::vector<std::pair<double, Array>> empty;
    impl_ = std::make_unique<Impl>(runtime, empty, std::numeric_limits<double>::infinity());
    auto& impl = *impl_;
    impl.dim = base.rows;
    impl.base = std::move(base);
    impl.cache_capacity = 1;
    const auto n = source.size() + target.size();
    for (auto& [frequency, center, block] : feed) {
        if (!std::isfinite(frequency) || !std::isfinite(center) || !block.storage ||
            block.rows != n || block.cols != n)
            throw std::invalid_argument("invalid augmented feed block");
        impl.frequencies.push_back(frequency);
        impl.carriers.push_back(center);
        impl.feed_blocks.push_back(std::move(block));
    }
    impl.set_feed_indices(source, target);
}

LinearFlow::~LinearFlow() = default;

std::optional<Array> LinearFlow::matrix(const Options& options) const {
    auto& impl = *impl_;
    if (impl.feed_blocks.empty())
        return std::nullopt;
    auto& rt = *impl.runtime;
    const Clock clock(options, rt);
    std::lock_guard lock(rt.mutex);
    auto basis = identity(rt, impl.dim);
    return clock.duration ? impl.exact(basis, clock.start, clock.duration) : basis;
}

Array LinearFlow::apply(const Array& state, const Options& options) const {
    auto& impl = *impl_;
    auto& rt = *impl.runtime;
    const Clock clock(options, rt);
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("linear flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || (!impl.base.storage && impl.modes.empty()))
        return rt.copy(state);
    Array out;
    if (!impl.feed_blocks.empty() || (impl.modes.empty() && impl.dim <= exponential_limit)) {
        out = impl.exact(state, clock.start, clock.duration);
    } else if (impl.modes.empty()) {
        const auto apply = [&](Array& target, const Array& in, double scale) {
            rt.gemm(target, impl.base, in, false, false, scale, 0);
        };
        out = taylor_action(rt, state, impl.dim * rt.max_abs(impl.base), clock.duration, apply);
        if (!out.storage)
            out = impl.exact(state, clock.start, clock.duration);
    } else {
        out = impl.periodic(state, clock);
    }
    if (!out.storage)
        out = impl.adaptive(state, clock);
    check_finite(rt, out);
    return out;
}

struct SparseFlow::Impl {
    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0;
    double fastest = 0;
    std::vector<std::pair<double, SparseArray>> modes;

    Impl(std::shared_ptr<Runtime> rt, std::vector<std::pair<double, SparseArray>> input)
        : runtime(std::move(rt)) {
        if (!runtime)
            throw std::invalid_argument("sparse flow requires a runtime");
        modes.reserve(input.size());
        for (auto& [frequency, matrix] : input) {
            if (!std::isfinite(frequency) ||
                !(matrix.rows && matrix.rows == matrix.cols) || (dim && dim != matrix.rows) ||
                (matrix.entries && !matrix.storage))
                throw std::invalid_argument("sparse modes require finite frequencies and square CSR matrices");
            dim = matrix.rows;
            if (!matrix.entries)
                continue;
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

SparseFlow::SparseFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, SparseArray>> modes)
    : impl_(std::make_unique<Impl>(std::move(runtime), std::move(modes))) {}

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
        const auto action = [&](Array& out, const Array& in) {
            impl.action(out, in, 0, 1);
        };
        result = detail::sparse_exponential_action(rt, state, clock.duration, clock.rtol,
                                                   clock.atol, action);
    } else {
        clock.max_step = std::min(clock.max_step, quarter_pi / impl.fastest);
        const auto action = [&](Array& out, const Array& in, double time) {
            impl.action(out, in, time, 1);
        };
        Integrator integrator(rt, state);
        result = integrator.run(state, 0, clock, action, [](const Array&) { return 0.0; }).state;
    }
    check_finite(rt, result);
    return result;
}

struct NoJumpFlow::Impl {
    struct Factor {
        std::unique_ptr<Impl> flow;
        Indices gather, restore;
    };

    struct Block {
        std::unique_ptr<LinearFlow::Impl> flow;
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
            factors.push_back({std::make_unique<Impl>(runtime, n, std::move(values)), gather, restore});
        }
        useful = true;
    }

    Impl(std::shared_ptr<Runtime> rt, std::size_t n, std::vector<Complex> constant)
        : runtime(std::move(rt)), dim(n), period(std::numeric_limits<double>::infinity()) {
        std::map<double, std::vector<Complex>> host;
        host.emplace(0, std::move(constant));
        prepare_blocks(host, dim);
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
        prepare_blocks(host, exponential_limit);
    }

    void prepare_blocks(const std::map<double, std::vector<Complex>>& host, std::size_t block_limit) {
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
                    if (!finite(value))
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
            if (n > block_limit)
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
            block.flow = std::make_unique<LinearFlow::Impl>(runtime, local, period);
            block.positions = r.indices(positions);
            block.id = identity(r, n);
            block.exact = block.flow->modes.empty() || !block.flow->feed_blocks.empty();
            if (!r.fp32 && block.flow->modes.empty() && block.flow->base.storage)
                block.flow->amplitude_spectrum.emplace(r, block.flow->base);
            if (!block.exact) {
                block.offset = compact_size;
                compact_size += n * n;
                driven_fastest = std::max(driven_fastest, block.flow->fastest);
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
                } else if (block.flow->modes.empty()) {
                    auto base = block.flow->endpoint(duration, retain, spectral_budget).base;
                    if (base.storage)
                        transition = std::move(base);
                } else {
                    transition = block.flow->exact(block.id, start, duration, retain);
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

    const PeriodMap& period_map(double start, const Clock& clock, std::uint64_t count) {
        for (const auto& memo : period_cache) {
            if (memo.start == start && memo.count == count && memo.rtol == clock.rtol && memo.atol == clock.atol &&
                memo.max_step == clock.max_step)
                return memo;
        }
        PeriodMap maps{start, clock.rtol, clock.atol, clock.max_step, count, {}};
        for (auto& block : blocks) {
            if (block.exact)
                continue;
            std::vector<Complex> anchors;
            for (double w : block.flow->frequencies)
                anchors.push_back(phase(w, start));
            const auto solve = [&](double factor) {
                const double rtol = clock.rtol * factor / count;
                const double atol = std::max(std::numeric_limits<double>::min(), clock.atol * factor / count);
                return block.flow->adaptive(block.id, Clock({0, period, rtol, atol, clock.max_step}, *runtime), anchors);
            };
            maps.blocks.emplace_back(solve(0.5), solve(0.0625));
        }
        if (period_cache.size() == 4)
            period_cache.erase(period_cache.begin());
        period_cache.push_back(std::move(maps));
        return period_cache.back();
    }

    template<class Weight>
    std::pair<double, Array> periodic_prefix(Workspace& work, const Array& state, const Clock& clock,
                                            double elapsed, double threshold, Weight weight) {
        // Reuse the same monodromy for repeated preparations at the initial phase.
        // After a jump the phase is generally different, so let the localizer run.
        const double whole = std::floor(clock.duration / period);
        if (elapsed != 0 || whole < 4 || whole > 1e9)
            return {};
        const auto count = static_cast<std::uint64_t>(whole);
        std::uint64_t budget = 1;
        while (budget < count)
            budget *= 2;
        if (clock.rtol * 0.5 / budget < 8 * epsilon(*runtime))
            return {};
        for (const auto& block : blocks) {
            if (!block.exact) {
                for (double w : block.flow->frequencies) {
                    const double at_end = clock.start + whole * period;
                    if (!std::isfinite(w * period) || !std::isfinite(w * at_end) ||
                        whole * std::abs(phase(w, period) - Complex(1)) > clock.rtol * 0.05 ||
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
                    auto matrix = block.flow->powered(refined ? pair.second : pair.first, n, block.id);
                    auto into = frames.view(block.id.rows, block.id.cols, block.offset);
                    copy_to(rt, into, matrix);
                }
                work.apply(out, state, frames, clock.start, double(n) * period, true);
            };
            std::uint64_t lo = 0;
            Array last;
            const double margin = 64 * epsilon(rt) * weight(state);
            // Only skip whole periods with both an endpoint error check and
            // survival above threshold. Refine the reusable period rather than
            // abandoning it when a superposition exposes a larger error.
            while (clock.rtol * 0.5 / budget > 8 * epsilon(rt)) {
                const auto& memo = period_map(clock.start, clock, budget);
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

    template<class Weight>
    Integrator::Result wait(const Array& state, bool mixed, double elapsed, Clock clock,
                            double initial_weight, double threshold, Weight weight) {
        auto& rt = *runtime;
        // Leave room for norm evaluation and, for density input, both sides
        // of the amplitude action. Tensor factors share the same budget.
        const double spectral_budget = clock.rtol / (mixed ? 32 : 16);
        if (!factors.empty()) {
            auto out = rt.empty(state.rows, state.cols);
            std::array<Array, 2> work;
            for (std::size_t i = 0; i < std::min(factors.size() - 1, work.size()); ++i)
                work[i] = rt.empty(state.rows, state.cols);
            std::vector<Workspace> local;
            local.reserve(factors.size());
            for (auto& factor : factors)
                local.emplace_back(*factor.flow, false, spectral_budget / factors.size());
            OperatorAction::Scratch scratch;
            const auto product = [&](Array& target, double duration, bool retain) {
                const Array* input = &state;
                for (std::size_t i = 0; i < factors.size(); ++i) {
                    auto& factor = factors[i];
                    auto& output = i + 1 == factors.size() ? target : work[i % work.size()];
                    const auto& exponential = local[i].propagator({}, 0, duration, retain);
                    const OperatorAction lift(OperatorAction(exponential), dim / exponential.rows,
                                              factor.gather, factor.restore);
                    lift.apply(rt, output, *input, false, scratch);
                    input = &output;
                }
            };
            // One norm and one threshold on the whole ket; jumps are not factorized.
            return exact_wait(rt, out, elapsed, clock, initial_weight, threshold, product, weight);
        }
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
                    const auto& frequencies = block.flow->frequencies;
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
        Workspace workspace(*this, mixed, spectral_budget);
        auto out = rt.empty(state.rows, state.cols);
        if (!compact_size) {
            const auto exact = [&](Array& target, double duration, bool retain) {
                workspace.apply(target, state, {}, clock.start + elapsed, duration, retain);
            };
            auto result = exact_wait(rt, out, elapsed, clock, initial_weight, threshold, exact, weight);
            result.event = result.event || known_jump;
            return result;
        }

        if (threshold >= 0) {
            // Survival errors are converted to time errors, which can affect
            // relative phases between fast exact blocks and driven blocks.
            clock.rtol = std::max(8 * epsilon(rt), clock.rtol * 0.125);
            clock.atol = std::max(std::numeric_limits<double>::min(), clock.atol * 0.125);
        }

        auto [prefix, advanced] = periodic_prefix(workspace, state, clock, elapsed, threshold, weight);
        const double begin = elapsed + prefix;
        const Array& input = advanced.storage ? advanced : state;
        if (begin >= clock.duration)
            return {input, clock.duration, known_jump};

        struct Driven {
            const Block& block;
            Array matrix;
            std::vector<Array> terms;
            std::vector<Complex> coefficients;
        };
        std::vector<Driven> driven;
        for (const auto& block : blocks) {
            if (block.exact)
                continue;
            auto terms = block.flow->modes;
            if (block.flow->base.storage)
                terms.push_back(block.flow->base);
            driven.push_back({block, rt.empty(block.id.rows, block.id.cols), terms,
                              std::vector<Complex>(terms.size(), 1)});
        }
        double previous = std::numeric_limits<double>::quiet_NaN();
        const auto rhs = [&](Array& slope, const Array& frames, double time) {
            for (auto& active : driven) {
                const auto& block = active.block;
                if (time != previous) {
                    for (std::size_t i = 0; i < block.flow->frequencies.size(); ++i)
                        active.coefficients[i] = phase(block.flow->frequencies[i], time);
                    rt.linear(active.matrix, active.terms, active.coefficients);
                }
                const auto n = block.id.rows;
                auto target = slope.view(n, n, block.offset);
                rt.gemm(target, active.matrix, frames.view(n, n, block.offset), false, false, 1, 0);
            }
            previous = time;
        };
        const auto reconstruct = [&](const Array& frames, double time, bool retain) {
            workspace.apply(out, input, frames, clock.start + begin, time - begin, retain);
        };
        auto local = clock;
        local.max_step = std::min(clock.max_step, quarter_pi / driven_fastest);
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
    : impl_(std::make_unique<Impl>(std::move(runtime), modes, period)) {}

NoJumpFlow::NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension,
                      std::vector<LocalDrift> factors)
    : impl_(std::make_unique<Impl>(std::move(runtime), dimension, std::move(factors))) {}

NoJumpFlow::~NoJumpFlow() = default;

bool NoJumpFlow::fits(std::size_t dimension, std::size_t modes) noexcept {
    constexpr std::size_t entry_limit = 512 * 1024;
    return dimension && dimension <= 192 && modes <= entry_limit / (dimension * dimension);
}

bool NoJumpFlow::matches(const Runtime& runtime, std::size_t dimension) const noexcept {
    return impl_->runtime.get() == &runtime && (!impl_->dim || impl_->dim == dimension);
}

bool NoJumpFlow::useful(bool mixed) const noexcept { return impl_->useful && (!mixed || impl_->factors.empty()); }
double NoJumpFlow::fastest() const noexcept { return impl_->fastest; }

Integrator::Result NoJumpFlow::wait(const Array& state, bool mixed, double elapsed, Clock clock,
                                   double initial_weight, double threshold,
                                   const std::function<double(const Array&)>& weight) const {
    return impl_->wait(state, mixed, elapsed, clock, initial_weight, threshold, weight);
}

} // namespace hb
