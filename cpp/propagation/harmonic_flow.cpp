#include "harmonic_flow.hpp"
#include "exponential.hpp"
#include "integration.hpp"
#include "periodic.hpp"

#include <map>

namespace hb {

using runtime_ops::check_finite;
using runtime_ops::copy_to;

HarmonicFlow::HarmonicFlow(Runtime& rt, const std::vector<std::pair<double, Array>>& input, double p)
    : runtime(rt), period(p) {
    if (!(period > 0))
        throw std::invalid_argument("linear flow requires a runtime and a positive period or infinity");
    std::map<double, Array> merged;
    for (const auto& [frequency, value] : input) {
        if (!std::isfinite(frequency) || !value.storage || !value.rows || value.rows != value.cols ||
            (dim && dim != value.rows))
            throw std::invalid_argument("Fourier modes must have finite frequencies and matching square matrices");
        dim = value.rows;
        const auto existing = merged.find(frequency);
        if (existing == merged.end())
            merged.emplace(frequency, runtime.copy(value));
        else
            runtime.linear(existing->second, {existing->second, value}, {1, 1});
    }
    for (auto& [frequency, value] : merged) {
        const double magnitude = runtime.max_abs(value);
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
    if (fits_dense_exponential(runtime, dim, modes.size() + 2)) {
        auto drift = base.storage ? runtime.download(base) : std::vector<Complex>(dim * dim);
        bool diagonal_base = true;
        for (std::size_t col = 0; col < dim; ++col)
            for (std::size_t row = 0; row < dim; ++row)
                diagonal_base = diagonal_base && (row == col || drift[row + col * dim] == Complex{});
        if (diagonal_base && base.storage) {
            std::vector<Complex> rates(dim);
            for (std::size_t i = 0; i < dim; ++i)
                rates[i] = drift[i + i * dim];
            diagonal = runtime.upload(dim, 1, rates.data());
        }
        if (!modes.empty() && modes.size() <= byte_limit / (dim * dim * sizeof(Complex)))
            prepare_feed(drift);
    }
    if (dim) {
        const auto entries = dim * dim + source.size * target.size * feed_blocks.size();
        const auto numbers = byte_limit / (rt.fp32 ? sizeof(std::complex<float>) : sizeof(Complex));
        cache_capacity = std::min(endpoint_limit, numbers / entries);
    }
    account_prepared_storage();
}

HarmonicFlow::HarmonicFlow(Runtime& rt, Array drift, std::vector<std::tuple<double, double, Array>> feed,
                           const std::vector<Index>& inputs, const std::vector<Index>& outputs)
    : runtime(rt), dim(drift.rows), cache_capacity(1), period(std::numeric_limits<double>::infinity()),
      base(std::move(drift)) {
    if (!base.storage || !dim || dim != base.cols || inputs.empty() || outputs.empty() || feed.empty())
        throw std::invalid_argument("feed-forward flow requires a square base and nonempty feed blocks");
    std::vector<bool> used(dim);
    for (const auto* set : {&inputs, &outputs}) {
        for (auto i : *set) {
            if (i < 0 || static_cast<std::size_t>(i) >= dim || used[i])
                throw std::invalid_argument("feed coordinates must be disjoint and within the base");
            used[i] = true;
        }
    }
    const auto n = inputs.size() + outputs.size();
    for (auto& [frequency, center, block] : feed) {
        if (!std::isfinite(frequency) || !std::isfinite(center) || !block.storage ||
            block.rows != n || block.cols != n)
            throw std::invalid_argument("invalid augmented feed block");
        frequencies.push_back(frequency);
        carriers.push_back(center);
        feed_blocks.push_back(std::move(block));
    }
    set_feed_indices(inputs, outputs);
    constexpr std::size_t byte_limit = 8 * 1024 * 1024;
    const auto entries = dim * dim + source.size * target.size * feed_blocks.size();
    const auto numbers = byte_limit / (rt.fp32 ? sizeof(std::complex<float>) : sizeof(Complex));
    cache_capacity = entries <= numbers ? 1 : 0;
    account_prepared_storage();
}

void HarmonicFlow::account_prepared_storage() {
    std::size_t values=base.size()+diagonal.size();
    for(const auto& mode:modes)values+=mode.size();
    for(const auto& block:feed_blocks)values+=block.size();
    prepared_bytes_=sizeof(*this)+values*(runtime.fp32?8:16)
        +(source.size+target.size+transfer_index.size)*sizeof(Index)
        +(frequencies.capacity()+carriers.capacity())*sizeof(double)
        +(modes.capacity()+feed_blocks.capacity())*sizeof(Array);
}
std::size_t HarmonicFlow::endpoint_bytes(const Endpoint& endpoint) const {
    std::size_t values=endpoint.base.size();
    for(const auto& transfer:endpoint.transfer)values+=transfer.size();
    return values*(runtime.fp32?8:16)+endpoint.transfer.capacity()*sizeof(Array);
}
std::size_t HarmonicFlow::storage_bytes() const {
    return prepared_bytes_+cached_bytes_+cache.capacity()*sizeof(Endpoint)
        +(amplitude_spectrum?amplitude_spectrum->storage_bytes():0)
        +(cycle_pair?(cycle_pair->coarse.size()+cycle_pair->fine.size())*(runtime.fp32?8:16):0);
}

void HarmonicFlow::prepare_feed(const std::vector<Complex>& drift) {
    auto& rt = runtime;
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

void HarmonicFlow::set_feed_indices(const std::vector<Index>& inputs, const std::vector<Index>& outputs) {
    auto& rt = runtime;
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

void HarmonicFlow::allow_contractive_spectrum() {
    allow_spectrum = !runtime.fp32 && modes.empty() && base.storage;
}

HarmonicFlow::Endpoint HarmonicFlow::endpoint(double duration, bool retain, double spectral_budget) {
    const auto existing = std::find_if(cache.begin(), cache.end(),
        [duration](const Endpoint& entry) { return entry.duration == duration; });
    if (existing != cache.end() && existing->spectral_error <= spectral_budget) {
        auto result = *existing;
        std::rotate(existing, existing + 1, cache.end());
        return result;
    }
    auto& rt = runtime;
    Endpoint result{duration, {}, {}};
    if (diagonal.storage) {
        auto id = runtime_ops::identity(rt, dim);
        result.base = rt.empty(dim, dim);
        rt.diagonal_exp(result.base, diagonal, id, duration);
        check_finite(rt, result.base);
    } else if (base.storage) {
        // A fixed-duration cache hit needs no eigensystem. Prepare it only
        // when a second uncached endpoint can use the same eigenvectors.
        if (allow_spectrum && evaluated_duration && spectral_budget > 0 && !amplitude_spectrum)
            amplitude_spectrum.emplace(runtime, base);
        evaluated_duration = true;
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
        // A stricter result also satisfies every request that used its
        // predecessor. Keep one phase-free matrix per duration.
        if (existing != cache.end()) {
            cached_bytes_-=endpoint_bytes(*existing);
            cache.erase(existing);
        } else if (cache.size() == cache_capacity) {
            cached_bytes_-=endpoint_bytes(cache.front());
            cache.erase(cache.begin());
        }
        cache.push_back(result);
        cached_bytes_+=endpoint_bytes(cache.back());
    }
    return result;
}

Array HarmonicFlow::exact(const Array& state, double start, double duration, bool retain) {
    auto& rt = runtime;
    const auto propagator = endpoint(duration, retain, 0);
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

Array HarmonicFlow::exact_matrix(const Array& basis, double start, double duration, bool retain,
                                double spectral_budget) {
    if (has_feed())
        return exact(basis, start, duration, retain);
    auto propagator = endpoint(duration, retain, spectral_budget).base;
    return propagator.storage ? propagator : basis;
}

HarmonicFlow::Action::Action(const HarmonicFlow& flow, const std::vector<Complex>& anchors)
    : flow_(flow), matrix_(flow.runtime.empty(flow.dim, flow.dim)), terms_(flow.modes), anchors_(anchors),
      previous_(std::numeric_limits<double>::quiet_NaN()) {
    if (flow.base.storage)
        terms_.push_back(flow.base);
    weights_.resize(terms_.size(), 1);
}

void HarmonicFlow::Action::operator()(Array& out, const Array& in, double time) {
    auto& rt = flow_.runtime;
    if (time != previous_) {
        for (std::size_t i = 0; i < flow_.frequencies.size(); ++i) {
            weights_[i] = phase(flow_.frequencies[i], time);
            if (!anchors_.empty())
                weights_[i] *= anchors_[i];
        }
        rt.linear(matrix_, terms_, weights_);
        previous_ = time;
    }
    rt.gemm(out, matrix_, in, false, false, 1, 0);
}

Array HarmonicFlow::adaptive(const Array& state, Clock clock, const std::vector<Complex>& anchors) {
    auto& rt = runtime;
    if (clock.duration == 0)
        return rt.copy(state);
    if (fastest)
        clock.max_step = std::min(clock.max_step, harmonic_step_phase / fastest);
    Action action(*this, anchors);
    Integrator integrator(rt, state);
    auto result = integrator.run(state, 0, clock, std::ref(action), [](const Array&) { return 0.0; }).state;
    check_finite(rt, result);
    return result;
}

Array HarmonicFlow::advance(const Array& state, const Clock& clock) {
    if (has_feed())
        return exact(state, clock.start, clock.duration);
    if (modes.empty()) {
        if (diagonal.storage) {
            auto out = runtime.empty(state.rows, state.cols);
            runtime.diagonal_exp(out, diagonal, state, clock.duration);
            return out;
        }
        for (const auto& entry : cache)
            if (entry.duration == clock.duration && entry.spectral_error == 0)
                return exact(state, clock.start, clock.duration);
        // Many right-hand sides amortize a square exponential; the ordinary
        // action can work directly on its columns.
        if (fits_dense_exponential(runtime, dim) &&
            (state.cols >= dim || constant_durations.repeated(clock.duration)))
            return exact(state, clock.start, clock.duration);
        const auto apply = [&](Array& target, const Array& in, double scale) {
            runtime.gemm(target, base, in, false, false, scale, 0);
        };
        return exponential_action(runtime, state, runtime.one_norm(base), clock.duration,
                                  apply, clock.rtol, clock.atol);
    }
    auto result = checked_period_power(runtime, state, clock, period, frequencies, double(dim) * dim,
        cycle_pair, [&](const Array& in, Clock interval, const std::vector<Complex>& anchors) {
            return adaptive(in, interval, anchors);
        });
    return result.storage ? result : adaptive(state, clock);
}

} // namespace hb
