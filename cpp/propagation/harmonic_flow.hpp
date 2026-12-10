#pragma once

#include "spectral.hpp"
#include "exponential.hpp"
#include "periodic.hpp"

#include <tuple>
#include <utility>

namespace hb {

struct Clock;

// Prepared dense A(t) = A_0 + sum_w exp(i*w*t) A_w. All calls use the
// caller's runtime transaction. Exact endpoints cache by elapsed duration.
class HarmonicFlow {
public:
    HarmonicFlow(Runtime& rt, const std::vector<std::pair<double, Array>>& modes, double period);
    HarmonicFlow(Runtime& rt, Array base, std::vector<std::tuple<double, double, Array>> feed,
                 const std::vector<Index>& source, const std::vector<Index>& target);

    std::size_t dimension() const noexcept { return dim; }
    bool empty() const noexcept { return !base.storage && modes.empty(); }
    bool has_feed() const noexcept { return !feed_blocks.empty(); }
    bool has_exact_action() const noexcept { return modes.empty() || has_feed(); }
    double bandwidth() const noexcept { return fastest; }
    const std::vector<double>& angular_frequencies() const noexcept { return frequencies; }
    std::size_t storage_bytes() const;

    // Only a caller with a proof of contractivity requests the amplitude spectrum.
    void allow_contractive_spectrum();
    Array exact_matrix(const Array& identity, double start, double duration, bool retain,
                       double spectral_budget = 0);
    Array advance(const Array& state, const Clock& clock);
    Array adaptive(const Array& state, Clock clock, const std::vector<Complex>& anchors = {});

    class Action {
    public:
        explicit Action(const HarmonicFlow& flow, const std::vector<Complex>& anchors = {});
        void operator()(Array& out, const Array& in, double time);

    private:
        const HarmonicFlow& flow_;
        Array matrix_;
        std::vector<Array> terms_;
        std::vector<Complex> weights_, anchors_;
        double previous_;
    };

private:
    struct Endpoint {
        double duration;
        Array base;
        std::vector<Array> transfer;
        double spectral_error = 0;
    };
    static constexpr std::size_t endpoint_limit = 12;

    Runtime& runtime;
    std::size_t dim = 0, cache_capacity = endpoint_limit;
    double fastest = 0, period;
    std::optional<CyclePair> cycle_pair;
    Array base;
    Array diagonal;
    std::vector<double> frequencies, carriers;
    std::vector<Array> modes;
    Indices source, target, transfer_index;
    std::vector<Array> feed_blocks;
    std::vector<Endpoint> cache;
    RecentDurations constant_durations;
    bool allow_spectrum = false, evaluated_duration = false;
    std::optional<SpectralAmplitude> amplitude_spectrum;
    std::size_t prepared_bytes_=0,cached_bytes_=0;

    void account_prepared_storage();
    std::size_t endpoint_bytes(const Endpoint&) const;
    void prepare_feed(const std::vector<Complex>& drift);
    void set_feed_indices(const std::vector<Index>& inputs, const std::vector<Index>& outputs);
    Endpoint endpoint(double duration, bool retain, double spectral_budget);
    Array exact(const Array& state, double start, double duration, bool retain = true);
};

} // namespace hb
