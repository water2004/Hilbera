#include "periodic.hpp"
#include "harmonic_flow.hpp"
#include "integration.hpp"

namespace hb {

bool periodic_phase_matches(double frequency, double period, double count, double rtol) {
    return count * std::abs(phase(frequency, period) - Complex(1)) <= rtol * 0.05;
}

Clock period_step(const Runtime& rt, const Clock& clock, double duration, double count, double factor) {
    const double rtol = clock.rtol * factor / count;
    const double atol = std::max(std::numeric_limits<double>::min(), clock.atol * factor / count);
    return Clock({0, duration, rtol, atol, clock.max_step}, rt);
}

Array apply_period_power(Runtime& rt, Array power, std::uint64_t cycles, const Array& state) {
    if (cycles > 1)
        power = rt.copy(power);
    auto out = rt.copy(state), work = rt.empty(state.rows, state.cols);
    auto square = rt.empty(power.rows, power.cols);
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

Array HarmonicFlow::periodic(const Array& state, const Clock& clock) {
    const double count = std::floor(clock.duration / period);
    if (!std::isfinite(period) || count < 4 || count > 1e9 || dim > 32)
        return {};
    const double tail = std::fma(-count, period, clock.duration);
    if (tail < 0 || tail >= period)
        return {};
    auto& rt = runtime;
    std::vector<Complex> anchors;
    for (const auto frequency : frequencies) {
        if (!periodic_phase_matches(frequency, period, count, clock.rtol))
            return {};
        anchors.push_back(phase(frequency, clock.start));
    }
    const auto id = runtime_ops::identity(rt, dim);
    const auto endpoint = [&](double tightness) {
        auto cycle = adaptive(id, period_step(rt, clock, period, count, tightness), anchors);
        auto repeated = apply_period_power(rt, std::move(cycle), static_cast<std::uint64_t>(count), state);
        return adaptive(repeated, period_step(rt, clock, tail, count, tightness), anchors);
    };
    if (clock.rtol * coarse_period_factor / count < 8 * runtime_ops::storage_epsilon(rt))
        return {};
    // Check the applied endpoint, including the amplification from powering
    // a nonnormal period matrix and propagating the remaining tail.
    try {
        auto coarse = endpoint(coarse_period_factor), fine = endpoint(fine_period_factor);
        auto delta = rt.empty(state.rows, state.cols);
        rt.linear(delta, {coarse, fine}, {1, -1});
        if (rt.error(coarse, fine, delta, clock.rtol, clock.atol) <= 0.25)
            return fine;
    } catch (const std::runtime_error&) {
        // A failure of the optional acceleration is not a failure of the flow.
    }
    return {};
}

} // namespace hb
