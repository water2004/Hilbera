#include "periodic.hpp"
#include "exponential.hpp"
#include "integration.hpp"

namespace hb {

bool period_power_worthwhile(double count, std::size_t dimension, std::size_t columns) {
    // Direct RK advances the given columns for every cycle. The two checked
    // cycle solves advance a full basis with tighter local tolerances. For
    // the embedded order-four estimate, step counts scale as tol^(-1/5).
    const double solve_columns = dimension * (std::pow(count / coarse_period_factor, 0.2)
                                            + std::pow(count / fine_period_factor, 0.2));
    return count * columns > solve_columns;
}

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

Array checked_period_power(Runtime& rt, const Array& state, const Clock& clock, double period,
                           const std::vector<double>& frequencies, double rhs_work,
                           std::optional<CyclePair>& cycle_pair, const AnchoredPropagation& adaptive) {
    const auto dim = state.rows;
    const double count = std::floor(clock.duration / period);
    if (!std::isfinite(period) || count < 1 || count >= 0x1p53 ||
        !fits_dense_exponential(rt, dim, 8))
        return {};
    const double tail = std::fma(-count, period, clock.duration);
    if (tail < 0 || tail >= period)
        return {};
    std::vector<Complex> anchors;
    for (const auto frequency : frequencies) {
        const double cycle_end = clock.start + count * period;
        if (!std::isfinite(frequency * period) || !std::isfinite(frequency * cycle_end) ||
            !periodic_phase_matches(frequency, period, count, clock.rtol))
            return {};
        const auto anchor = phase(frequency, clock.start);
        if (std::abs(phase(frequency, cycle_end) - anchor) > clock.rtol * 0.125)
            return {};
        anchors.push_back(anchor);
    }
    // One-period solves depend on the per-cycle accuracy, not the number of
    // powers requested later. A more accurate pair can serve a shorter pulse.
    const bool cached = cycle_pair && cycle_pair->start == clock.start &&
                        cycle_pair->rtol / cycle_pair->count <= clock.rtol / count &&
                        cycle_pair->atol / cycle_pair->count <= clock.atol / count &&
                        cycle_pair->max_step <= clock.max_step;
    if (!cached && !period_power_worthwhile(count, dim, state.cols))
        return {};
    // Binary powering is dense even when each derivative is sparse. At
    // least eight phase-limited steps and six stages are needed per cycle.
    const double minimum_steps = std::max(8.0, period / clock.max_step);
    const double direct_work = 6 * count * minimum_steps * rhs_work * state.cols;
    const double squares = 2 * std::floor(std::log2(count)) * dim * double(dim) * dim;
    if (squares > direct_work)
        return {};
    const auto endpoint = [&](const Array& cycle, double tightness) {
        auto repeated = apply_period_power(rt, cycle, static_cast<std::uint64_t>(count), state);
        return adaptive(repeated, period_step(rt, clock, tail, count, tightness), anchors);
    };
    if (clock.rtol * coarse_period_factor / count < 8 * runtime_ops::storage_epsilon(rt))
        return {};
    // Check the applied endpoint, including the amplification from powering
    // a nonnormal period matrix and propagating the remaining tail.
    try {
        if (!cached) {
            auto id = runtime_ops::identity(rt, dim);
            auto coarse = adaptive(id, period_step(rt, clock, period, count, coarse_period_factor), anchors);
            auto fine = adaptive(id, period_step(rt, clock, period, count, fine_period_factor), anchors);
            cycle_pair = CyclePair{clock.start, count, clock.rtol, clock.atol, clock.max_step,
                                   std::move(coarse), std::move(fine)};
        }
        auto coarse = endpoint(cycle_pair->coarse, coarse_period_factor);
        auto fine = endpoint(cycle_pair->fine, fine_period_factor);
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
