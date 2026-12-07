#pragma once

#include "runtime/runtime.hpp"

#include <cmath>
#include <functional>
#include <optional>

namespace hb {

struct Clock;

// Keep adaptive trials from repeatedly sampling the same harmonic phase.
inline constexpr double harmonic_step_phase = 0.78539816339744830962;
inline constexpr double coarse_period_factor = 0.5;
inline constexpr double fine_period_factor = 0.0625;

inline Complex phase(double frequency, double time) {
    const double angle = frequency * time;
    if (!std::isfinite(angle))
        throw std::runtime_error("nonfinite Fourier phase");
    return {std::cos(angle), std::sin(angle)};
}

struct CyclePair {
    double start, count, rtol, atol, max_step;
    Array coarse, fine;
};

using AnchoredPropagation = std::function<Array(const Array&, Clock, const std::vector<Complex>&)>;
// A common monodromy calculation for dense and CSR right-hand sides.
Array checked_period_power(Runtime& rt, const Array& state, const Clock& clock, double period,
                           const std::vector<double>& frequencies, double rhs_work,
                           std::optional<CyclePair>& cache, const AnchoredPropagation& adaptive);

bool period_power_worthwhile(double count, std::size_t dimension, std::size_t columns);
bool periodic_phase_matches(double frequency, double period, double count, double rtol);
Clock period_step(const Runtime& rt, const Clock& clock, double duration, double count, double factor);
Array apply_period_power(Runtime& rt, Array power, std::uint64_t cycles, const Array& state);

} // namespace hb
