#pragma once

#include "propagation/integration.hpp"

#include <functional>
#include <optional>

namespace hb {

using JumpObserver = std::function<void(double, const std::vector<double>&, std::size_t)>;

// The stochastic process has one implementation. Numerical representations
// supply the state action, whole-state weight and a no-jump propagator only.
// Neither factorization nor a coordinate selection changes draws or channels.
template<class State, class Wait, class Weight, class Normalize, class Jump, class Draw>
State sample_trajectory(State initial, const Clock& clock, std::size_t channels,
                        double probability_tolerance, Wait wait, Weight weight,
                        Normalize normalize, Jump apply_jump, Draw draw,
                        const JumpObserver& observe = {},
                        const std::shared_ptr<TrajectoryContinuation>& continuation = {}) {
    std::vector<double> probabilities(channels);
    double elapsed = 0;
    for (std::size_t jump = 0; jump < 1000000; ++jump) {
        const double initial_weight = weight(initial);
        if (!(initial_weight > 0))
            throw std::runtime_error("nonpositive initial trajectory weight");
        const double fraction = channels
            ? (continuation && continuation->survival ? *continuation->survival : draw()) : -1;
        if(continuation)continuation->survival.reset();
        const double threshold = channels
            ? std::min(std::max(fraction, std::numeric_limits<double>::min()) * initial_weight,
                       std::nextafter(initial_weight, 0.0))
            : -1;
        auto end = wait(initial, elapsed, initial_weight, threshold);
        if (!end.event) {
            const auto remaining=weight(end.state);
            if(continuation && channels)continuation->survival=std::min(threshold/remaining,std::nextafter(1.,0.));
            return normalize(end.state, remaining);
        }
        if (!(end.time > elapsed))
            throw std::runtime_error("jump time could not be resolved at this precision");

        const double jump_time = clock.at(end.time);
        double total = 0;
        std::size_t chosen = 0;
        std::optional<State> candidate;
        for (std::size_t i = 0; i < channels; ++i) {
            candidate = apply_jump(end.state, i, jump_time);
            const double p = weight(*candidate);
            if (p < -probability_tolerance)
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
            candidate = apply_jump(end.state, chosen, jump_time);
        if (observe)
            observe(jump_time, probabilities, chosen);
        initial = normalize(*candidate, probabilities[chosen]);
        if (end.time >= clock.duration)
            return initial;
        elapsed = end.time;
    }
    throw std::runtime_error("propagation exceeded the trajectory jump limit");
}

} // namespace hb
