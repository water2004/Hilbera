#pragma once

#include "runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace hb {

// The caller holds the runtime mutex.
Array exponential(Runtime& runtime, const Array& matrix, double scale = 1);
inline constexpr std::size_t exponential_limit = 64;

struct TaylorScale {
    std::size_t steps = 0;
    int degree = 0;
};

// A forward error budget for the exponential of a contraction generator.
TaylorScale contractive_scale(double norm_times_duration, double rtol, bool fp32);

using ScaledAction = std::function<void(Array&, const Array&, double)>;

class TaylorStep {
public:
    TaylorStep(Runtime& runtime, const Array& state);
    void apply(Array& out, const Array& in, double duration, int degree, const ScaledAction& action);

private:
    Runtime& runtime_;
    Array term_, work_;
};

template<class Action>
Array taylor_action(Runtime& rt, const Array& state, double bound, double duration, Action apply) {
    if (bound == 0)
        return rt.copy(state);
    // Keep the polynomial in a small norm ball; outside this work budget
    // the adaptive integrator is cheaper than a long scaled Taylor product.
    const double chunks = std::ceil(bound * duration / 0.75);
    if (!std::isfinite(chunks) || chunks > 32)
        return {}; // Use the adaptive action when the norm bound is too pessimistic.
    const int count = std::max(1, static_cast<int>(chunks));
    const double h = duration / count;
    auto current = rt.copy(state), next = rt.empty(state.rows, state.cols);
    TaylorStep polynomial(rt, state);
    const int order = rt.fp32 ? 10 : 16;
    for (int step = 0; step < count; ++step) {
        polynomial.apply(next, current, h, order, apply);
        std::swap(current, next);
    }
    return current;
}

} // namespace hb
