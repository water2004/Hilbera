#pragma once

#include "runtime_ops.hpp"

#include <algorithm>
#include <cmath>

namespace hb {

// The caller holds the runtime mutex.
Array exponential(Runtime& runtime, const Array& matrix, double scale = 1);
inline constexpr std::size_t exponential_limit = 64;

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
    auto out = rt.copy(state), term = rt.empty(state.rows, state.cols), work = rt.empty(state.rows, state.cols);
    const int order = rt.fp32 ? 10 : 16;
    for (int step = 0; step < count; ++step) {
        runtime_ops::copy_to(rt, term, out);
        for (int k = 1; k <= order; ++k) {
            apply(work, term, h / k);
            rt.linear(out, {out, work}, {1, 1});
            std::swap(term, work);
        }
    }
    return out;
}

} // namespace hb
