#include "exponential.hpp"
#include "runtime_ops.hpp"

#include <algorithm>
#include <cmath>

namespace hb {
using runtime_ops::check_finite;
using runtime_ops::copy_to;
using runtime_ops::identity;

TaylorScale contractive_scale(double span, double rtol, bool fp32) {
    if (!std::isfinite(span) || span <= 0)
        return {};
    const double budget = std::min(0.01, std::log1p(rtol / 8));
    const double max_scaled_norm = fp32 ? 1.5 : 3.0;
    const auto log_span = std::log(span);
    const auto log_budget = std::log(budget);
    TaylorScale result;
    double cost = 250000;
    for (const int degree : {8, 12, 16, 20, 24, 28, 32}) {
        // Contractivity bounds the integral remainder of exp(h A) by
        // (h ||A||)^(degree+1)/(degree+1)!. Allocate this across all steps.
        const double log_steps = ((degree + 1) * log_span - std::lgamma(degree + 2) - log_budget) / degree;
        const double steps = std::ceil(std::max({1.0, span / max_scaled_norm, std::exp(log_steps)}));
        if (steps * degree < cost) {
            result = {static_cast<std::size_t>(steps), degree};
            cost = steps * degree;
        }
    }
    return result;
}

TaylorStep::TaylorStep(Runtime& runtime, const Array& state)
    : runtime_(runtime), term_(runtime.empty(state.rows, state.cols)),
      work_(runtime.empty(state.rows, state.cols)) {}

void TaylorStep::apply(Array& out, const Array& in, double duration, int degree, const ScaledAction& action) {
    copy_to(runtime_, out, in);
    const auto* previous = &in;
    for (int k = 1; k <= degree; ++k) {
        action(work_, *previous, duration / k);
        runtime_.linear(out, {out, work_}, {1, 1});
        std::swap(term_, work_);
        previous = &term_;
    }
}

Array taylor_action(Runtime& rt, const Array& state, double bound, double duration, const ScaledAction& apply) {
    if (bound == 0)
        return rt.copy(state);
    // Keep the polynomial in a small norm ball; outside this work budget
    // the adaptive integrator is cheaper than a long scaled Taylor product.
    const double chunks = std::ceil(bound * duration / 0.75);
    if (!std::isfinite(chunks) || chunks > 32)
        return {};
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

Array exponential(Runtime& rt, const Array& generator, double scale) {
    if (generator.rows != generator.cols || !std::isfinite(scale))
        throw std::invalid_argument("matrix exponential requires a square matrix and finite scale");
    const auto n = generator.rows;
    if (!n)
        return rt.empty(0, 0);
    const double bound = rt.max_abs(generator);
    if (!std::isfinite(bound))
        throw std::runtime_error("nonfinite constant generator");
    auto id = identity(rt, n);
    if (scale == 0 || bound == 0)
        return id;

    // Evaluate the series by Horner's rule at a matrix infinity norm <= 1.
    const double log_norm = std::log2(bound) + std::log2(double(n)) + std::log2(std::abs(scale));
    const int squares = std::max(0, static_cast<int>(std::ceil(log_norm)));
    auto scaled = rt.empty(n, n);
    rt.linear(scaled, {generator}, {std::ldexp(scale, -squares)});
    auto result = rt.copy(id), work = rt.empty(n, n);
    const int order = rt.fp32 ? 12 : 18;
    for (int k = order; k > 0; --k) {
        copy_to(rt, work, id);
        rt.gemm(work, scaled, result, false, false, 1.0 / k, 1);
        std::swap(result, work);
    }
    for (int k = 0; k < squares; ++k) {
        rt.gemm(work, result, result, false, false, 1, 0);
        std::swap(result, work);
    }
    check_finite(rt, result);
    return result;
}

} // namespace hb
