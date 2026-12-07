#include "exponential.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <array>
#include <limits>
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

namespace {

// T_m(X) is the Taylor polynomial at zero. For x = ||X||_1,
// ||exp(-X)T_m(X) - I|| <= exp(2x) x^(m+1)/(m+1)!.
// Below this radius, log(exp(-X)T_m(X)) exists and has norm <= eps*x.
// Scaling back therefore preserves a normwise backward error O(eps),
// without requiring a normal matrix or an eigenbasis.
double taylor_radius(int degree, double epsilon) {
    const double target = std::log(epsilon / 4) + std::lgamma(degree + 2);
    double lo = 0, hi = degree;
    for (int j = 0; j < 64; ++j) {
        const double x = (hi + lo) * 0.5;
        if (2 * x + degree * std::log(x) <= target)
            lo = x;
        else
            hi = x;
    }
    return lo;
}

struct Polynomial {
    int degree, stride;
    double log_radius;
};

auto dense_polynomials(double epsilon) {
    std::array<Polynomial, 5> plans{{{2, 1, 0}, {4, 2, 0}, {8, 2, 0}, {12, 3, 0}, {18, 3, 0}}};
    for (auto& p : plans)
        p.log_radius = std::log2(taylor_radius(p.degree, epsilon));
    return plans;
}

} // namespace

bool fits_dense_exponential(const Runtime& rt, std::size_t order, std::size_t extra_matrices) {
    constexpr std::size_t workspace = 8 * 1024 * 1024;
    const auto entries = workspace / (rt.fp32 ? sizeof(std::complex<float>) : sizeof(Complex));
    // Up to four powers (including I), polynomial result and GEMM destination;
    // allow one extra square for Runtime staging.
    return order && extra_matrices <= entries && order <= entries / (7 + extra_matrices) / order;
}

Array exponential(Runtime& rt, const Array& generator, double scale) {
    if (generator.rows != generator.cols || !std::isfinite(scale))
        throw std::invalid_argument("matrix exponential requires a square matrix and finite scale");
    const auto n = generator.rows;
    if (!n)
        return rt.empty(0, 0);
    const double bound = rt.one_norm(generator);
    if (!std::isfinite(bound))
        throw std::runtime_error("nonfinite constant generator");
    auto id = identity(rt, n);
    if (scale == 0 || bound == 0)
        return id;

    static const auto single = dense_polynomials(std::numeric_limits<float>::epsilon());
    static const auto dbl = dense_polynomials(std::numeric_limits<double>::epsilon());
    const auto& candidates = rt.fp32 ? single : dbl;
    const double log_norm = std::log2(bound) + std::log2(std::abs(scale));
    auto best = candidates.back();
    int squares = 0, cost = std::numeric_limits<int>::max();
    for (const auto& p : candidates) {
        const int s = std::max(0, int(std::ceil(log_norm - p.log_radius)));
        const int products = p.stride - 1 + p.degree / p.stride - 1 + s;
        if (products < cost || (products == cost && s < squares)) {
            best = p;
            squares = s;
            cost = products;
        }
    }

    // Paterson–Stockmeyer: form I, X, ..., X^stride, then evaluate blocks
    // of coefficients in powers of X^stride. No LU solve or eigenbasis.
    std::vector<Array> powers{std::move(id), rt.empty(n, n)};
    rt.linear(powers[1], {generator}, {std::ldexp(scale, -squares)});
    for (int k = 2; k <= best.stride; ++k) {
        powers.push_back(rt.empty(n, n));
        rt.gemm(powers[k], powers[1], powers[k - 1], false, false, 1, 0);
    }
    std::array<double, 19> coefficients{1};
    for (int k = 1; k <= best.degree; ++k)
        coefficients[k] = coefficients[k - 1] / k;

    int offset = best.degree - best.stride;
    std::vector<Complex> weights(coefficients.begin() + offset, coefficients.begin() + best.degree + 1);
    auto result = rt.empty(n, n), work = rt.empty(n, n);
    rt.linear(result, powers, weights);
    auto block_power = powers.back();
    powers.pop_back();
    for (offset -= best.stride; offset >= 0; offset -= best.stride) {
        weights.assign(coefficients.begin() + offset, coefficients.begin() + offset + best.stride);
        rt.linear(work, powers, weights);
        rt.gemm(work, block_power, result, false, false, 1, 1);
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
