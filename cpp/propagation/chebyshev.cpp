#include "chebyshev.hpp"
#include "integration.hpp"

namespace hb {

ActionPolynomial action_polynomial(double bound, FieldExtents field, double duration,
                                   double rtol, double epsilon) {
    auto best = action_scale(bound * duration, rtol, epsilon);
    double cost = best.steps ? double(best.steps) * best.degree : std::numeric_limits<double>::infinity();
    if (!field.imag || cost <= 12)
        return best;
    // Scale the imaginary band to the interior of [-1,1], leaving room for
    // its real half-width. W(A/(ib)) lies in the rectangle (+/-p, +/-q).
    const double width = std::hypot(field.real, field.imag) + field.real;
    const double span = width * duration;
    const double min_normal = epsilon == std::numeric_limits<float>::epsilon() ?
        double(std::numeric_limits<float>::min()) : std::numeric_limits<double>::min();
    if (!(span > 0) || !std::isfinite(span) || width < 2 * min_normal || width > 1 / min_normal)
        return best;
    const double p = field.imag / width, q = field.real / width;
    // Corner on the ellipse: (p/cosh(a))^2 + (q/sinh(a))^2 = 1.
    const double delta = 1 - p * p - q * q;
    const double ellipse = q == 0 ? 0 :
        std::asinh(std::sqrt(q) * std::sqrt(2 * q / (std::hypot(delta, 2 * q) + delta)));
    const double log_budget = std::log(std::log1p(std::min(0.01, rtol / 8)));
    const double log_prefactor = std::log(2. * (1. + std::sqrt(2.)));
    for (int degree : {12, 24, 48, 96}) {
        // Avoid amplifying storage roundoff through a large Chebyshev basis.
        // This guard is separate from the exact-arithmetic truncation bound.
        if (degree * ellipse > std::log(rtol / epsilon) || degree >= cost)
            continue;
        const double order = degree + 1.;
        const double limit = std::min(double(max_integration_steps), std::ceil(cost / degree) - 1);
        const double first = std::max(1., std::ceil(span / degree));
        if (first > limit)
            continue;
        const auto fits = [&](std::size_t steps) {
            const double x = span / steps, a = std::acosh(order / x);
            if (!(a > ellipse))
                return false;
            // |J_k(x)| <= exp(x sinh(a)-ka), |T_k(z)| <= exp(k*ellipse).
            // Sum the tail from m+1. exp(-hA) adds exp(x*q); the
            // Crouzeix-Palencia bound adds 1+sqrt(2), even for nonnormal A.
            const double log_error = log_prefactor + x * q + std::sqrt((order - x) * (order + x))
                + order * (ellipse - a) - std::log(-std::expm1(ellipse - a));
            return log_error + std::log(double(steps)) <= log_budget;
        };
        auto hi = static_cast<std::size_t>(first), lo = hi - 1;
        const auto cap = static_cast<std::size_t>(limit);
        while (!fits(hi) && hi < cap) {
            lo = hi;
            hi = std::min(2 * hi, cap);
        }
        if (!fits(hi))
            continue;
        while (hi - lo > 1) {
            const auto mid = lo + (hi - lo) / 2;
            if (fits(mid))
                hi = mid;
            else
                lo = mid;
        }
        best = {hi, degree, width};
        cost = double(hi) * degree;
    }
    return best;
}

Array chebyshev_action(Runtime& rt, const Array& state, double duration, const ScaledAction& apply,
                       ActionPolynomial polynomial) {
    const auto [steps, degree, width] = polynomial;
    const double x = (width * duration) / steps;
    std::vector<double> weights(degree + 1);
    for (int k = 0; k <= degree; ++k) {
        weights[k] = (k == 0 ? 1. : 2.) * std::cyl_bessel_j(k, x);
        if (!std::isfinite(weights[k]))
            return {};
    }

    auto current = rt.copy(state), work = rt.empty(state.rows, state.cols);
    auto u = rt.empty(state.rows, state.cols), v = rt.empty(state.rows, state.cols);
    // Clenshaw recurrence for i^k T_k(A/(ib)). Its plus sign absorbs i^2.
    // One polynomial acts on every column, regardless of their magnitudes.
    for (std::size_t s = 0; s < steps; ++s) {
        rt.linear(u, {current}, {weights.back()});
        rt.fill(v, 0);
        for (int k = degree - 1; k >= 0; --k) {
            apply(work, u, (k ? 2. : 1.) / width);
            rt.linear(v, {work, v, current}, {1., 1., weights[k]});
            std::swap(u, v);
        }
        std::swap(current, u);
    }
    return current;
}

} // namespace hb
