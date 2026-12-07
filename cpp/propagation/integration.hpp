#pragma once

#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

namespace hb {

struct Options {
    double start = 0;
    double duration = 0;
    double rtol = 1e-9;
    double atol = 1e-11;
    double max_step = std::numeric_limits<double>::infinity();
};

inline double epsilon(const Runtime& rt) {
    return rt.fp32 ? std::numeric_limits<float>::epsilon()
                   : std::numeric_limits<double>::epsilon();
}

struct Clock {
    double start, duration, left, right, rtol, atol, max_step;

    Clock(const Options& options, const Runtime& rt)
        : start(options.start), duration(options.duration),
          left(std::nextafter(start, start + duration)), right(std::nextafter(start + duration, start)),
          rtol(std::max(options.rtol, 8 * epsilon(rt))), atol(options.atol), max_step(options.max_step) {
        if (!std::isfinite(start) || !std::isfinite(duration) || !std::isfinite(start + duration) || duration < 0)
            throw std::invalid_argument("propagation requires a finite forward interval");
        if (!std::isfinite(options.rtol) || !(options.rtol > 0) || !std::isfinite(atol) ||
            !(atol > 0) || !(max_step > 0))
            throw std::invalid_argument("propagation tolerances and max_step must be positive");
        left = std::min(left, right);
    }

    double at(double elapsed) const { return std::clamp(start + elapsed, left, right); }
};

inline constexpr std::size_t max_integration_steps = 1000000;

// The right-hand side and event functional belong to the caller.
// Dormand-Prince 5(4) with FSAL and its quartic continuous extension.
constexpr double c[] = {0, 1./5, 3./10, 4./5, 8./9, 1, 1};
constexpr double a[7][6] = {
    {}, {1./5}, {3./40, 9./40}, {44./45, -56./15, 32./9},
    {19372./6561, -25360./2187, 64448./6561, -212./729},
    {9017./3168, -355./33, 46732./5247, 49./176, -5103./18656},
    {35./384, 0, 500./1113, 125./192, -2187./6784, 11./84}
};
constexpr double error_weights[] = {
    a[6][0] - 5179./57600, 0, a[6][2] - 7571./16695, a[6][3] - 393./640,
    a[6][4] + 92097./339200, a[6][5] - 187./2100, -1./40
};
constexpr double dense_weights[7][4] = {
    {1, -8048581381./2820520608, 8663915743./2820520608, -12715105075./11282082432},
    {},
    {0, 131558114200./32700410799, -68118460800./10900136933, 87487479700./32700410799},
    {0, -1754552775./470086768, 14199869525./1410260304, -10690763975./1880347072},
    {0, 127303824393./49829197408, -318862633887./49829197408, 701980252875./199316789632},
    {0, -282668133./205662961, 2019193451./616988883, -1453857185./822651844},
    {0, 40617522./29380423, -110615467./29380423, 69997945./29380423}
};

class Integrator {
    Runtime& rt_;
    std::array<Array, 7> slopes_;
    Array current_, next_, stage_, delta_;
    std::vector<Array> inputs_;
    std::vector<Complex> weights_;

    template<class Weight>
    void combine(Array& out, bool with_state, std::size_t count, Weight weight) {
        inputs_.clear();
        weights_.clear();
        if (with_state) {
            inputs_.push_back(current_);
            weights_.push_back(1);
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (const double scale = weight(i); scale != 0) {
                inputs_.push_back(slopes_[i]);
                weights_.push_back(scale);
            }
        }
        if (inputs_.empty())
            rt_.fill(out, 0);
        else
            rt_.linear(out, inputs_, weights_);
    }

    void interpolate(double fraction, double h) {
        combine(stage_, true, 7, [&](std::size_t i) {
            const auto& p = dense_weights[i];
            return h * fraction * (p[0] + fraction * (p[1] + fraction * (p[2] + fraction * p[3])));
        });
    }

public:
    struct Result { Array state; double time; bool event; };

    Integrator(Runtime& rt, const Array& shape)
        : rt_(rt), current_(rt.empty(shape.rows, shape.cols)), next_(rt.empty(shape.rows, shape.cols)),
          stage_(rt.empty(shape.rows, shape.cols)), delta_(rt.empty(shape.rows, shape.cols)) {
        for (auto& slope : slopes_)
            slope = rt.empty(shape.rows, shape.cols);
        inputs_.reserve(8);
        weights_.reserve(8);
    }

    template<class Action, class Weight>
    Result run(const Array& state, double elapsed, const Clock& clock, Action action,
               Weight weight, double threshold = -1) {
        const auto measure = [&](const Array& value, double time) {
            if constexpr (std::is_invocable_v<Weight, const Array&, double>)
                return weight(value, time);
            else
                return weight(value);
        };
        runtime_ops::copy_to(rt_, current_, state);
        action(slopes_[0], current_, clock.at(elapsed));
        const double magnitude = rt_.max_abs(current_), slope = rt_.max_abs(slopes_[0]);
        if (!std::isfinite(magnitude) || !std::isfinite(slope))
            throw std::runtime_error("nonfinite initial propagation derivative");
        double step = std::min(clock.duration - elapsed, clock.max_step);
        if (slope > 0)
            step = std::min(step, std::max(magnitude, clock.atol) / slope * 0.1);
        bool rejected = false;
        for (std::size_t attempt = 0; attempt < max_integration_steps; ++attempt) {
            const double remaining = clock.duration - elapsed;
            const double end = step >= remaining ? clock.duration : elapsed + step;
            const double h = end - elapsed;
            if (!(h > 0))
                throw std::runtime_error("propagation step could not be resolved at this precision");
            for (std::size_t i = 1; i < 7; ++i) {
                auto& target = i == 6 ? next_ : stage_;
                combine(target, true, i, [&](std::size_t j) { return h * a[i][j]; });
                action(slopes_[i], target, clock.at(c[i] == 1 ? end : elapsed + c[i] * h));
            }
            combine(delta_, false, 7, [&](std::size_t j) { return h * error_weights[j]; });
            const double error = rt_.error(current_, next_, delta_, clock.rtol, clock.atol);
            const bool accept = std::isfinite(error) && error <= 1;
            double growth = std::clamp(0.9 * std::pow(error, -0.2), 0.2, 8.0);
            if (!std::isfinite(error))
                growth = 0.2;
            if (accept) {
                if (threshold >= 0 && measure(next_, end) <= threshold) {
                    double low = elapsed, high = end;
                    for (;;) {
                        const double mid = low + (high - low) * 0.5;
                        if (mid == low || mid == high)
                            break;
                        interpolate((mid - elapsed) / h, h);
                        if (measure(stage_, mid) <= threshold)
                            high = mid;
                        else
                            low = mid;
                    }
                    if (high == end)
                        return {next_, end, true};
                    interpolate((high - elapsed) / h, h);
                    return {stage_, high, true};
                }
                if (end == clock.duration)
                    return {next_, end, false};
                std::swap(current_, next_);
                std::swap(slopes_[0], slopes_[6]);
                elapsed = end;
            }
            step = std::min({clock.max_step, clock.duration - elapsed,
                             h * (rejected ? std::min(growth, 1.0) : growth)});
            rejected = !accept;
        }
        throw std::runtime_error("propagation exceeded the adaptive step limit");
    }
};

template<class Apply, class Weight>
Integrator::Result exact_wait(Runtime& rt, Array& waiting, double elapsed, const Clock& clock,
                              double initial_weight, double threshold, Apply apply, Weight weight) {
    const double remaining = clock.duration - elapsed;
    apply(waiting, remaining, elapsed == 0);
    const double survival = weight(waiting);
    if (survival > initial_weight * (1 + std::max(64 * epsilon(rt), 16 * clock.rtol)))
        throw std::runtime_error("non-physical no-jump survival probability");
    if (threshold < 0 || survival > threshold)
        return {waiting, clock.duration, false};

    double lo = 0, hi = remaining, wlo = initial_weight, whi = survival;
    double previous_span = std::numeric_limits<double>::infinity();
    while (hi - lo > 8 * std::numeric_limits<double>::epsilon() * hi) {
        const double span = hi - lo;
        // Interpolate in log-survival (exact for a single decay rate).
        const double fraction = whi > 0 && wlo > whi && threshold > 0
            ? (std::log(wlo) - std::log(threshold)) / (std::log(wlo) - std::log(whi))
            : (wlo - threshold) / (wlo - whi);
        const double trial = lo + span * fraction;
        // A stalled interpolation must be followed by bisection. At least
        // every two trials halve the bracket, even on a dark-state plateau.
        const double mid = span <= previous_span * 0.5 && lo < trial && trial < hi
            ? trial : lo + span * 0.5;
        if (mid == lo || mid == hi)
            break;
        previous_span = span;
        apply(waiting, mid, false);
        const double w = weight(waiting);
        if (std::abs(w - threshold) <= 2 * epsilon(rt) * threshold)
            return {waiting, elapsed + mid, true};
        if (w > threshold) {
            lo = mid;
            wlo = w;
        } else {
            hi = mid;
            whi = w;
        }
    }
    apply(waiting, hi, false);
    return {waiting, elapsed + hi, true};
}

} // namespace hb
