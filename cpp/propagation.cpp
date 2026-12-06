#include "propagation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <type_traits>
#include <utility>

namespace hb {
namespace {

constexpr Complex minus_i{0, -1};
constexpr std::size_t exponential_limit = 64;
constexpr std::size_t cache_limit = 12;
constexpr std::size_t attempt_limit = 1000000;

enum class Flow { coherent, no_jump, density };

bool finite(Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void check_finite(Runtime& rt, const Array& value) {
    if (value.size() && !std::isfinite(rt.max_abs(value)))
        throw std::runtime_error("propagation encountered a nonfinite array");
}

void copy_to(Runtime& rt, Array& out, const Array& in) {
    rt.linear(out, {in}, {1});
}

double epsilon(const Runtime& rt) {
    return rt.fp32 ? std::numeric_limits<float>::epsilon()
                   : std::numeric_limits<double>::epsilon();
}

struct Clock {
    double start, duration, left, right, rtol, atol, max_step;

    Clock(const Options& options, const Runtime& rt)
        : start(options.start), duration(options.stop - options.start),
          left(std::nextafter(start, options.stop)), right(std::nextafter(options.stop, start)),
          rtol(std::max(options.rtol, 8 * epsilon(rt))), atol(options.atol), max_step(options.max_step) {
        if (!std::isfinite(start) || !std::isfinite(duration) || duration < 0)
            throw std::invalid_argument("propagation requires a finite forward interval");
        if (!std::isfinite(options.rtol) || !(options.rtol > 0) || !std::isfinite(atol) ||
            !(atol > 0) || !(max_step > 0))
            throw std::invalid_argument("propagation tolerances and max_step must be positive");
        left = std::min(left, right);
    }

    double at(double elapsed) const { return std::clamp(start + elapsed, left, right); }
};

std::size_t square_dimension(std::size_t rows) {
    auto d = static_cast<std::size_t>(std::sqrt(static_cast<long double>(rows)));
    if (!d || rows % d || rows / d != d)
        throw std::invalid_argument("density coordinates must have d*d rows");
    return d;
}

Array identity(Runtime& rt, std::size_t n) {
    std::vector<Complex> data(n * n);
    for (std::size_t i = 0; i < n; ++i)
        data[i + i * n] = 1;
    return rt.upload(n, n, data.data());
}

void apply_sandwich(Runtime& rt, Array& out, const Array& in, const Array& left,
                    const Array& right, bool adjoint, Array& scratch, Complex beta) {
    if (!in.cols)
        return;
    const std::size_t d = left.rows, plane = d * d;
    constexpr std::size_t scratch_elements = (16 * 1024 * 1024) / sizeof(Complex);
    const auto width = std::min({in.cols, std::size_t{32}, std::max(std::size_t{1}, scratch_elements / plane)});
    if (scratch.size() < plane * width)
        scratch = rt.empty(plane, width);
    auto work = scratch.view(d, d);
    for (std::size_t first = 0; first < in.cols; first += width) {
        const auto count = std::min(width, in.cols - first);
        auto rho = in.view(d, d, first * plane), target = out.view(d, d, first * plane);
        rt.gemm_batch(work, left, rho, false, false, 1, 0, count, plane, 0, plane);
        rt.gemm_batch(target, work, right, false, adjoint, 1, beta, count, plane, plane, 0);
    }
}

template<class Recycling>
void apply_density(Runtime& rt, Array& out, const Array& in, const Array& left_drift,
                   const Array& right_drift, bool adjoint, Array& scratch, Recycling recycling) {
    if (!in.cols)
        return;
    const std::size_t d = left_drift.rows, plane = d * d;
    auto rho = in.view(d, d), target = out.view(d, d);
    rt.gemm_batch(target, left_drift, rho, false, false, 1, 0, in.cols, plane, 0, plane);
    rt.gemm_batch(target, rho, right_drift, false, adjoint, 1, 1, in.cols, plane, plane, 0);
    recycling([&](const Array& left, const Array& right, bool right_adjoint) {
        apply_sandwich(rt, out, in, left, right, right_adjoint, scratch, 1);
    });
}

std::vector<bool> recycle_mask(std::size_t count, const std::vector<Index>& silent) {
    std::vector<bool> recycle(count, true);
    for (const auto index : silent) {
        if (index < 0 || static_cast<std::size_t>(index) >= count || !recycle[index])
            throw std::invalid_argument("silent indices must identify distinct collapse channels");
        recycle[index] = false;
    }
    return recycle;
}

} // namespace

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

Array density_action(Runtime& rt, const Array& state, const Array& left_drift,
                     const Array& right_drift, const std::vector<std::pair<Array, Array>>& recycling) {
    const auto d = square_dimension(state.rows);
    const auto square = [d](const Array& a) { return a.storage && a.rows == d && a.cols == d; };
    if (!square(left_drift) || !square(right_drift))
        throw std::invalid_argument("density action drift factors must be d-by-d matrices");
    for (const auto& [left, right] : recycling) {
        if (!square(left) || !square(right))
            throw std::invalid_argument("density action recycling factors must be d-by-d matrices");
    }
    auto out = rt.empty(state.rows, state.cols);
    Array scratch;
    apply_density(rt, out, state, left_drift, right_drift, false, scratch, [&](auto add) {
        for (const auto& [left, right] : recycling)
            add(left, right, false);
    });
    check_finite(rt, out);
    return out;
}

namespace {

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
    struct Result { Array state; double time; bool jumped; };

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
        copy_to(rt_, current_, state);
        action(slopes_[0], current_, clock.at(elapsed));
        const double magnitude = rt_.max_abs(current_), slope = rt_.max_abs(slopes_[0]);
        if (!std::isfinite(magnitude) || !std::isfinite(slope))
            throw std::runtime_error("nonfinite initial propagation derivative");
        double step = std::min(clock.duration - elapsed, clock.max_step);
        if (slope > 0)
            step = std::min(step, std::max(magnitude, clock.atol) / slope * 0.1);
        bool rejected = false;
        for (std::size_t attempt = 0; attempt < attempt_limit; ++attempt) {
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
                    for (int i = 0; i < 64; ++i) {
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
    for (int i = 0; i < 96; ++i) {
        if (hi - lo <= 8 * std::numeric_limits<double>::epsilon() * hi)
            break;
        // Interpolate in log-survival (exact for a single decay rate).
        const double fraction = whi > 0 && wlo > whi && threshold > 0
            ? (std::log(wlo) - std::log(threshold)) / (std::log(wlo) - std::log(whi))
            : (wlo - threshold) / (wlo - whi);
        const double mid = lo + (hi - lo) * (std::isfinite(fraction)
            ? std::clamp(fraction, 0.1, 0.9) : 0.5);
        if (mid == lo || mid == hi)
            break;
        apply(waiting, mid, false);
        const double w = weight(waiting);
        if (w > threshold) {
            lo = mid;
            wlo = w;
        } else {
            hi = mid;
            whi = w;
            if (threshold - w <= 16 * epsilon(rt) * threshold)
                break;
        }
    }
    apply(waiting, hi, false);
    return {waiting, elapsed + hi, true};
}

bool unary(Op op) {
    switch (op) {
    case Op::negate: case Op::conjugate: case Op::exp: case Op::sin: case Op::cos:
    case Op::sqrt: case Op::log: case Op::abs:
        return true;
    default:
        return false;
    }
}

bool binary(Op op) {
    return op == Op::add || op == Op::multiply || op == Op::divide || op == Op::power;
}

struct Vm {
    std::vector<Instruction> instructions;
    std::vector<std::pair<std::size_t, std::size_t>> callbacks;
    Program program;
    Array registers;

    void evaluate(Runtime& rt, double time, const std::vector<ScalarCallback>& functions) {
        if (instructions.empty())
            return;
        if (!registers.storage)
            registers = rt.registers(instructions.size());
        for (const auto& [instruction, function] : callbacks) {
            const Complex value = functions[function](time);
            if (!finite(value))
                throw std::runtime_error("scalar callback returned a nonfinite value");
            instructions[instruction] = {Op::constant, 0, 0, value.real(), value.imag()};
        }
        if (!program.storage || !callbacks.empty())
            program = rt.program(instructions);
        rt.evaluate(program, time, registers);
    }
};

constexpr double quarter_pi = 0.78539816339744830962;

Complex phase(double frequency, double time) {
    const double angle = frequency * time;
    if (!std::isfinite(angle))
        throw std::runtime_error("nonfinite Fourier phase");
    return {std::cos(angle), std::sin(angle)};
}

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
        copy_to(rt, term, out);
        for (int k = 1; k <= order; ++k) {
            apply(work, term, h / k);
            rt.linear(out, {out, work}, {1, 1});
            std::swap(term, work);
        }
    }
    return out;
}

struct TaylorPlan {
    int chunks = 0, degree = 0;
};

TaylorPlan plan_taylor(double norm_time, std::size_t rows, double rtol, double radius, int minimum_chunks = 1) {
    TaylorPlan best;
    int cost = 32000;
    for (double fraction : {1.0, 0.75, 0.5}) {
        const double chunks = std::ceil(norm_time / (radius * fraction));
        if (chunks > 1024)
            continue;
        const auto count = std::max(minimum_chunks, static_cast<int>(chunks));
        const double norm = norm_time / count;
        const double log_norm = std::log(norm);
        const double target = std::log(rtol) - std::log(double(rows)) - std::log(double(count)) - std::log(64.0);
        for (int order = 2; order <= 64 && order * count < cost; ++order) {
            // ||exp(-X) T_m(X) - I|| <= exp(2 ||X||) ||X||^(m+1)/(m+1)!.
            // The polynomial commutes with X, so this bounds the accumulated
            // relative truncation error even for nonnormal generators.
            if (2 * norm + (order + 1) * log_norm - std::lgamma(order + 2) <= target) {
                best = {count, order};
                cost = order * count;
                break;
            }
        }
    }
    return best;
}

template<class Action>
Array controlled_taylor_action(Runtime& rt, const Array& state, double bound, const Clock& clock, Action apply) {
    const double norm_time = bound * clock.duration;
    if (!std::isfinite(norm_time) || norm_time == 0)
        return {};

    // Restrict each polynomial's norm to avoid large intermediate terms.
    const double radius = rt.fp32 ? 2 : 4;
    const auto primary = plan_taylor(norm_time, state.rows, clock.rtol, radius);
    const auto check = plan_taylor(norm_time, state.rows, clock.rtol, radius / 2, primary.chunks + 1);
    if (!primary.chunks || !check.chunks)
        return {};

    auto term = rt.empty(state.rows, state.cols), scratch = rt.empty(state.rows, state.cols);
    const auto evaluate = [&](TaylorPlan plan) {
        const double step = clock.duration / plan.chunks;
        auto current = rt.copy(state);
        for (int chunk = 0; chunk < plan.chunks; ++chunk) {
            copy_to(rt, term, current);
            // Horner evaluation avoids accumulating the largest terms first.
            for (int k = plan.degree; k != 0; --k) {
                apply(scratch, term, step / k);
                rt.linear(scratch, {current, scratch}, {1, 1});
                std::swap(term, scratch);
            }
            std::swap(current, term);
        }
        return current;
    };

    const auto primary_result = evaluate(primary);
    auto refined = evaluate(check);
    rt.linear(scratch, {primary_result, refined}, {1, -1});
    // Compare at the requested endpoint tolerance, not a per-step budget.
    if (rt.error(primary_result, refined, scratch, clock.rtol, clock.atol) <= 1)
        return refined;
    return {};
}

} // namespace

struct LinearFlow::Impl {
    struct Endpoint {
        double duration;
        Array base;
        std::vector<Array> transfer;
    };

    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0, cache_capacity = cache_limit;
    double fastest = 0, period;
    Array base;
    std::vector<Complex> diagonal;
    std::vector<double> frequencies, carriers;
    std::vector<Array> modes;
    Indices source, target, transfer_index;
    std::vector<Array> feed_blocks;
    std::vector<Endpoint> cache;

    Impl(std::shared_ptr<Runtime> rt, const std::vector<std::pair<double, Array>>& input, double p)
        : runtime(std::move(rt)), period(p) {
        if (!runtime || !(period > 0))
            throw std::invalid_argument("linear flow requires a runtime and a positive period or infinity");
        std::map<double, Array> merged;
        for (const auto& [frequency, value] : input) {
            if (!std::isfinite(frequency) || !value.storage || !value.rows || value.rows != value.cols ||
                (dim && dim != value.rows))
                throw std::invalid_argument("Fourier modes must have finite frequencies and matching square matrices");
            dim = value.rows;
            const auto existing = merged.find(frequency);
            if (existing == merged.end())
                merged.emplace(frequency, runtime->copy(value));
            else
                runtime->linear(existing->second, {existing->second, value}, {1, 1});
        }
        for (auto& [frequency, value] : merged) {
            const double magnitude = runtime->max_abs(value);
            if (!std::isfinite(magnitude))
                throw std::invalid_argument("Fourier mode matrices must be finite");
            if (magnitude == 0)
                continue;
            if (frequency == 0) {
                base = std::move(value);
            } else {
                modes.push_back(std::move(value));
                frequencies.push_back(frequency);
                fastest = std::max(fastest, std::abs(frequency));
            }
        }
        constexpr std::size_t byte_limit = 8 * 1024 * 1024;
        if (dim && dim <= exponential_limit) {
            auto drift = base.storage ? runtime->download(base) : std::vector<Complex>(dim * dim);
            bool diagonal_base = true;
            for (std::size_t col = 0; col < dim; ++col)
                for (std::size_t row = 0; row < dim; ++row)
                    diagonal_base = diagonal_base && (row == col || drift[row + col * dim] == Complex{});
            if (diagonal_base && base.storage) {
                for (std::size_t i = 0; i < dim; ++i)
                    diagonal.push_back(drift[i + i * dim]);
            }
            if (!modes.empty() && modes.size() <= byte_limit / (dim * dim * sizeof(Complex))) {
                prepare_feed(drift);
                const std::size_t entry = dim * dim + source.size * target.size * feed_blocks.size();
                cache_capacity = std::min(cache_limit, byte_limit / (entry * sizeof(Complex)));
            }
        }
    }

    void prepare_feed(const std::vector<Complex>& drift) {
        auto& rt = *runtime;
        std::vector<std::vector<Complex>> harmonic;
        std::vector<bool> src(dim), dst(dim);
        for (const auto& mode : modes) {
            harmonic.push_back(rt.download(mode));
            for (std::size_t col = 0; col < dim; ++col) {
                for (std::size_t row = 0; row < dim; ++row) {
                    if (harmonic.back()[row + col * dim] != Complex{}) {
                        dst[row] = true;
                        src[col] = true;
                    }
                }
            }
        }
        // Harmonic outputs close forward under the base, inputs close backward.
        // They must stay disjoint, otherwise a harmonic can feed another harmonic.
        bool changed;
        do {
            changed = false;
            for (std::size_t col = 0; col < dim; ++col) {
                for (std::size_t row = 0; row < dim; ++row) {
                    if (drift[row + col * dim] == Complex{})
                        continue;
                    if (dst[col] && !dst[row]) {
                        dst[row] = true;
                        changed = true;
                    }
                    if (src[row] && !src[col]) {
                        src[col] = true;
                        changed = true;
                    }
                }
            }
        } while (changed);

        std::vector<Index> inputs, outputs;
        for (std::size_t i = 0; i < dim; ++i) {
            if (src[i] && dst[i])
                return;
            if (src[i])
                inputs.push_back(i);
            if (dst[i])
                outputs.push_back(i);
        }
        const std::size_t split = outputs.size(), n = split + inputs.size();
        std::vector<Index> transfer;
        for (std::size_t j = split; j < n; ++j)
            for (std::size_t i = 0; i < split; ++i)
                transfer.push_back(static_cast<Index>(i + j * n));

        std::vector<Complex> block(n * n);
        for (std::size_t j = 0; j < split; ++j)
            for (std::size_t i = 0; i < split; ++i)
                block[i + j * n] = drift[outputs[i] + outputs[j] * dim];
        for (std::size_t j = split; j < n; ++j)
            for (std::size_t i = split; i < n; ++i)
                block[i + j * n] = drift[inputs[i - split] + inputs[j - split] * dim];
        std::vector<Array> prepared;
        std::vector<double> centers;
        for (std::size_t k = 0; k < harmonic.size(); ++k) {
            for (std::size_t j = split; j < n; ++j)
                for (std::size_t i = 0; i < split; ++i)
                    block[i + j * n] = harmonic[k][outputs[i] + inputs[j - split] * dim];

            // Remove a common imaginary scalar in double precision before
            // casting the block. A resonant, fast carrier need not be squared.
            std::vector<long double> imag(n);
            for (std::size_t i = 0; i < n; ++i)
                imag[i] = static_cast<long double>(block[i + i * n].imag()) + (i >= split ? frequencies[k] : 0);
            const auto extrema = std::minmax_element(imag.begin(), imag.end());
            const double center = static_cast<double>(*extrema.first / 2 + *extrema.second / 2);
            auto centered = block;
            for (std::size_t i = 0; i < n; ++i) {
                const double value = static_cast<double>(imag[i] - center);
                if (!std::isfinite(value) || (rt.fp32 && std::abs(value) > std::numeric_limits<float>::max()))
                    return;
                centered[i + i * n].imag(value);
            }
            prepared.push_back(rt.upload(n, n, centered.data()));
            centers.push_back(center);
        }
        source = rt.indices(inputs);
        target = rt.indices(outputs);
        transfer_index = rt.indices(transfer);
        feed_blocks = std::move(prepared);
        carriers = std::move(centers);
    }

    Endpoint endpoint(double duration) {
        for (std::size_t i = 0; i < cache.size(); ++i) {
            if (cache[i].duration == duration) {
                auto result = cache[i];
                std::rotate(cache.begin() + i, cache.begin() + i + 1, cache.end());
                return result;
            }
        }
        auto& rt = *runtime;
        Endpoint result{duration, {}, {}};
        if (!diagonal.empty()) {
            std::vector<Complex> factors(dim * dim);
            for (std::size_t i = 0; i < dim; ++i)
                factors[i + i * dim] = std::exp(diagonal[i] * duration);
            result.base = rt.upload(dim, dim, factors.data());
            check_finite(rt, result.base);
        } else if (base.storage) {
            result.base = exponential(rt, base, duration);
        }
        if (!feed_blocks.empty()) {
            // The off-diagonal block of this exponential is the convolution
            // with the harmonic drive, including at shifted spectral coincidences.
            for (std::size_t i = 0; i < feed_blocks.size(); ++i) {
                auto transfer = rt.empty(target.size, source.size);
                rt.gather(transfer, exponential(rt, feed_blocks[i], duration), transfer_index, false);
                rt.linear(transfer, {transfer}, {phase(carriers[i], duration)});
                result.transfer.push_back(std::move(transfer));
            }
        }
        if (cache_capacity) {
            if (cache.size() == cache_capacity)
                cache.erase(cache.begin());
            cache.push_back(result);
        }
        return result;
    }

    Array exact(const Array& state, double start, double duration) {
        auto& rt = *runtime;
        const auto propagator = endpoint(duration);
        auto out = rt.empty(state.rows, state.cols);
        if (propagator.base.storage)
            rt.gemm(out, propagator.base, state, false, false, 1, 0);
        else
            copy_to(rt, out, state);
        if (!propagator.transfer.empty()) {
            auto inputs = rt.empty(source.size, state.cols);
            auto correction = rt.empty(target.size, state.cols);
            for (std::size_t col = 0; col < state.cols; ++col) {
                auto column = inputs.view(source.size, 1, col * source.size);
                rt.gather(column, state.view(dim, 1, col * dim), source, false);
            }
            for (std::size_t i = 0; i < propagator.transfer.size(); ++i) {
                rt.gemm(correction, propagator.transfer[i], inputs, false, false,
                        phase(frequencies[i], start), i ? 1 : 0);
            }
            for (std::size_t col = 0; col < state.cols; ++col) {
                auto column = correction.view(target.size, 1, col * target.size);
                auto output = out.view(dim, 1, col * dim);
                rt.gather(column, output, target, true);
                rt.scatter(output, column, target);
            }
        }
        return out;
    }

    Array adaptive(const Array& state, Clock clock, const std::vector<Complex>& anchors = {}) {
        auto& rt = *runtime;
        if (clock.duration == 0)
            return rt.copy(state);
        if (fastest) {
            // Avoid sampling the same phase on every stage of an oversized trial step.
            clock.max_step = std::min(clock.max_step, quarter_pi / fastest);
        }
        auto matrix = rt.empty(dim, dim);
        std::vector<Array> arrays = modes;
        if (base.storage)
            arrays.push_back(base);
        std::vector<Complex> weights(arrays.size(), 1);
        double previous = std::numeric_limits<double>::quiet_NaN();
        const auto action = [&](Array& out, const Array& in, double time) {
            if (time != previous) {
                for (std::size_t i = 0; i < frequencies.size(); ++i) {
                    weights[i] = phase(frequencies[i], time);
                    if (!anchors.empty())
                        weights[i] *= anchors[i];
                }
                rt.linear(matrix, arrays, weights);
                previous = time;
            }
            rt.gemm(out, matrix, in, false, false, 1, 0);
        };
        Integrator integrator(rt, state);
        auto result = integrator.run(state, 0, clock, action, [](const Array&) { return 0.0; }).state;
        check_finite(rt, result);
        return result;
    }

    Array powered(Array power, std::uint64_t cycles, const Array& state) {
        auto& rt = *runtime;
        if (cycles > 1)
            power = rt.copy(power);
        auto out = rt.copy(state), work = rt.empty(state.rows, state.cols);
        auto square = rt.empty(dim, dim);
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

    Array periodic(const Array& state, const Clock& clock) {
        const double count = std::floor(clock.duration / period);
        if (!std::isfinite(period) || count < 4 || count > 1e9 || dim > 32)
            return {};
        const double tail = std::fma(-count, period, clock.duration);
        if (tail < 0 || tail >= period)
            return {};
        auto& rt = *runtime;
        std::vector<Complex> anchors;
        for (const auto frequency : frequencies) {
            if (count * std::abs(phase(frequency, period) - Complex(1)) > clock.rtol * 0.05)
                return {};
            anchors.push_back(phase(frequency, clock.start));
        }
        const auto id = identity(rt, dim);
        const auto endpoint = [&](double tightness) {
            const double rtol = clock.rtol * tightness / count;
            const double atol = std::max(std::numeric_limits<double>::min(), clock.atol * tightness / count);
            const Clock cycle({0, period, rtol, atol, clock.max_step}, rt);
            auto repeated = powered(adaptive(id, cycle, anchors), static_cast<std::uint64_t>(count), state);
            return adaptive(repeated, Clock({0, tail, rtol, atol, clock.max_step}, rt), anchors);
        };
        if (clock.rtol * 0.5 / count < 8 * epsilon(rt))
            return {};
        // Compare two tolerances after powering and applying the tail so the
        // check includes amplification by nonnormal or unstable period maps.
        try {
            auto coarse = endpoint(0.5), fine = endpoint(0.0625);
            auto delta = rt.empty(state.rows, state.cols);
            rt.linear(delta, {coarse, fine}, {1, -1});
            if (rt.error(coarse, fine, delta, clock.rtol, clock.atol) <= 0.25)
                return fine;
        } catch (const std::runtime_error&) {
            // A failure of the optional acceleration is not a failure of the flow.
        }
        return {};
    }
};

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes, double period) {
    if (!runtime)
        throw std::invalid_argument("linear flow requires a runtime");
    std::lock_guard lock(runtime->mutex);
    impl_ = std::make_unique<Impl>(runtime, modes, period);
}

LinearFlow::~LinearFlow() = default;

Array LinearFlow::apply(const Array& state, const Options& options) const {
    auto& impl = *impl_;
    auto& rt = *impl.runtime;
    const Clock clock(options, rt);
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("linear flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || (!impl.base.storage && impl.modes.empty()))
        return rt.copy(state);
    Array out;
    if (!impl.feed_blocks.empty() || (impl.modes.empty() && impl.dim <= exponential_limit)) {
        out = impl.exact(state, clock.start, clock.duration);
    } else if (impl.modes.empty()) {
        const auto apply = [&](Array& target, const Array& in, double scale) {
            rt.gemm(target, impl.base, in, false, false, scale, 0);
        };
        out = taylor_action(rt, state, impl.dim * rt.max_abs(impl.base), clock.duration, apply);
    } else {
        out = impl.periodic(state, clock);
    }
    if (!out.storage)
        out = impl.adaptive(state, clock);
    check_finite(rt, out);
    return out;
}

struct SparseFlow::Impl {
    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0;
    double fastest = 0, bound = 0;
    bool bounded = true;
    std::vector<std::pair<double, SparseArray>> modes;

    Impl(std::shared_ptr<Runtime> rt, std::vector<std::tuple<double, SparseArray, double>> input)
        : runtime(std::move(rt)) {
        if (!runtime)
            throw std::invalid_argument("sparse flow requires a runtime");
        modes.reserve(input.size());
        for (auto& [frequency, matrix, norm] : input) {
            if (!std::isfinite(frequency) || !std::isfinite(norm) || norm < 0 ||
                !(matrix.rows && matrix.rows == matrix.cols) || (dim && dim != matrix.rows) ||
                (matrix.entries && !matrix.storage))
                throw std::invalid_argument("sparse modes require finite frequencies, square CSR matrices and norm bounds");
            dim = matrix.rows;
            if (!matrix.entries)
                continue;
            modes.emplace_back(frequency, std::move(matrix));
            fastest = std::max(fastest, std::abs(frequency));
            bound += norm;
            bounded = bounded && norm > 0;
        }
    }

    void action(Array& out, const Array& in, double time, double scale) const {
        bool first = true;
        for (const auto& [frequency, matrix] : modes) {
            const Complex weight = frequency == 0 ? Complex(scale) : scale * phase(frequency, time);
            runtime->spmm(out, matrix, in, weight, first ? 0 : 1);
            first = false;
        }
    }
};

SparseFlow::SparseFlow(std::shared_ptr<Runtime> runtime, std::vector<std::tuple<double, SparseArray, double>> modes)
    : impl_(std::make_unique<Impl>(std::move(runtime), std::move(modes))) {}

SparseFlow::~SparseFlow() = default;

Array SparseFlow::apply(const Array& state, const Options& options) const {
    const auto& impl = *impl_;
    auto& rt = *impl.runtime;
    Clock clock(options, rt);
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("sparse flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || impl.modes.empty())
        return rt.copy(state);

    Array result;
    if (!impl.fastest && impl.bounded) {
        const auto action = [&](Array& out, const Array& in, double scale) {
            impl.action(out, in, 0, scale);
        };
        result = taylor_action(rt, state, impl.bound, clock.duration, action);
        if (!result.storage)
            result = controlled_taylor_action(rt, state, impl.bound, clock, action);
    }
    if (!result.storage) {
        if (impl.fastest)
            clock.max_step = std::min(clock.max_step, quarter_pi / impl.fastest);
        const auto action = [&](Array& out, const Array& in, double time) {
            impl.action(out, in, time, 1);
        };
        Integrator integrator(rt, state);
        result = integrator.run(state, 0, clock, action, [](const Array&) { return 0.0; }).state;
    }
    check_finite(rt, result);
    return result;
}

struct NoJumpFlow::Impl {
    struct Block {
        std::unique_ptr<LinearFlow::Impl> flow;
        Indices positions;
        Array id;
        double carrier = 0;
        std::size_t offset = 0;
        bool exact = false;
    };

    struct PeriodMap {
        double start, rtol, atol, max_step;
        std::uint64_t count;
        std::vector<std::pair<Array, Array>> blocks;
    };

    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0, compact_size = 0;
    double period, fastest = 0, driven_fastest = 0;
    double scalar_loss = -1;
    bool useful = false;
    Indices diagonal_positions;
    Array diagonal_ones, compact_identity;
    std::vector<double> diagonal_frequencies;
    std::vector<Array> diagonal_rates;
    std::vector<Block> blocks;
    std::vector<PeriodMap> period_cache;

    Impl(std::shared_ptr<Runtime> rt, const std::vector<std::pair<double, Array>>& modes, double p)
        : runtime(std::move(rt)), period(p) {
        if (!runtime || !(period > 0))
            throw std::invalid_argument("no-jump flow requires a runtime and a positive period or infinity");
        for (const auto& [w, matrix] : modes) {
            if (!std::isfinite(w) || !matrix.storage || !matrix.rows || matrix.rows != matrix.cols ||
                (dim && dim != matrix.rows))
                throw std::invalid_argument("no-jump modes require finite frequencies and matching square matrices");
            dim = matrix.rows;
            fastest = std::max(fastest, std::abs(w));
        }
        constexpr std::size_t entry_limit = 512 * 1024;
        if (!dim || dim > 192 || modes.size() > entry_limit / (dim * dim))
            return;

        auto& r = *runtime;
        std::lock_guard lock(r.mutex);
        std::map<double, std::vector<Complex>> host;
        for (const auto& [w, matrix] : modes) {
            auto entries = r.download(matrix);
            if (auto [it, inserted] = host.try_emplace(w, std::move(entries)); !inserted) {
                for (std::size_t i = 0; i < entries.size(); ++i)
                    it->second[i] += entries[i];
            }
        }

        // If A + A^dagger is one constant scalar, the original global
        // threshold already determines the waiting time without a root solve.
        const auto base = host.find(0);
        const double loss = base == host.end() ? 0 : -2 * base->second[0].real();
        bool scalar = std::isfinite(loss) && loss >= 0;
        for (const auto& [w, entries] : host) {
            const auto dual = host.find(-w);
            for (std::size_t j = 0; j < dim && scalar; ++j) {
                for (std::size_t i = 0; i < dim && scalar; ++i) {
                    const auto adjoint = dual == host.end() ? Complex{} : std::conj(dual->second[j + i * dim]);
                    scalar = entries[i + j * dim] + adjoint == Complex(w == 0 && i == j ? -loss : 0);
                }
            }
        }
        if (scalar)
            scalar_loss = loss;

        std::vector<std::size_t> parent(dim);
        std::iota(parent.begin(), parent.end(), 0);
        const auto root = [&](std::size_t i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        for (const auto& [w, entries] : host) {
            for (std::size_t j = 0; j < dim; ++j) {
                for (std::size_t i = 0; i < dim; ++i) {
                    const auto value = entries[i + j * dim];
                    if (!finite(value))
                        throw std::invalid_argument("no-jump mode matrices must be finite");
                    if (value != Complex{})
                        parent[root(i)] = root(j);
                }
            }
        }
        std::vector<std::vector<std::size_t>> connected(dim);
        for (std::size_t i = 0; i < dim; ++i)
            connected[root(i)].push_back(i);

        std::vector<std::size_t> diagonal;
        for (const auto& rows : connected) {
            const std::size_t n = rows.size();
            if (n == 0)
                continue;
            if (n == 1) {
                diagonal.push_back(rows.front());
                continue;
            }
            if (n > exponential_limit)
                return;

            Block block;
            std::vector<std::pair<double, Array>> local;
            std::vector<Index> positions;
            for (auto j : rows)
                for (auto i : rows)
                    positions.push_back(static_cast<Index>(i + j * dim));
            for (const auto& [w, entries] : host) {
                std::vector<Complex> values;
                for (auto i : positions)
                    values.push_back(entries[i]);
                if (w == 0) {
                    double low = values[0].imag(), high = low;
                    for (std::size_t i = 1; i < n; ++i) {
                        low = std::min(low, values[i + i * n].imag());
                        high = std::max(high, values[i + i * n].imag());
                    }
                    block.carrier = low / 2 + high / 2;
                    for (std::size_t i = 0; i < n; ++i)
                        values[i + i * n] -= Complex(0, block.carrier);
                }
                if (std::any_of(values.begin(), values.end(), [](Complex z) { return z != Complex{}; }))
                    local.emplace_back(w, r.upload(n, n, values.data()));
            }
            block.flow = std::make_unique<LinearFlow::Impl>(runtime, local, period);
            block.positions = r.indices(positions);
            block.id = identity(r, n);
            block.exact = block.flow->modes.empty() || !block.flow->feed_blocks.empty();
            if (!block.exact) {
                block.offset = compact_size;
                compact_size += n * n;
                driven_fastest = std::max(driven_fastest, block.flow->fastest);
            }
            blocks.push_back(std::move(block));
        }

        if (!diagonal.empty()) {
            std::vector<Index> positions;
            for (auto i : diagonal)
                positions.push_back(static_cast<Index>(i + i * dim));
            diagonal_positions = r.indices(positions);
            diagonal_ones = r.empty(diagonal.size(), 1);
            r.fill(diagonal_ones, 1);
            for (const auto& [w, entries] : host) {
                std::vector<Complex> values;
                for (auto i : positions)
                    values.push_back(entries[i]);
                if (std::any_of(values.begin(), values.end(), [](Complex z) { return z != Complex{}; })) {
                    diagonal_frequencies.push_back(w);
                    diagonal_rates.push_back(r.upload(diagonal.size(), 1, values.data()));
                }
            }
        }

        useful = !compact_size || !diagonal.empty() || blocks.size() > 1 ||
                 blocks.front().carrier != 0 || std::isfinite(period);
        if (useful && compact_size) {
            compact_identity = r.empty(compact_size, 1);
            for (const auto& block : blocks) {
                if (!block.exact) {
                    auto target = compact_identity.view(block.id.rows, block.id.cols, block.offset);
                    copy_to(r, target, block.id);
                }
            }
        }
    }

    struct Workspace {
        Impl& owner;
        bool mixed;
        Array amplitude, integral, diagonal, sandwich;
        std::vector<Complex> weights;

        Workspace(Impl& impl, bool is_mixed)
            : owner(impl), mixed(is_mixed), amplitude(impl.runtime->empty(impl.dim, impl.dim)) {
            if (owner.diagonal_positions.size) {
                integral = owner.runtime->empty(owner.diagonal_positions.size, 1);
                diagonal = owner.runtime->empty(integral.rows, 1);
                weights.resize(owner.diagonal_frequencies.size());
            }
        }

        void apply(Array& out, const Array& in, const Array& compact, double start, double duration) {
            auto& rt = *owner.runtime;
            rt.fill(amplitude, 0);
            const auto& frequencies = owner.diagonal_frequencies;
            if (owner.diagonal_positions.size) {
                if (frequencies.empty()) {
                    rt.scatter(amplitude, owner.diagonal_ones, owner.diagonal_positions);
                } else if (frequencies.size() == 1 && frequencies[0] == 0) {
                    rt.diagonal_exp(diagonal, owner.diagonal_rates.front(), owner.diagonal_ones, duration);
                    rt.scatter(amplitude, diagonal, owner.diagonal_positions);
                } else {
                    for (std::size_t i = 0; i < frequencies.size(); ++i) {
                        const double w = frequencies[i], half = w * (duration * 0.5);
                        const double scale = half == 0 ? duration : duration * (std::sin(half) / half);
                        weights[i] = scale * phase(w, start) * phase(w, duration * 0.5);
                    }
                    rt.linear(integral, owner.diagonal_rates, weights);
                    rt.diagonal_exp(diagonal, integral, owner.diagonal_ones, 1);
                    rt.scatter(amplitude, diagonal, owner.diagonal_positions);
                }
            }
            for (auto& block : owner.blocks) {
                const auto n = block.id.rows;
                auto transition = block.exact ? block.flow->exact(block.id, start, duration)
                                              : compact.view(n, n, block.offset);
                if (block.carrier != 0) {
                    auto shifted = rt.empty(n, n);
                    rt.linear(shifted, {transition}, {phase(block.carrier, duration)});
                    transition = std::move(shifted);
                }
                rt.scatter(amplitude, transition, block.positions);
            }
            if (mixed)
                apply_sandwich(rt, out, in, amplitude, amplitude, true, sandwich, 0);
            else
                rt.gemm(out, amplitude, in, false, false, 1, 0);
        }
    };

    const PeriodMap& period_map(double start, const Clock& clock, std::uint64_t count) {
        for (const auto& memo : period_cache) {
            if (memo.start == start && memo.count == count && memo.rtol == clock.rtol && memo.atol == clock.atol &&
                memo.max_step == clock.max_step)
                return memo;
        }
        PeriodMap maps{start, clock.rtol, clock.atol, clock.max_step, count, {}};
        for (auto& block : blocks) {
            if (block.exact)
                continue;
            std::vector<Complex> anchors;
            for (double w : block.flow->frequencies)
                anchors.push_back(phase(w, start));
            const auto solve = [&](double factor) {
                const double rtol = clock.rtol * factor / count;
                const double atol = std::max(std::numeric_limits<double>::min(), clock.atol * factor / count);
                return block.flow->adaptive(block.id, Clock({0, period, rtol, atol, clock.max_step}, *runtime), anchors);
            };
            maps.blocks.emplace_back(solve(0.5), solve(0.0625));
        }
        if (period_cache.size() == 4)
            period_cache.erase(period_cache.begin());
        period_cache.push_back(std::move(maps));
        return period_cache.back();
    }

    template<class Weight>
    std::pair<double, Array> periodic_prefix(Workspace& work, const Array& state, const Clock& clock,
                                            double elapsed, double threshold, Weight weight) {
        // Reuse the same monodromy for repeated preparations at the initial phase.
        // After a jump the phase is generally different, so let the localizer run.
        const double whole = std::floor(clock.duration / period);
        if (elapsed != 0 || whole < 4 || whole > 1e9)
            return {};
        const auto count = static_cast<std::uint64_t>(whole);
        std::uint64_t budget = 1;
        while (budget < count)
            budget *= 2;
        if (clock.rtol * 0.5 / budget < 8 * epsilon(*runtime))
            return {};
        for (const auto& block : blocks) {
            if (!block.exact) {
                for (double w : block.flow->frequencies) {
                    const double at_end = clock.start + whole * period;
                    if (!std::isfinite(w * period) || !std::isfinite(w * at_end) ||
                        whole * std::abs(phase(w, period) - Complex(1)) > clock.rtol * 0.05 ||
                        std::abs(phase(w, at_end) - phase(w, clock.start)) > clock.rtol * 0.125)
                        return {};
                }
            }
        }
        try {
            auto& rt = *runtime;
            // Bucket the tolerance budget so different waiting times at the
            // same starting phase normally reuse a pair of period matrices.
            const auto& memo = period_map(clock.start, clock, budget);
            auto frames = rt.empty(compact_size, 1), coarse = rt.empty(state.rows, state.cols);
            auto fine = rt.empty(state.rows, state.cols), error = rt.empty(state.rows, state.cols);
            const auto trial = [&](Array& out, std::uint64_t n, bool refined) {
                std::size_t i = 0;
                for (auto& block : blocks) {
                    if (block.exact)
                        continue;
                    const auto& pair = memo.blocks[i++];
                    auto matrix = block.flow->powered(refined ? pair.second : pair.first, n, block.id);
                    auto into = frames.view(block.id.rows, block.id.cols, block.offset);
                    copy_to(rt, into, matrix);
                }
                work.apply(out, state, frames, clock.start, double(n) * period);
            };
            std::uint64_t lo = 0, hi = count + 1, n = count;
            Array last;
            const double margin = 64 * epsilon(rt) * weight(state);
            // Only skip whole periods with both an endpoint error check and
            // survival above threshold. The crossing itself stays adaptive.
            while (n > lo && n < hi) {
                if (double(n) * period > clock.duration)
                    return {};
                trial(coarse, n, false);
                trial(fine, n, true);
                rt.linear(error, {coarse, fine}, {1, -1});
                if (!(rt.error(coarse, fine, error, clock.rtol, clock.atol) <= 0.125))
                    return {};
                const double a = weight(coarse), b = weight(fine);
                if (threshold < 0 || std::min(a, b) > threshold + 8 * std::abs(a - b) + margin) {
                    lo = n;
                    if (!last.storage)
                        last = rt.empty(state.rows, state.cols);
                    copy_to(rt, last, fine);
                } else {
                    hi = n;
                }
                n = lo + (hi - lo) / 2;
            }
            return {double(lo) * period, last};
        } catch (const std::runtime_error&) {
            return {};
        }
    }

    template<class Weight>
    Integrator::Result wait(const Array& state, bool mixed, double elapsed, Clock clock,
                            double initial_weight, double threshold, Weight weight) {
        auto& rt = *runtime;
        bool known_jump = false;
        if (scalar_loss >= 0 && threshold >= 0) {
            if (scalar_loss > 0 && threshold > 0) {
                const double logarithm = threshold >= initial_weight * 0.5
                    ? -std::log1p((threshold - initial_weight) / initial_weight)
                    : std::log(initial_weight) - std::log(threshold);
                const double delay = logarithm / scalar_loss;
                if (delay <= clock.duration - elapsed) {
                    clock.duration = elapsed + delay;
                    if (!(clock.duration > elapsed))
                        throw std::runtime_error("jump time could not be resolved at this precision");
                    known_jump = true;
                }
            }
            threshold = -1;
        }
        Workspace workspace(*this, mixed);
        auto out = rt.empty(state.rows, state.cols);
        if (!compact_size) {
            const auto exact = [&](Array& target, double duration, bool) {
                workspace.apply(target, state, {}, clock.start + elapsed, duration);
            };
            auto result = exact_wait(rt, out, elapsed, clock, initial_weight, threshold, exact, weight);
            result.jumped = result.jumped || known_jump;
            return result;
        }

        if (threshold >= 0) {
            // Survival errors are converted to time errors, which can affect
            // relative phases between fast exact blocks and driven blocks.
            clock.rtol = std::max(8 * epsilon(rt), clock.rtol * 0.125);
            clock.atol = std::max(std::numeric_limits<double>::min(), clock.atol * 0.125);
        }

        auto [prefix, advanced] = periodic_prefix(workspace, state, clock, elapsed, threshold, weight);
        const double begin = elapsed + prefix;
        const Array& input = advanced.storage ? advanced : state;
        if (begin >= clock.duration)
            return {input, clock.duration, known_jump};

        struct Driven {
            const Block& block;
            Array matrix;
            std::vector<Array> terms;
            std::vector<Complex> coefficients;
        };
        std::vector<Driven> driven;
        for (const auto& block : blocks) {
            if (block.exact)
                continue;
            auto terms = block.flow->modes;
            if (block.flow->base.storage)
                terms.push_back(block.flow->base);
            driven.push_back({block, rt.empty(block.id.rows, block.id.cols), terms,
                              std::vector<Complex>(terms.size(), 1)});
        }
        double previous = std::numeric_limits<double>::quiet_NaN();
        const auto rhs = [&](Array& slope, const Array& frames, double time) {
            for (auto& active : driven) {
                const auto& block = active.block;
                if (time != previous) {
                    for (std::size_t i = 0; i < block.flow->frequencies.size(); ++i)
                        active.coefficients[i] = phase(block.flow->frequencies[i], time);
                    rt.linear(active.matrix, active.terms, active.coefficients);
                }
                const auto n = block.id.rows;
                auto target = slope.view(n, n, block.offset);
                rt.gemm(target, active.matrix, frames.view(n, n, block.offset), false, false, 1, 0);
            }
            previous = time;
        };
        const auto reconstruct = [&](const Array& frames, double time) {
            workspace.apply(out, input, frames, clock.start + begin, time - begin);
        };
        auto local = clock;
        local.max_step = std::min(clock.max_step, quarter_pi / driven_fastest);
        Integrator integrator(rt, compact_identity);
        auto result = integrator.run(compact_identity, begin, local, rhs, [&](const Array& frames, double time) {
            reconstruct(frames, time);
            return weight(out);
        }, threshold);
        reconstruct(result.state, result.time);
        return {out, result.time, result.jumped || known_jump};
    }
};

NoJumpFlow::NoJumpFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes, double period)
    : impl_(std::make_unique<Impl>(std::move(runtime), modes, period)) {}

NoJumpFlow::~NoJumpFlow() = default;

struct Generator::Impl {
    struct Group {
        std::vector<Term> terms;
        bool timed = false;
        bool ready = false;
        Array matrix, loss;
        double time = std::numeric_limits<double>::quiet_NaN();
    };

    struct Cached {
        Flow flow;
        double duration;
        std::vector<bool> recycle;
        Array exponential;
    };

    std::shared_ptr<Runtime> runtime;
    std::vector<ScalarCallback> callbacks;
    std::vector<Group> groups;
    std::size_t dim = 0;
    bool timed = false;
    const bool verified_hamiltonian;
    bool h_checked = false;
    Vm coherent_vm, full_vm;
    Array coherent_g, full_g, hermitian_work, hermitian_delta;
    double coherent_time = std::numeric_limits<double>::quiet_NaN();
    double full_time = std::numeric_limits<double>::quiet_NaN();
    std::vector<Cached> cache;

    Impl(std::shared_ptr<Runtime> rt, const std::vector<Instruction>& code,
         std::vector<std::vector<Term>> terms, std::vector<ScalarCallback> scalar_callbacks, bool verified)
        : runtime(std::move(rt)), callbacks(std::move(scalar_callbacks)), verified_hamiltonian(verified) {
        if (!runtime)
            throw std::invalid_argument("a generator requires a runtime");
        if (terms.empty())
            terms.emplace_back();
        std::vector<bool> dynamic(code.size());
        for (std::size_t i = 0; i < code.size(); ++i) {
            const auto& ins = code[i];
            const auto operand = [&](std::int32_t arg) {
                if (arg < 0 || static_cast<std::size_t>(arg) >= i)
                    throw std::invalid_argument("invalid scalar instruction operand");
                return dynamic[arg];
            };
            if (binary(ins.op)) {
                const bool left = operand(ins.a), right = operand(ins.b);
                dynamic[i] = left || right;
            } else if (unary(ins.op)) {
                dynamic[i] = operand(ins.a);
            } else if (ins.op == Op::time) {
                dynamic[i] = true;
            } else if (ins.op == Op::callback) {
                if (ins.a < 0 || static_cast<std::size_t>(ins.a) >= callbacks.size() || !callbacks[ins.a])
                    throw std::invalid_argument("invalid scalar callback index");
                dynamic[i] = true;
            } else if (ins.op != Op::constant) {
                throw std::invalid_argument("unknown scalar instruction");
            }
        }
        groups.reserve(terms.size());
        for (auto& source : terms) {
            Group group;
            for (const auto& term : source) {
                const auto& matrix = term.matrix;
                if (!matrix.storage || !matrix.rows || matrix.rows != matrix.cols || (dim && dim != matrix.rows))
                    throw std::invalid_argument("generator terms must be square matrices of a common dimension");
                if (term.coefficient < 0 || static_cast<std::size_t>(term.coefficient) >= code.size())
                    throw std::invalid_argument("invalid term coefficient register");
                dim = matrix.rows;
                group.timed = group.timed || dynamic[term.coefficient];
            }
            timed = timed || group.timed;
            group.terms = std::move(source);
            groups.push_back(std::move(group));
        }
        coherent_vm = make_vm(code, 1);
        if (groups.size() > 1)
            full_vm = make_vm(code, groups.size());
    }

    Vm make_vm(const std::vector<Instruction>& code, std::size_t count) const {
        Vm vm;
        std::vector<bool> live(code.size());
        for (std::size_t i = 0; i < count; ++i)
            for (const auto& term : groups[i].terms)
                live[term.coefficient] = true;
        for (std::size_t i = code.size(); i-- > 0;) {
            if (!live[i])
                continue;
            const auto op = code[i].op;
            if (unary(op) || binary(op))
                live[code[i].a] = true;
            if (binary(op))
                live[code[i].b] = true;
        }
        for (std::size_t i = 0; i < code.size(); ++i) {
            if (!live[i])
                continue;
            vm.instructions.resize(i + 1, {Op::constant});
            if (code[i].op == Op::callback)
                vm.callbacks.emplace_back(i, code[i].a);
            else
                vm.instructions[i] = code[i];
        }
        return vm;
    }

    Runtime& rt() const { return *runtime; }

    bool uses_callbacks() const { return !coherent_vm.callbacks.empty() || !full_vm.callbacks.empty(); }

    void begin_operation() {
        if (!uses_callbacks())
            return;
        // Mutable user closures can produce a different result at the same time
        // in the next public operation. Keep only truly constant groups ready.
        coherent_time = full_time = std::numeric_limits<double>::quiet_NaN();
        for (auto& group : groups) {
            if (group.timed)
                group.ready = false;
        }
    }

    void ensure(Array& a) {
        if (!a.storage)
            a = rt().empty(dim, dim);
    }

    bool hermitian(const Array& h, double tolerance) {
        ensure(hermitian_work);
        ensure(hermitian_delta);
        rt().transform(hermitian_work, h, true, true);
        rt().linear(hermitian_delta, {h, hermitian_work}, {1, -1});
        const double scale = rt().max_abs(h);
        const double deviation = rt().max_abs(hermitian_delta);
        return std::isfinite(scale) && std::isfinite(deviation) &&
               deviation <= std::max(tolerance, 16 * epsilon(rt())) * (1 + scale);
    }

    bool stale(const Group& group, double time) const {
        return !group.ready || (group.timed && group.time != time);
    }

    void update_group(std::size_t i, const Vm& vm, double time) {
        auto& group = groups[i];
        if (!stale(group, time))
            return;
        group.ready = false;
        if (!i)
            h_checked = false;
        ensure(group.matrix);
        if (group.terms.empty())
            rt().fill(group.matrix, 0);
        else
            rt().series(group.matrix, group.terms, vm.registers);
        if (i) {
            ensure(group.loss);
            rt().gemm(group.loss, group.matrix, group.matrix, true, false, 1, 0);
        }
        group.time = time;
        group.ready = true;
    }

    const Array& generator(bool full, double time) {
        full = full && groups.size() > 1;
        auto& output = full ? full_g : coherent_g;
        auto& previous = full ? full_time : coherent_time;
        if (std::isfinite(previous) && (!(full ? timed : groups.front().timed) || time == previous))
            return output;
        previous = std::numeric_limits<double>::quiet_NaN();
        auto& vm = full ? full_vm : coherent_vm;
        const std::size_t count = full ? groups.size() : 1;
        bool evaluate = false;
        for (std::size_t i = 0; i < count; ++i)
            evaluate = evaluate || (!groups[i].terms.empty() && stale(groups[i], time));
        if (evaluate)
            vm.evaluate(rt(), time, callbacks);
        for (std::size_t i = 0; i < count; ++i)
            update_group(i, vm, time);
        if (!verified_hamiltonian && !h_checked) {
            if (!groups.front().terms.empty() && !hermitian(groups.front().matrix, 1e-12))
                throw std::invalid_argument("the total Hamiltonian must be finite and Hermitian");
            h_checked = true;
        }
        ensure(output);
        rt().linear(output, {groups.front().matrix}, {minus_i});
        for (std::size_t i = 1; i < count; ++i)
            rt().linear(output, {output, groups[i].loss}, {1, -0.5});
        previous = time;
        return output;
    }

    struct Action {
        Impl& impl;
        Flow flow;
        bool density;
        const std::vector<bool>& recycle;
        Array left;

        Action(Impl& owner, Flow kind, bool is_density, const std::vector<bool>& channels)
            : impl(owner), flow(kind), density(is_density), recycle(channels) {}

        bool recycles() const {
            return std::any_of(recycle.begin(), recycle.end(), [](bool value) { return value; });
        }

        void with_matrix(Array& out, const Array& in, const Array& g) {
            auto& rt = impl.rt();
            if (!density) {
                rt.gemm(out, g, in, false, false, 1, 0);
                return;
            }
            apply_density(rt, out, in, g, g, true, left, [&](auto add) {
                for (std::size_t i = 0; i < recycle.size(); ++i) {
                    if (recycle[i]) {
                        const auto& channel = impl.groups[i + 1].matrix;
                        add(channel, channel, true);
                    }
                }
            });
        }

        void operator()(Array& out, const Array& in, double time) {
            with_matrix(out, in, impl.generator(flow != Flow::coherent, time));
        }

        void sandwich(Array& out, const Array& in, const Array& matrix) {
            auto& rt = impl.rt();
            if (!density) {
                rt.gemm(out, matrix, in, false, false, 1, 0);
                return;
            }
            apply_sandwich(rt, out, in, matrix, matrix, true, left, 0);
        }
    };

    Array liouvillian(const Array& g, const std::vector<bool>& recycle) {
        auto id = identity(rt(), dim);
        auto conjugate = rt().empty(dim, dim);
        auto out = rt().empty(dim * dim, dim * dim), work = rt().empty(out.rows, out.cols);
        rt().kron(out, id, g);
        rt().transform(conjugate, g, false, true);
        rt().kron(work, conjugate, id);
        rt().linear(out, {out, work}, {1, 1});
        for (std::size_t i = 0; i < recycle.size(); ++i) {
            if (!recycle[i])
                continue;
            const auto& channel = groups[i + 1].matrix;
            rt().transform(conjugate, channel, false, true);
            rt().kron(work, conjugate, channel);
            rt().linear(out, {out, work}, {1, 1});
        }
        return out;
    }

    bool small_exponential(const Action& action) const {
        return action.recycles() ? dim <= exponential_limit / dim : dim <= exponential_limit;
    }

    Array propagator(const Action& action, double duration, bool remember) {
        for (std::size_t i = 0; i < cache.size(); ++i) {
            auto& entry = cache[i];
            if (entry.duration == duration && entry.flow == action.flow && entry.recycle == action.recycle) {
                auto result = entry.exponential;
                std::rotate(cache.begin() + i, cache.begin() + i + 1, cache.end());
                return result;
            }
        }
        const auto& g = generator(action.flow != Flow::coherent, 0);
        auto result = exponential(rt(), action.recycles() ? liouvillian(g, action.recycle) : g, duration);
        if (remember) {
            if (cache.size() == cache_limit)
                cache.erase(cache.begin());
            cache.push_back({action.flow, duration, action.recycle, result});
        }
        return result;
    }

    void small_flow(Array& out, const Array& in, Action& action, double duration, bool remember) {
        auto p = propagator(action, duration, remember);
        if (action.recycles())
            rt().gemm(out, p, in, false, false, 1, 0);
        else
            action.sandwich(out, in, p);
    }

    Array constant_action(const Array& state, Action& action, double duration) {
        if (small_exponential(action)) {
            auto out = rt().empty(state.rows, state.cols);
            small_flow(out, state, action, duration, true);
            return out;
        }

        // Bound the vectorized infinity norm without making a Liouvillian.
        const auto& g = generator(action.flow != Flow::coherent, 0);
        double bound = double(dim) * rt().max_abs(g) * (action.density ? 2 : 1);
        for (std::size_t i = 0; i < action.recycle.size(); ++i) {
            if (action.recycle[i]) {
                const double channel = double(dim) * rt().max_abs(groups[i + 1].matrix);
                bound += channel * channel;
            }
        }
        return taylor_action(rt(), state, bound, duration, [&](Array& out, const Array& in, double scale) {
            action.with_matrix(out, in, g);
            rt().linear(out, {out}, {scale});
        });
    }

    Array deterministic(const Array& state, const Clock& clock, Flow flow, const std::vector<bool>& recycle) {
        if (!state.size() || clock.duration == 0 || !dim)
            return rt().copy(state);
        Action action(*this, flow, flow == Flow::density, recycle);
        const bool static_flow = !(flow == Flow::coherent ? groups.front().timed : timed);
        Array result;
        if (static_flow)
            result = constant_action(state, action, clock.duration);
        if (!result.storage) {
            Integrator integrator(rt(), state);
            result = integrator.run(state, 0, clock, std::ref(action), [](const Array&) { return 0.0; }).state;
        }
        check_finite(rt(), result);
        return result;
    }
};

Generator::Generator(std::shared_ptr<Runtime> runtime, std::vector<Instruction> code,
                     std::vector<std::vector<Term>> groups, std::vector<ScalarCallback> callbacks,
                     bool verified_hamiltonian)
    : impl_(std::make_unique<Impl>(std::move(runtime), code, std::move(groups), std::move(callbacks),
                                  verified_hamiltonian)) {}

Generator::~Generator() = default;

bool Generator::is_static() const noexcept { return !impl_->timed; }
std::size_t Generator::dimension() const noexcept { return impl_->dim; }
std::size_t Generator::channel_count() const noexcept { return impl_->groups.size() - 1; }

bool Generator::verify_hamiltonian(double time, double tolerance) const {
    if (!std::isfinite(time) || !std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("Hamiltonian verification requires finite time and nonnegative tolerance");
    auto& impl = *impl_;
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    if (impl.groups.front().terms.empty())
        return true;
    if (impl.stale(impl.groups.front(), time)) {
        impl.coherent_vm.evaluate(impl.rt(), time, impl.callbacks);
        impl.update_group(0, impl.coherent_vm, time);
    }
    return impl.hermitian(impl.groups.front().matrix, tolerance);
}

Array Generator::constant_generator(bool no_jump) const {
    auto& impl = *impl_;
    if (no_jump ? impl.timed : impl.groups.front().timed)
        throw std::invalid_argument("a time-dependent generator has no constant amplitude matrix");
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    if (!impl.dim)
        return impl.rt().empty(0, 0);
    const auto& g = impl.generator(no_jump, 0);
    check_finite(impl.rt(), g);
    return impl.rt().copy(g);
}

Array Generator::coherent(const Array& state, const Options& options) const {
    auto& impl = *impl_;
    const Clock clock(options, impl.rt());
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("coherent propagation requires d-by-columns input");
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    check_finite(impl.rt(), state);
    return impl.deterministic(state, clock, Flow::coherent, {});
}

Array Generator::density(const Array& state, const Options& options, const std::vector<Index>& silent) const {
    auto& impl = *impl_;
    const Clock clock(options, impl.rt());
    const auto d = square_dimension(state.rows);
    if (impl.dim && d != impl.dim)
        throw std::invalid_argument("density propagation requires d*d-by-columns input");
    const auto recycle = recycle_mask(channel_count(), silent);
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    check_finite(impl.rt(), state);
    return impl.deterministic(state, clock, Flow::density, recycle);
}

Array Generator::density_action(const Array& state, double time, const std::vector<Index>& silent) const {
    auto& impl = *impl_;
    const auto d = square_dimension(state.rows);
    if (!std::isfinite(time) || (impl.dim && d != impl.dim))
        throw std::invalid_argument("density action requires finite time and d*d-by-columns input");
    const auto recycle = recycle_mask(channel_count(), silent);
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    check_finite(impl.rt(), state);
    auto out = impl.rt().empty(state.rows, state.cols);
    if (!state.cols)
        return out;
    if (!impl.dim) {
        impl.rt().fill(out, 0);
        return out;
    }
    Impl::Action action(impl, Flow::density, true, recycle);
    action(out, state, time);
    check_finite(impl.rt(), out);
    return out;
}

Array Generator::density_projected(const Array& state, const Options& options,
                                   const std::vector<Index>& active, const std::vector<Index>& silent) const {
    auto& impl = *impl_;
    auto& rt = impl.rt();
    const Clock clock(options, rt);
    const auto recycle = recycle_mask(channel_count(), silent);
    const std::size_t size = active.size(), full_size = impl.dim * impl.dim;
    if (!size || state.rows != size)
        throw std::invalid_argument("projected density requires one row per active coordinate");
    auto ordered = active;
    std::sort(ordered.begin(), ordered.end());
    if (ordered.front() < 0 || (full_size && static_cast<std::size_t>(ordered.back()) >= full_size) ||
        std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
        throw std::invalid_argument("active indices must be distinct full density coordinates");

    std::lock_guard lock(rt.mutex);
    impl.begin_operation();
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || !impl.dim)
        return rt.copy(state);
    if (size == full_size && active == ordered)
        return impl.deterministic(state, clock, Flow::density, recycle);

    constexpr std::size_t column_limit = 8;
    const bool restricted = size < full_size;
    const bool small_constant = !impl.timed && size <= exponential_limit;
    const std::size_t width = std::min(column_limit, std::max(state.cols, size));
    auto index = rt.indices(active);
    auto lifted = rt.empty(full_size, width), image = rt.empty(full_size, width);
    Impl::Action action(impl, Flow::density, true, recycle);

    std::vector<Indices> basis;
    Array ones, zeros;
    if (restricted || small_constant) {
        if (full_size > static_cast<std::size_t>(std::numeric_limits<Index>::max()) / width)
            throw std::invalid_argument("projected density basis exceeds runtime index range");
        ones = rt.empty(width, 1);
        rt.fill(ones, 1);
        if (restricted)
            zeros = rt.zeros(size, 1);
        for (std::size_t first = 0; first < size; first += width) {
            std::vector<Index> columns;
            for (std::size_t j = 0; j < std::min(width, size - first); ++j)
                columns.push_back(static_cast<Index>(j * full_size) + active[first + j]);
            basis.push_back(rt.indices(columns));
        }
    }

    const auto prove = [&](const Array& g, Array* compressed) {
        std::size_t first = 0;
        for (const auto& columns : basis) {
            const auto count = columns.size;
            auto input = lifted.view(full_size, count), output = image.view(full_size, count);
            rt.fill(input, 0);
            rt.scatter(input, ones.view(count, 1), columns);
            action.with_matrix(output, input, g);
            const double magnitude = rt.max_abs(output);
            if (!std::isfinite(magnitude))
                throw std::runtime_error("nonfinite projected density generator");
            for (std::size_t j = 0; j < count; ++j) {
                auto column = output.view(full_size, 1, j * full_size);
                if (compressed) {
                    auto target = compressed->view(size, 1, (first + j) * size);
                    rt.gather(target, column, index, false);
                }
                if (restricted)
                    rt.scatter(column, zeros, index);
            }
            if (restricted && rt.max_abs(output) != 0)
                throw std::invalid_argument("density coordinate layout is not invariant: generator leakage");
            first += count;
        }
    };

    if (small_constant) {
        auto compressed = rt.empty(size, size);
        prove(impl.generator(true, clock.left), &compressed);
        auto propagator = exponential(rt, compressed, clock.duration);
        auto out = rt.empty(size, state.cols);
        rt.gemm(out, propagator, state, false, false, 1, 0);
        check_finite(rt, out);
        return out;
    }

    double checked_time = std::numeric_limits<double>::quiet_NaN();
    const auto restricted_action = [&](Array& out, const Array& in, double time) {
        const auto& g = impl.generator(true, time);
        if (restricted && (impl.timed ? time != checked_time : !std::isfinite(checked_time))) {
            prove(g, nullptr);
            checked_time = time;
        }
        for (std::size_t first = 0; first < in.cols; first += width) {
            const auto count = std::min(width, in.cols - first);
            auto input = lifted.view(full_size, count), output = image.view(full_size, count);
            rt.fill(input, 0);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = input.view(full_size, 1, j * full_size);
                rt.scatter(column, in.view(size, 1, (first + j) * size), index);
            }
            action.with_matrix(output, input, g);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = out.view(size, 1, (first + j) * size);
                rt.gather(column, output.view(full_size, 1, j * full_size), index, false);
            }
        }
    };
    Integrator integrator(rt, state);
    auto result = integrator.run(state, 0, clock, restricted_action, [](const Array&) { return 0.0; }).state;
    check_finite(rt, result);
    return result;
}

Array Generator::once(const Array& state, const Options& options, bool mixed, UniformCallback uniform,
                      const NoJumpFlow* waiting_flow) const {
    auto& impl = *impl_;
    auto& rt = impl.rt();
    Clock clock(options, rt);
    const auto d = state.rows;
    if (!d || !state.cols || (impl.dim && d != impl.dim) || (mixed && state.cols != d))
        throw std::invalid_argument("trajectory propagation requires ket columns or a square density matrix");
    std::lock_guard lock(rt.mutex);
    impl.begin_operation();
    check_finite(rt, state);
    if (clock.duration == 0)
        return rt.copy(state);

    const auto flat = mixed ? state.view(d * d, 1) : state;
    const auto weight = [&](const Array& x) {
        const Complex w = mixed ? rt.trace(x.view(d, d)) : rt.dot(x, x);
        if (!finite(w))
            throw std::runtime_error("nonfinite trajectory weight");
        return w.real();
    };
    const auto normalize = [&](Array& out, const Array& x, double w) {
        if (!(w > 0))
            throw std::runtime_error("nonpositive trajectory weight");
        rt.linear(out, {x}, {1 / (mixed ? w : std::sqrt(w))});
        check_finite(rt, out);
    };
    const auto draw = [&]() {
        const double u = uniform ? uniform() : rt.uniform();
        if (!std::isfinite(u) || !(u >= 0 && u < 1))
            throw std::invalid_argument("trajectory random values must be in [0, 1)");
        return u;
    };

    auto* prepared = waiting_flow ? waiting_flow->impl_.get() : nullptr;
    if (prepared && (prepared->runtime.get() != &rt || (prepared->dim && prepared->dim != d)))
        throw std::invalid_argument("no-jump flow must use the trajectory runtime and amplitude dimension");
    const bool structured = prepared && prepared->useful && impl.timed && !impl.uses_callbacks() &&
                            (impl.verified_hamiltonian || !impl.groups.front().timed);
    if (structured && !impl.verified_hamiltonian)
        impl.generator(false, clock.left); // A constant H still needs its usual check.
    if (!structured && prepared && prepared->fastest)
        clock.max_step = std::min(clock.max_step, quarter_pi / prepared->fastest);

    const std::vector<bool> no_recycle;
    Impl::Action action(impl, Flow::no_jump, mixed, no_recycle);
    const bool small = impl.dim && !impl.timed && impl.small_exponential(action);
    auto coords = rt.empty(flat.rows, flat.cols);
    const auto shaped = [&](const Array& value) { return mixed ? value.view(d, d) : value; };
    if (!impl.dim) {
        normalize(coords, flat, weight(flat));
        return shaped(coords);
    }

    auto waiting = small ? rt.empty(flat.rows, flat.cols) : Array{};
    std::unique_ptr<Integrator> integrator;
    if (!small && !structured)
        integrator = std::make_unique<Integrator>(rt, flat);
    Array candidate;
    std::vector<double> probabilities(channel_count());
    Array initial = flat;
    double elapsed = 0;
    for (std::size_t jump = 0; jump < attempt_limit; ++jump) {
        const double initial_weight = weight(initial);
        if (!(initial_weight > 0))
            throw std::runtime_error("nonpositive initial trajectory weight");
        const double threshold = channel_count()
            ? std::min(std::max(draw(), std::numeric_limits<double>::min()) * initial_weight,
                       std::nextafter(initial_weight, 0.0))
            : -1;
        Integrator::Result end;
        if (structured) {
            end = prepared->wait(initial, mixed, elapsed, clock, initial_weight, threshold, weight);
        } else if (small) {
            const auto apply = [&](Array& out, double duration, bool remember) {
                impl.small_flow(out, initial, action, duration, remember);
            };
            end = exact_wait(rt, waiting, elapsed, clock, initial_weight, threshold, apply, weight);
        } else {
            end = integrator->run(initial, elapsed, clock, std::ref(action), weight, threshold);
        }
        if (!end.jumped) {
            normalize(coords, end.state, weight(end.state));
            return shaped(coords);
        }
        if (!(end.time > elapsed))
            throw std::runtime_error("jump time could not be resolved at this precision");

        impl.generator(true, clock.at(end.time));
        if (!candidate.storage)
            candidate = rt.empty(flat.rows, flat.cols);
        double total = 0;
        std::size_t chosen = 0;
        for (std::size_t i = 0; i < channel_count(); ++i) {
            action.sandwich(candidate, end.state, impl.groups[i + 1].matrix);
            const double p = weight(candidate);
            if (p < -std::max(1e-12, 16 * epsilon(rt)))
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
        action.sandwich(candidate, end.state, impl.groups[chosen + 1].matrix);
        normalize(coords, candidate, probabilities[chosen]);
        if (end.time >= clock.duration)
            return shaped(coords);
        initial = coords;
        elapsed = end.time;
    }
    throw std::runtime_error("propagation exceeded the trajectory jump limit");
}

} // namespace hb
