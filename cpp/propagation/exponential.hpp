#pragma once

#include "runtime/runtime.hpp"

#include <array>
#include <functional>

namespace hb {

// The caller holds the runtime mutex.
Array exponential(Runtime& runtime, const Array& matrix, double scale = 1);
// Guard speculative dense preparation. Explicit matrix requests own their output.
constexpr std::size_t explicit_exponential_workspace = 256 * 1024 * 1024;
bool fits_dense_exponential(const Runtime& rt, std::size_t order, std::size_t extra_matrices = 0,
                            std::size_t workspace = 8 * 1024 * 1024);

// Observe recurring requested intervals without storing propagators or
// recording random root-finder probes. Called under the generator's lock.
class RecentDurations {
public:
    bool repeated(double duration);
private:
    std::array<double, 12> durations_{};
    std::size_t next_ = 0;
};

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

TaylorScale action_scale(double norm_times_duration, double rtol, double epsilon);

struct KrylovPlan {
    std::size_t basis;
    double cycles;
};

Array polynomial_action(Runtime& rt, const Array& state, double duration, const ScaledAction& apply,
                        TaylorScale polynomial);

KrylovPlan krylov_plan(std::size_t rows, double entries_per_row, double rtol, double polynomial_products);

Array exponential_action(Runtime& rt, const Array& state, double bound, double duration,
                         const ScaledAction& apply, double rtol, double atol,
                         double entries_per_row = -1);

} // namespace hb
