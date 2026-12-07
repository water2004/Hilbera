#pragma once

#include "runtime/runtime.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <functional>
#include <utility>

namespace hb {

// The caller holds the runtime mutex.
Array exponential(Runtime& runtime, const Array& matrix, double scale = 1);
// Number of GEMMs in the same scaled polynomial used by exponential().
int dense_exponential_products(bool fp32, double log2_norm);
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

struct ActionPolynomial {
    std::size_t steps = 0;
    int degree = 0;
    double chebyshev_width = 0; // zero selects the Taylor basis
};

// A forward error budget for the exponential of a contraction generator.
ActionPolynomial contractive_scale(double norm_times_duration, double rtol, bool fp32);

using ScaledAction = std::function<void(Array&, const Array&, double)>;

class TaylorStep {
public:
    TaylorStep(Runtime& runtime, const Array& state);
    void apply(Array& out, const Array& in, double duration, int degree, const ScaledAction& action);

private:
    Runtime& runtime_;
    Array term_, work_;
};

// Enclose the numerical range and bound the growth of its exponential.
struct FieldExtents {
    double real = 0, imag = 0;
    // ||exp(tA)||_2 <= min(exp(t*log_norm), semigroup_cap).
    double log_norm = std::numeric_limits<double>::infinity();
    double semigroup_cap = std::numeric_limits<double>::infinity();

    static FieldExtents contraction() { return {0, 0, 0, 1}; }
    static FieldExtents trace_contraction(std::size_t dimension) {
        // ||X||_F <= ||X||_trace <= sqrt(d) ||X||_F for d-by-d operators.
        return {0, 0, std::numeric_limits<double>::infinity(), std::sqrt(double(dimension))};
    }
};
ActionPolynomial action_scale(double norm_times_duration, double rtol, double epsilon);
ActionPolynomial action_polynomial(double bound, FieldExtents field, double duration,
                                   double rtol, double epsilon);

struct KrylovPlan {
    std::size_t basis;
    double cycles;
};

Array polynomial_action(Runtime& rt, const Array& state, double duration, const ScaledAction& apply,
                        ActionPolynomial polynomial);

KrylovPlan krylov_plan(std::size_t rows, double entries_per_row, double rtol, double polynomial_products);

// The count is the prefix of RHS columns accepted before polynomial work became cheaper.
std::pair<Array, std::size_t> krylov_action(Runtime& rt, const Array& state, double bound, double duration,
                                           const ScaledAction& apply, double rtol, double atol, KrylovPlan plan,
                                           FieldExtents field = {});

Array exponential_action(Runtime& rt, const Array& state, double bound, double duration,
                         const ScaledAction& apply, double rtol, double atol,
                         double entries_per_row = -1, FieldExtents field = {});

} // namespace hb
