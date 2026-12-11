#pragma once

#include "operator_action.hpp"

#include <tuple>

namespace hb {

// Each column represents one vectorized active block. The caller holds runtime.mutex.
Array kraus_columns(Runtime& runtime, const std::vector<OperatorAction>& kraus, const Array& state);
Array bilateral_columns(Runtime& runtime, const OperatorAction& left, const OperatorAction& adjoint_right,
                        const Array& state);
Array kraus_action(Runtime& runtime, const std::vector<OperatorAction>& kraus, const Array& rho);
// Shared outcome selection for every exact state representation. Caller holds
// runtime.mutex; preparing or checking probabilities consumes no random draw.
std::size_t sample_outcome(Runtime& runtime, const std::vector<double>& weights,
                           double draw, double tolerance);
// Shared physical check after a rare mixed branch has been normalized.
void validate_conditional_density(Runtime& runtime, const Array& state, double tolerance);

class Measurement {
public:
    Measurement(std::shared_ptr<Runtime> engine, std::vector<std::vector<OperatorAction>> groups,
                double tolerance, std::size_t spectators = 1, bool verified_complete = false);
    std::vector<std::tuple<double, Array, bool>> outcomes(const Array& state, bool pure, double input_tol);
    std::tuple<std::size_t, Array, bool> sample(const Array& state, bool pure, double draw, double input_tol);
    void validate_mixed(const Array& state, double tolerance) const;

private:
    struct Branch {
        double probability;
        Array value;
        bool pure;
    };

    struct TracePlan {
        std::size_t active_dim;
        Indices indices;
        Array diagonal, ones;
    };

    Complex mixed_trace(const Array& value, std::size_t d);
    std::vector<Branch> probabilities(const Array& state, bool pure, double input_tol);
    void normalize(Branch& branch, bool input_pure);

    std::shared_ptr<Runtime> runtime_;
    std::vector<std::vector<OperatorAction>> groups_;
    double tol_;
    std::size_t spectators_, input_dim_ = 0;
    std::vector<TracePlan> trace_plans_;
};

} // namespace hb
