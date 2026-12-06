#pragma once

#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace hb {

namespace measurement_detail {

inline std::size_t extent(std::size_t a, std::size_t b) {
    if (b && a > (std::numeric_limits<std::size_t>::max)() / b)
        throw std::overflow_error("measurement array size overflow");
    return a * b;
}

} // namespace measurement_detail

// Each column represents one vectorized active block. The caller holds runtime.mutex.
inline Array kraus_columns(Runtime& runtime, const std::vector<Array>& kraus, const Array& state) {
    using measurement_detail::extent;
    if (kraus.empty() || !kraus.front().rows || !kraus.front().cols)
        throw std::invalid_argument("a Kraus group cannot be empty");
    const auto n = kraus.front().cols, d = kraus.front().rows;
    const auto in_stride = extent(n, n), left_stride = extent(d, n), out_stride = extent(d, d);
    if (state.rows != in_stride)
        throw std::invalid_argument("Kraus input must have one vectorized active block per column");
    for (const auto& k : kraus)
        if (!k.storage || k.cols != n || k.rows != d)
            throw std::invalid_argument("incompatible local Kraus shapes");

    const auto count = state.cols;
    extent(in_stride, count);
    extent(left_stride, count);
    extent(out_stride, count);
    auto result = runtime.empty(out_stride, count);
    if (!count) return result;
    auto scratch = runtime.empty(left_stride, count);
    auto left = scratch.view(d, n), target = result.view(d, d);
    const auto rho = state.view(n, n);
    for (std::size_t i = 0; i < kraus.size(); ++i) {
        const auto& k = kraus[i];
        runtime.gemm_batch(left, k, rho, false, false, 1, 0, count, left_stride, 0, in_stride);
        runtime.gemm_batch(target, left, k, false, true, 1, i == 0 ? 0 : 1,
                           count, out_stride, left_stride, 0);
    }
    return result;
}

class Measurement {
public:
    Measurement(std::shared_ptr<Runtime> engine, std::vector<std::vector<Array>> groups,
                double tolerance, std::size_t spectators = 1)
        : runtime_(std::move(engine)), groups_(std::move(groups)), tol_(tolerance), spectators_(spectators) {
        if (!runtime_ || !spectators_ || !std::isfinite(tol_) || tol_ < 0)
            throw std::invalid_argument("invalid measurement configuration");
        if (groups_.empty() || groups_.front().empty() || !groups_.front().front().cols)
            throw std::invalid_argument("an instrument requires nonempty Kraus groups");
        input_dim_ = groups_.front().front().cols;
        for (const auto& group : groups_) {
            if (group.empty() || !group.front().rows)
                throw std::invalid_argument("an instrument requires nonempty Kraus groups");
            for (const auto& k : group)
                if (!k.storage || k.cols != input_dim_ || k.rows != group.front().rows)
                    throw std::invalid_argument("incompatible local Kraus shapes");
        }

        std::lock_guard lock(runtime_->mutex);
        const auto n = input_dim_;
        check_index_extent(measurement_detail::extent(n, n));
        auto defect = runtime_->zeros(n, n);
        std::vector<Index> diagonal(n);
        for (std::size_t i = 0; i < n; ++i) diagonal[i] = static_cast<Index>(i * (n + 1));
        auto negative_identity = runtime_->empty(n, 1);
        runtime_->fill(negative_identity, -1);
        runtime_->scatter(defect, negative_identity, runtime_->indices(diagonal));
        for (const auto& group : groups_)
            for (const auto& k : group)
                runtime_->gemm(defect, k, k, true, false, 1, 1);
        if (runtime_->max_abs(defect) > (runtime_->fp32 ? tol_ : 1e-10))
            throw std::invalid_argument("incomplete instrument: the sum of K^dagger K must equal identity");
    }

    std::vector<std::tuple<double, Array, bool>> outcomes(const Array& state, bool pure) {
        std::lock_guard lock(runtime_->mutex);
        auto branches = probabilities(state, pure);
        std::vector<std::tuple<double, Array, bool>> result;
        result.reserve(branches.size());
        for (auto& branch : branches) {
            normalize(branch, pure);
            result.emplace_back(branch.probability, std::move(branch.value), branch.pure);
        }
        return result;
    }

    std::tuple<std::size_t, Array, bool> sample(const Array& state, bool pure, double draw) {
        std::lock_guard lock(runtime_->mutex);
        auto branches = probabilities(state, pure);
        double total = 0;
        for (const auto& branch : branches) total += branch.probability;
        const double threshold = (draw < 0 ? runtime_->uniform() : draw) * total;
        double cumulative = 0;
        std::size_t index = 0, last = branches.size();
        for (; index < branches.size(); ++index) {
            if (branches[index].probability > 0) last = index;
            cumulative += branches[index].probability;
            if (threshold < cumulative) break;
        }
        if (index == branches.size()) index = last;
        auto& branch = branches.at(index);
        normalize(branch, pure);
        return {index, std::move(branch.value), branch.pure};
    }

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

    static void check_index_extent(std::size_t size) {
        if (size && size - 1 > static_cast<std::size_t>((std::numeric_limits<Index>::max)()))
            throw std::overflow_error("measurement index exceeds int64");
    }

    Complex mixed_trace(const Array& value, std::size_t d) {
        using measurement_detail::extent;
        if (spectators_ == 1) return runtime_->trace(value);
        auto plan = std::find_if(trace_plans_.begin(), trace_plans_.end(),
                                 [d](const TracePlan& p) { return p.active_dim == d; });
        if (plan == trace_plans_.end()) {
            check_index_extent(value.size());
            const auto size = extent(d, spectators_);
            const auto stride = extent(d, d);
            std::vector<Index> diagonal(size);
            // A column is one active block; only equal spectator pairs contribute to the trace.
            for (std::size_t s = 0; s < spectators_; ++s)
                for (std::size_t i = 0; i < d; ++i)
                    diagonal[i + s * d] = static_cast<Index>(i * (d + 1) + s * (spectators_ + 1) * stride);
            TracePlan prepared{d, runtime_->indices(diagonal), runtime_->empty(size, 1),
                               runtime_->empty(size, 1)};
            runtime_->fill(prepared.ones, 1);
            trace_plans_.push_back(std::move(prepared));
            plan = trace_plans_.end() - 1;
        }
        runtime_->gather(plan->diagonal, value, plan->indices, false);
        return runtime_->dot(plan->ones, plan->diagonal);
    }

    std::vector<Branch> probabilities(const Array& state, bool pure) {
        using measurement_detail::extent;
        const auto rows = !pure && spectators_ != 1 ? extent(input_dim_, input_dim_) : input_dim_;
        const auto cols = pure ? spectators_ : spectators_ == 1 ? input_dim_ : extent(spectators_, spectators_);
        if (state.rows != rows || state.cols != cols)
            throw std::invalid_argument("measurement state shape does not match active and spectator dimensions");
        extent(rows, cols);
        std::vector<Branch> branches;
        branches.reserve(groups_.size());
        double total = 0;
        for (const auto& group : groups_) {
            const auto d = group.front().rows;
            Branch branch{0, {}, pure && group.size() == 1};
            if (!pure) {
                const auto blocks = spectators_ == 1 ? state.view(state.size(), 1) : state;
                branch.value = kraus_columns(*runtime_, group, blocks);
                if (spectators_ == 1) branch.value = branch.value.view(d, d);
                const auto weight = mixed_trace(branch.value, d);
                if (!std::isfinite(weight.real()) || !std::isfinite(weight.imag()) ||
                    std::abs(weight.imag()) > tol_ || weight.real() < -tol_)
                    throw std::invalid_argument("invalid measurement probability");
                branch.probability = std::max(weight.real(), 0.0);
            } else if (branch.pure) {
                extent(d, spectators_);
                branch.value = runtime_->empty(d, spectators_);
                runtime_->gemm(branch.value, group.front(), state, false, false, 1, 0);
                branch.probability = runtime_->dot(branch.value, branch.value).real();
            } else {
                // Each local result occupies one active-fast column of the coarse Kraus stack.
                const auto joint_dim = extent(d, spectators_);
                extent(joint_dim, group.size());
                branch.value = runtime_->empty(joint_dim, group.size());
                for (std::size_t i = 0; i < group.size(); ++i) {
                    auto local = branch.value.view(d, spectators_, i * joint_dim);
                    runtime_->gemm(local, group[i], state, false, false, 1, 0);
                }
                branch.probability = runtime_->dot(branch.value, branch.value).real();
            }
            if (!std::isfinite(branch.probability) || branch.probability < 0)
                throw std::invalid_argument("invalid measurement probability");
            total += branch.probability;
            branches.push_back(std::move(branch));
        }
        if (std::abs(total - 1) > tol_)
            throw std::invalid_argument("measurement probabilities do not sum to one");
        return branches;
    }

    void normalize(Branch& branch, bool input_pure) {
        if (branch.probability == 0) return;
        const double weight = input_pure ? std::sqrt(branch.probability) : branch.probability;
        const double max_scale = runtime_->fp32 ? std::numeric_limits<float>::max()
                                               : std::numeric_limits<double>::max();
        if (weight < 1 / max_scale) {
            const double scale = 1 / std::sqrt(weight);
            runtime_->linear(branch.value, {branch.value}, {scale});
            runtime_->linear(branch.value, {branch.value}, {scale});
        } else {
            runtime_->linear(branch.value, {branch.value}, {1 / weight});
        }
        if (input_pure && !branch.pure) {
            // Only the requested branch needs a mixture. Normalize its
            // amplitudes first, so very small probabilities are not squared
            // into low-precision density storage.
            const auto n = branch.value.rows;
            measurement_detail::extent(n, n);
            auto density = runtime_->empty(n, n);
            runtime_->gemm(density, branch.value, branch.value, false, true, 1, 0);
            branch.value = std::move(density);
        }
    }

    std::shared_ptr<Runtime> runtime_;
    std::vector<std::vector<Array>> groups_;
    double tol_;
    std::size_t spectators_, input_dim_ = 0;
    std::vector<TracePlan> trace_plans_;
};

} // namespace hb
