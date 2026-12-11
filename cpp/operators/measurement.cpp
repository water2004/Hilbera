#include "measurement.hpp"
#include "density_ops.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace hb {

namespace {

std::size_t extent(std::size_t a, std::size_t b) {
    if (b && a > (std::numeric_limits<std::size_t>::max)() / b)
        throw std::overflow_error("measurement array size overflow");
    return a * b;
}

void check_index_extent(std::size_t size) {
    if (size && size - 1 > static_cast<std::size_t>((std::numeric_limits<Index>::max)()))
        throw std::overflow_error("measurement index exceeds int64");
}

void verify_complete(Runtime& runtime, const std::vector<std::vector<OperatorAction>>& groups,
                     std::size_t n, double tolerance) {
    std::size_t sparse_rows = 0;
    for (const auto& group : groups)
        for (const auto& k : group)
            if (!k.dense())
                sparse_rows = std::max(sparse_rows, k.rows());
    constexpr std::size_t capacity = (8 * 1024 * 1024) / sizeof(Complex);
    const auto width = std::min({n, std::size_t{32},
                                 std::max(std::size_t{1}, capacity / std::max(n, sparse_rows))});
    check_index_extent(extent(n, width));
    auto defect_storage = runtime.empty(n, width);
    auto basis_storage = sparse_rows ? runtime.empty(n, width) : Array{};
    auto applied_storage = sparse_rows ? runtime.empty(sparse_rows, width) : Array{};
    auto returned_storage = sparse_rows ? runtime.empty(n, width) : Array{};
    auto signs = runtime.empty(width, 1);
    runtime.fill(signs, sparse_rows ? 1 : -1);
    std::vector<Index> diagonal(width);
    OperatorAction::Scratch scratch;
    for (std::size_t first = 0; first < n;) {
        const auto count = std::min(width, n - first);
        diagonal.resize(count);
        for (std::size_t j = 0; j < count; ++j)
            diagonal[j] = static_cast<Index>(first + j + j * n);
        auto defect = defect_storage.view(n, count);
        auto basis = sparse_rows ? basis_storage.view(n, count) : defect;
        runtime.fill(basis, 0);
        runtime.scatter(basis, signs.view(count, 1), runtime.indices(diagonal));
        if (sparse_rows)
            runtime.linear(defect, {basis}, {-1});
        for (const auto& group : groups) {
            for (const auto& k : group) {
                // For dense K, use its contiguous column slice directly.
                if (const auto* dense = k.dense()) {
                    runtime.gemm(defect, *dense, dense->view(k.rows(), count, first * k.rows()),
                                 true, false, 1, 1);
                } else {
                    auto applied = applied_storage.view(k.rows(), count);
                    auto returned = returned_storage.view(n, count);
                    k.apply(runtime, applied, basis, false, scratch);
                    k.apply(runtime, returned, applied, true, scratch);
                    runtime.linear(defect, {defect, returned}, {1, 1});
                }
            }
        }
        if (runtime.max_abs(defect) > (runtime.fp32 ? tolerance : 1e-10))
            throw std::invalid_argument("incomplete instrument: the sum of K^dagger K must equal identity");
        first += count;
    }
}

} // namespace

std::size_t sample_outcome(Runtime& runtime, const std::vector<double>& weights,
                           double draw, double tolerance) {
    double total = 0;
    for (double weight : weights) {
        if (!std::isfinite(weight) || weight < 0)
            throw std::invalid_argument("invalid measurement probability");
        total += weight;
    }
    if (!std::isfinite(tolerance) || tolerance < 0 || !(total > 0) || std::abs(total - 1) > tolerance)
        throw std::invalid_argument("measurement probabilities do not sum to one");
    if (!std::isfinite(draw) || draw >= 1 || (draw < 0 && draw != -1))
        throw std::invalid_argument("invalid measurement draw");
    const double threshold = (draw < 0 ? runtime.uniform() : draw) * total;
    double cumulative = 0;
    std::size_t index = 0, last = weights.size();
    for (; index < weights.size(); ++index) {
        if (weights[index] > 0) last = index;
        cumulative += weights[index];
        if (threshold < cumulative) break;
    }
    return index == weights.size() ? last : index;
}

static Array sandwich_columns(Runtime& runtime, const std::vector<OperatorAction>& kraus, const Array& state,
                              const OperatorAction* different_right=nullptr) {
    if (kraus.empty() || !kraus.front().rows() || !kraus.front().cols())
        throw std::invalid_argument("a Kraus group cannot be empty");
    const auto n = kraus.front().cols(), d = kraus.front().rows();
    const auto in_stride = extent(n, n), left_stride = extent(d, n), out_stride = extent(d, d);
    if (state.rows != in_stride)
        throw std::invalid_argument("Kraus input must have one vectorized active block per column");
    for (const auto& k : kraus)
        if (k.cols() != n || k.rows() != d)
            throw std::invalid_argument("incompatible local Kraus shapes");
    if(different_right && (different_right->cols()!=n || different_right->rows()!=d || kraus.size()!=1))
        throw std::invalid_argument("bilateral factors must have matching physical matrix shapes");

    const auto count = state.cols;
    extent(in_stride, count);
    extent(out_stride, count);
    auto result = runtime.empty(out_stride, count);
    if (!count) return result;
    const auto width = runtime_ops::batch_width(runtime, std::max(left_stride, out_stride), count);
    Array left_storage, adjoint_storage, right_storage, contribution_storage;
    OperatorAction::Scratch scratch;
    for (std::size_t start = 0; start < count; start += width) {
        const auto batch = std::min(width, count - start);
        const auto rho = state.view(n, n * batch, start * in_stride);
        auto target = result.view(d, d * batch, start * out_stride);
        auto left = runtime_ops::scratch_view(runtime, left_storage, d, n * batch);
        for (std::size_t i = 0; i < kraus.size(); ++i) {
            const auto& k = kraus[i];
            const auto& right_action=different_right ? *different_right : k;
            k.apply(runtime, left, rho, false, scratch);
            if (const auto* matrix = right_action.dense()) {
                auto planes = target.view(d, d);
                runtime.gemm_batch(planes, left.view(d, n), *matrix, false, true, 1, i ? 1 : 0,
                                   batch, out_stride, left_stride, 0);
                continue;
            }
            // Reflect the complete batch, including non-Hermitian spectator
            // coherence blocks. Its n axis becomes contiguous for the second K.
            auto adjoint = runtime_ops::scratch_view(runtime, adjoint_storage, n, d * batch);
            runtime_ops::transpose_view(runtime, adjoint, left, d, true);
            auto right = runtime_ops::scratch_view(runtime, right_storage, d, d * batch);
            right_action.apply(runtime, right, adjoint, false, scratch);
            auto term = i ? runtime_ops::scratch_view(runtime, contribution_storage, d, d * batch) : target;
            runtime_ops::transpose_view(runtime, term, right, d * batch, true);
            if (i) runtime.linear(target, {target, term}, {1, 1});
        }
    }
    return result;
}

Array kraus_columns(Runtime& runtime,const std::vector<OperatorAction>& kraus,const Array& state) {
    return sandwich_columns(runtime,kraus,state);
}
Array bilateral_columns(Runtime& runtime,const OperatorAction& left,const OperatorAction& adjoint_right,
                        const Array& state) {
    return sandwich_columns(runtime,{left},state,&adjoint_right);
}

Array kraus_action(Runtime& runtime, const std::vector<OperatorAction>& kraus, const Array& rho) {
    if (kraus.empty())
        throw std::invalid_argument("a Kraus group cannot be empty");
    if (rho.rows != rho.cols)
        throw std::invalid_argument("Kraus input must be an endomorphism");
    const auto d = kraus.front().rows();
    return kraus_columns(runtime, kraus, rho.view(rho.size(), 1)).view(d, d);
}

Measurement::Measurement(std::shared_ptr<Runtime> engine, std::vector<std::vector<OperatorAction>> groups,
                         double tolerance, std::size_t spectators, bool verified_complete)
    : runtime_(std::move(engine)), groups_(std::move(groups)), tol_(tolerance), spectators_(spectators) {
    if (!runtime_ || !spectators_ || !std::isfinite(tol_) || tol_ < 0)
        throw std::invalid_argument("invalid measurement configuration");
    if (groups_.empty() || groups_.front().empty() || !groups_.front().front().cols())
        throw std::invalid_argument("an instrument requires nonempty Kraus groups");
    input_dim_ = groups_.front().front().cols();
    for (const auto& group : groups_) {
        if (group.empty() || !group.front().rows())
            throw std::invalid_argument("an instrument requires nonempty Kraus groups");
        for (const auto& k : group)
            if (k.cols() != input_dim_ || k.rows() != group.front().rows())
                throw std::invalid_argument("incompatible local Kraus shapes");
    }

    if (!verified_complete) {
        std::lock_guard lock(runtime_->mutex);
        verify_complete(*runtime_, groups_, input_dim_, tol_);
    }
}

std::vector<std::tuple<double, Array, bool>> Measurement::outcomes(const Array& state, bool pure, double input_tol) {
    std::lock_guard lock(runtime_->mutex);
    auto branches = probabilities(state, pure, input_tol);
    std::vector<std::tuple<double, Array, bool>> result;
    result.reserve(branches.size());
    for (auto& branch : branches) {
        normalize(branch, pure);
        result.emplace_back(branch.probability, std::move(branch.value), branch.pure);
    }
    return result;
}

std::tuple<std::size_t, Array, bool> Measurement::sample(const Array& state, bool pure, double draw, double input_tol) {
    std::lock_guard lock(runtime_->mutex);
    auto branches = probabilities(state, pure, input_tol);
    std::vector<double> weights;
    weights.reserve(branches.size());
    for (const auto& branch : branches) weights.push_back(branch.probability);
    const auto index = sample_outcome(*runtime_, weights, draw, std::max(tol_, input_tol));
    auto& branch = branches.at(index);
    normalize(branch, pure);
    return {index, std::move(branch.value), branch.pure};
}

void Measurement::validate_mixed(const Array& state, double tolerance) const {
    validate_conditional_density(*runtime_,state,tolerance);
}

void validate_conditional_density(Runtime& r,const Array& state,double tolerance) {
    if (!state.rows || state.rows != state.cols || !std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("invalid conditional density validation");
    std::lock_guard lock(r.mutex);
    validate_state(r, state, false, false, tolerance);
    if (state.rows == 1)
        return;

    auto hermitian = runtime_ops::transform(r, state, true, true);
    r.linear(hermitian, {state, hermitian}, {0.5, 0.5});
    {
        auto shifted = runtime_ops::identity(r, state.rows);
        r.linear(shifted, {shifted, hermitian}, {1, -1});
        // For Hermitian H, lambda_min(H) >= 1 - ||I - H||_1.
        // Allow for rounding the shift and accumulating its columns in double.
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const double storage_eps = runtime_ops::storage_epsilon(r);
        const double roundoff = 2 * storage_eps + (double(state.rows) + 4) * eps;
        if (r.one_norm(shifted) <= (1 + tolerance) * (1 - roundoff))
            return;
    }
    if (!(r.lowest_eigenvalue(hermitian) >= -tolerance))
        throw std::invalid_argument("conditional density must be positive semidefinite");
}

Complex Measurement::mixed_trace(const Array& value, std::size_t d) {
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

std::vector<Measurement::Branch> Measurement::probabilities(const Array& state, bool pure, double input_tol) {
    const auto rows = !pure && spectators_ != 1 ? extent(input_dim_, input_dim_) : input_dim_;
    const auto cols = pure ? spectators_ : spectators_ == 1 ? input_dim_ : extent(spectators_, spectators_);
    if (state.rows != rows || state.cols != cols)
        throw std::invalid_argument("measurement state shape does not match active and spectator dimensions");
    extent(rows, cols);
    std::vector<Branch> branches;
    branches.reserve(groups_.size());
    std::vector<Array> norm_inputs;
    if (pure) norm_inputs.reserve(groups_.size());
    const auto tolerance = std::max(tol_, input_tol);
    OperatorAction::Scratch scratch;
    for (const auto& group : groups_) {
        const auto d = group.front().rows();
        Branch branch{0, {}, pure && group.size() == 1};
        if (!pure) {
            const auto blocks = spectators_ == 1 ? state.view(state.size(), 1) : state;
            branch.value = kraus_columns(*runtime_, group, blocks);
            if (spectators_ == 1) branch.value = branch.value.view(d, d);
            const auto weight = mixed_trace(branch.value, d);
            if (!std::isfinite(weight.real()) || !std::isfinite(weight.imag()) ||
                std::abs(weight.imag()) > tolerance || weight.real() < -tolerance)
                throw std::invalid_argument("invalid measurement probability");
            branch.probability = std::max(weight.real(), 0.0);
        } else if (branch.pure) {
            extent(d, spectators_);
            branch.value = runtime_->empty(d, spectators_);
            group.front().apply(*runtime_, branch.value, state, false, scratch);
        } else {
            // Each local result occupies one active-fast column of the coarse Kraus stack.
            const auto joint_dim = extent(d, spectators_);
            extent(joint_dim, group.size());
            branch.value = runtime_->empty(joint_dim, group.size());
            for (std::size_t i = 0; i < group.size(); ++i) {
                auto local = branch.value.view(d, spectators_, i * joint_dim);
                group[i].apply(*runtime_, local, state, false, scratch);
            }
        }
        if (pure) norm_inputs.push_back(branch.value);
        branches.push_back(std::move(branch));
    }
    const auto weights = pure ? runtime_->squared_norms(norm_inputs) : std::vector<double>{};
    double total = 0;
    for (std::size_t i = 0; i < branches.size(); ++i) {
        auto& weight = branches[i].probability;
        if (pure) weight = weights[i];
        if (!std::isfinite(weight) || weight < 0)
            throw std::invalid_argument("invalid measurement probability");
        total += weight;
    }
    if (std::abs(total - 1) > tolerance)
        throw std::invalid_argument("measurement probabilities do not sum to one");
    return branches;
}

void Measurement::normalize(Branch& branch, bool input_pure) {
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
        extent(n, n);
        auto density = runtime_->empty(n, n);
        runtime_->gemm(density, branch.value, branch.value, false, true, 1, 0);
        branch.value = std::move(density);
    }
}

} // namespace hb
