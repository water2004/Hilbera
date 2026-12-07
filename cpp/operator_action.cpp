#include "operator_action.hpp"
#include "runtime_ops.hpp"

#include <algorithm>
#include <limits>

namespace hb {
using runtime_ops::scratch_view;

struct OperatorAction::Data {
    enum class Kind { dense, sparse, lift, tensor, product };
    Kind kind = Kind::dense;
    std::size_t dim = 0, spectators = 0;
    Array matrix, rates;
    SparseArray forward{}, adjoint{};
    std::shared_ptr<const Data> first, second;
    Indices gather, restore;

    void apply(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch) const {
        if (kind == Kind::dense) {
            rt.gemm(out, matrix, in, dual, false, 1, 0);
            return;
        }
        if (kind == Kind::sparse) {
            rt.spmm(out, dual ? adjoint : forward, in, 1, 0);
            return;
        }

        if (!scratch.child)
            scratch.child = std::make_unique<Scratch>();
        if (kind == Kind::product) {
            auto middle = scratch_view(rt, scratch.output, dim, in.cols);
            (dual ? first : second)->apply(rt, middle, in, dual, *scratch.child);
            (dual ? second : first)->apply(rt, out, middle, dual, *scratch.child);
            return;
        }

        constexpr std::size_t capacity = (8 * 1024 * 1024) / sizeof(Complex);
        const auto width = std::min({in.cols, std::size_t{32}, std::max(std::size_t{1}, capacity / dim)});
        if (kind == Kind::tensor) {
            const auto a = first->dim, b = second->dim;
            auto transposed = scratch_view(rt, scratch.input, a, b * width);
            auto operated = scratch_view(rt, scratch.output, b, a * width);
            // In kron(A, B), B has the contiguous axis. Apply A after
            // swapping the two axes of each column, then undo the swap.
            for (std::size_t begin = 0; begin < in.cols; begin += width) {
                const auto count = std::min(width, in.cols - begin);
                auto current = operated.view(b, a * count);
                second->apply(rt, current, in.view(b, a * count, begin * dim), dual, *scratch.child);
                for (std::size_t j = 0; j < count; ++j) {
                    auto target = transposed.view(a, b, j * dim);
                    rt.transform(target, current.view(b, a, j * dim), true, false);
                }
                auto next = operated.view(a, b * count);
                first->apply(rt, next, transposed.view(a, b * count), dual, *scratch.child);
                for (std::size_t j = 0; j < count; ++j) {
                    auto target = out.view(b, a, (begin + j) * dim);
                    rt.transform(target, next.view(a, b, j * dim), true, false);
                }
            }
            return;
        }

        const auto local = first->dim;
        if (!gather.size) {
            auto grouped = out.view(local, spectators * in.cols);
            first->apply(rt, grouped, in.view(local, spectators * in.cols), dual, *scratch.child);
            return;
        }
        auto gathered = scratch_view(rt, scratch.input, local, spectators * width);
        auto operated = scratch_view(rt, scratch.output, local, spectators * width);
        for (std::size_t begin = 0; begin < in.cols; begin += width) {
            const auto count = std::min(width, in.cols - begin);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = gathered.view(local, spectators, j * dim);
                rt.gather(column, in.view(dim, 1, (begin + j) * dim), gather, false);
            }
            auto batch = operated.view(local, spectators * count);
            first->apply(rt, batch, gathered.view(local, spectators * count), dual, *scratch.child);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = out.view(dim, 1, (begin + j) * dim);
                rt.gather(column, batch.view(local, spectators, j * dim), restore, false);
            }
        }
    }
};

OperatorAction::OperatorAction(Array matrix) {
    if (!matrix.storage || !matrix.rows || matrix.rows != matrix.cols)
        throw std::invalid_argument("a dense operator action requires a nonempty square matrix");
    auto data = std::make_shared<Data>();
    data->dim = matrix.rows;
    data->matrix = std::move(matrix);
    data_ = std::move(data);
}

OperatorAction::OperatorAction(SparseArray forward, SparseArray adjoint)
    : OperatorAction(std::move(forward), std::move(adjoint), {}) {}

OperatorAction::OperatorAction(SparseArray forward, SparseArray adjoint, Array diagonal_rates) {
    if (!forward.storage || !adjoint.storage || !forward.rows || forward.rows != forward.cols ||
        adjoint.rows != forward.rows || adjoint.cols != forward.cols)
        throw std::invalid_argument("a sparse operator action requires a square CSR matrix and its adjoint");
    if ((diagonal_rates.storage || diagonal_rates.rows || diagonal_rates.cols) &&
        (!diagonal_rates.storage || diagonal_rates.rows != forward.rows || diagonal_rates.cols != 1))
        throw std::invalid_argument("diagonal rates must have one entry per operator coordinate");
    auto data = std::make_shared<Data>();
    data->kind = Data::Kind::sparse;
    data->dim = forward.rows;
    data->forward = std::move(forward);
    data->adjoint = std::move(adjoint);
    data->rates = std::move(diagonal_rates);
    data_ = std::move(data);
}

OperatorAction::OperatorAction(OperatorAction local, std::size_t spectators, Indices gather, Indices restore) {
    if (!local.dimension() || !spectators || spectators > std::numeric_limits<std::size_t>::max() / local.dimension())
        throw std::invalid_argument("invalid lifted operator dimension");
    const auto dim = local.dimension() * spectators;
    if ((gather.size || restore.size) &&
        (!gather.storage || !restore.storage || gather.size != dim || restore.size != dim))
        throw std::invalid_argument("a lifted operator requires paired ambient permutations");
    auto data = std::make_shared<Data>();
    data->kind = Data::Kind::lift;
    data->dim = dim;
    data->spectators = spectators;
    data->first = std::move(local.data_);
    data->gather = std::move(gather);
    data->restore = std::move(restore);
    data_ = std::move(data);
}

OperatorAction::OperatorAction(OperatorAction left, OperatorAction right) {
    if (!left.dimension() || !right.dimension() ||
        right.dimension() > std::numeric_limits<std::size_t>::max() / left.dimension())
        throw std::invalid_argument("invalid tensor operator dimensions");
    auto data = std::make_shared<Data>();
    data->kind = Data::Kind::tensor;
    data->dim = left.dimension() * right.dimension();
    data->first = std::move(left.data_);
    data->second = std::move(right.data_);
    data_ = std::move(data);
}

OperatorAction OperatorAction::compose(OperatorAction left, OperatorAction right) {
    if (!left.dimension() || left.dimension() != right.dimension())
        throw std::invalid_argument("composed operator actions must have the same dimension");
    auto data = std::make_shared<Data>();
    data->kind = Data::Kind::product;
    data->dim = left.dimension();
    data->first = std::move(left.data_);
    data->second = std::move(right.data_);
    return OperatorAction(std::move(data));
}

std::size_t OperatorAction::dimension() const noexcept { return data_ ? data_->dim : 0; }

const Array* OperatorAction::dense() const noexcept {
    return data_ && data_->kind == Data::Kind::dense ? &data_->matrix : nullptr;
}

const Array* OperatorAction::diagonal_rates() const noexcept {
    return data_ && data_->rates.storage ? &data_->rates : nullptr;
}

void OperatorAction::apply(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch) const {
    if (!dimension() || in.rows != dimension() || out.rows != in.rows || out.cols != in.cols)
        throw std::invalid_argument("operator action shape does not match its input columns");
    if (in.cols)
        data_->apply(rt, out, in, dual, scratch);
}

} // namespace hb
