#include "operator_action.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hb {
using runtime_ops::scratch_view;

namespace {

std::size_t product(std::size_t a, std::size_t b) {
    if (!a || !b || b > std::numeric_limits<std::size_t>::max() / a)
        throw std::invalid_argument("invalid tensor operator dimensions");
    return a * b;
}

std::size_t combined(std::size_t a, std::size_t b, bool split) {
    if (split && b <= std::numeric_limits<std::size_t>::max() - a)
        return a + b;
    if (!split && a == b)
        return a;
    throw std::invalid_argument("incompatible operator block dimensions");
}

} // namespace

struct OperatorAction::Data {
    enum class Kind { dense, sparse, lift, tensor, product, blocks, add, scaled, dual, identity, zero };
    Kind kind;
    std::size_t rows, cols, spectators = 0;
    bool split_rows = false, split_cols = false;
    Complex coefficient = 1;
    double norm_bound = std::numeric_limits<double>::infinity();
    Array matrix, rates;
    SparseArray forward{}, adjoint{};
    std::shared_ptr<const Data> first, second;
    Indices gather, restore;

    Data(Kind type, std::size_t nrow, std::size_t ncol) : kind(type), rows(nrow), cols(ncol) {}
    std::size_t input(bool dual) const { return dual ? rows : cols; }
    std::size_t output(bool dual) const { return dual ? cols : rows; }

    void apply(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch, Complex alpha = 1) const {
        switch (kind) {
        case Kind::dense:
            rt.gemm(out, matrix, in, dual, false, alpha, 0);
            return;
        case Kind::sparse:
            rt.spmm(out, dual ? adjoint : forward, in, alpha, 0);
            return;
        case Kind::identity:
            if (alpha == Complex{1})
                runtime_ops::copy_to(rt, out, in);
            else
                rt.linear(out, {in}, {alpha});
            return;
        case Kind::zero:
            rt.fill(out, 0);
            return;
        default:
            break;
        }
        if (!scratch.child)
            scratch.child = std::make_unique<Scratch>();
        auto& child = *scratch.child;
        switch (kind) {
        case Kind::dual:
            first->apply(rt, out, in, !dual, child, alpha);
            return;
        case Kind::scaled:
            first->apply(rt, out, in, dual, child, alpha * (dual ? std::conj(coefficient) : coefficient));
            return;
        case Kind::add: {
            first->apply(rt, out, in, dual, child, alpha);
            auto extra = scratch_view(rt, scratch.output, out.rows, out.cols);
            second->apply(rt, extra, in, dual, child, alpha);
            rt.linear(out, {out, extra}, {1, 1});
            return;
        }
        case Kind::product: {
            const auto& before = dual ? first : second;
            const auto& after = dual ? second : first;
            auto middle = scratch_view(rt, scratch.output, before->output(dual), in.cols);
            before->apply(rt, middle, in, dual, child);
            after->apply(rt, out, middle, dual, child, alpha);
            return;
        }
        case Kind::blocks: {
            const bool join_input = dual ? split_rows : split_cols;
            const bool join_output = dual ? split_cols : split_rows;
            const auto leading_in = first->input(dual), leading_out = first->output(dual);
            for (std::size_t j = 0; j < in.cols; ++j) {
                const auto x = in.view(leading_in, 1, j * in.rows);
                const auto y = in.view(second->input(dual), 1, j * in.rows + (join_input ? leading_in : 0));
                auto a = out.view(leading_out, 1, j * out.rows);
                first->apply(rt, a, x, dual, child, alpha);
                if (join_output) {
                    auto b = out.view(second->output(dual), 1, j * out.rows + leading_out);
                    second->apply(rt, b, y, dual, child, alpha);
                } else {
                    auto b = scratch_view(rt, scratch.output, leading_out, 1);
                    second->apply(rt, b, y, dual, child, alpha);
                    rt.linear(a, {a, b}, {1, 1});
                }
            }
            return;
        }
        case Kind::tensor:
            apply_tensor(rt, out, in, dual, scratch, child, alpha);
            return;
        case Kind::lift:
            apply_lift(rt, out, in, dual, scratch, child, alpha);
            return;
        default:
            throw std::logic_error("invalid operator action");
        }
    }

    static std::size_t batch_width(std::size_t entries, std::size_t columns) {
        constexpr std::size_t capacity = (8 * 1024 * 1024) / sizeof(Complex);
        return std::min({columns, std::size_t{32}, std::max(std::size_t{1}, capacity / entries)});
    }

    void apply_tensor(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch, Scratch& child,
                      Complex alpha) const {
        const auto a = first->input(dual), b = second->input(dual);
        const auto p = first->output(dual), q = second->output(dual);
        const auto middle = product(a, q), largest = std::max(middle, out.rows);
        const auto width = batch_width(largest, in.cols);
        auto transposed = scratch_view(rt, scratch.input, middle, width);
        auto operated = scratch_view(rt, scratch.output, largest, width);
        // B acts on the contiguous axis of A tensor B. Transpose each
        // intermediate column so A acts on its contiguous axis next.
        for (std::size_t begin = 0; begin < in.cols; begin += width) {
            const auto count = std::min(width, in.cols - begin);
            auto current = operated.view(q, a * count);
            second->apply(rt, current, in.view(b, a * count, begin * in.rows), dual, child);
            for (std::size_t j = 0; j < count; ++j) {
                auto target = transposed.view(a, q, j * middle);
                rt.transform(target, current.view(q, a, j * middle), true, false);
            }
            auto next = operated.view(p, q * count);
            first->apply(rt, next, transposed.view(a, q * count), dual, child, alpha);
            for (std::size_t j = 0; j < count; ++j) {
                auto target = out.view(q, p, (begin + j) * out.rows);
                rt.transform(target, next.view(p, q, j * out.rows), true, false);
            }
        }
    }

    void apply_lift(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch, Scratch& child,
                    Complex alpha) const {
        const auto local = first->rows;
        if (!gather.size) {
            auto grouped = out.view(local, spectators * in.cols);
            first->apply(rt, grouped, in.view(local, spectators * in.cols), dual, child, alpha);
            return;
        }
        const auto width = batch_width(rows, in.cols);
        auto gathered = scratch_view(rt, scratch.input, local, spectators * width);
        auto operated = scratch_view(rt, scratch.output, local, spectators * width);
        for (std::size_t begin = 0; begin < in.cols; begin += width) {
            const auto count = std::min(width, in.cols - begin);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = gathered.view(local, spectators, j * rows);
                rt.gather(column, in.view(rows, 1, (begin + j) * rows), gather, false);
            }
            auto batch = operated.view(local, spectators * count);
            first->apply(rt, batch, gathered.view(local, spectators * count), dual, child, alpha);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = out.view(rows, 1, (begin + j) * rows);
                rt.gather(column, batch.view(local, spectators, j * rows), restore, false);
            }
        }
    }
};

OperatorAction::OperatorAction(Array matrix) {
    if (!matrix.storage || !matrix.rows || !matrix.cols)
        throw std::invalid_argument("a dense operator action needs a nonempty matrix");
    auto data = std::make_shared<Data>(Data::Kind::dense, matrix.rows, matrix.cols);
    data->matrix = std::move(matrix);
    data_ = std::move(data);
}

OperatorAction::OperatorAction(SparseArray forward, SparseArray adjoint, Array diagonal_rates, double norm_bound) {
    if (!forward.storage || !adjoint.storage || !forward.rows || !forward.cols ||
        adjoint.rows != forward.cols || adjoint.cols != forward.rows)
        throw std::invalid_argument("a sparse operator action needs a CSR matrix and its adjoint");
    if (diagonal_rates.storage && (forward.rows != forward.cols || diagonal_rates.rows != forward.rows ||
                                  diagonal_rates.cols != 1))
        throw std::invalid_argument("diagonal rates must have one entry per operator coordinate");
    auto data = std::make_shared<Data>(Data::Kind::sparse, forward.rows, forward.cols);
    data->forward = std::move(forward);
    data->adjoint = std::move(adjoint);
    data->rates = std::move(diagonal_rates);
    data->norm_bound = norm_bound;
    data_ = std::move(data);
}

OperatorAction::OperatorAction(OperatorAction local, std::size_t spectators, Indices gather, Indices restore) {
    const auto dim = product(local.dimension(), spectators);
    if ((gather.size || restore.size) &&
        (!gather.storage || !restore.storage || gather.size != dim || restore.size != dim))
        throw std::invalid_argument("a lifted operator requires paired ambient permutations");
    auto data = std::make_shared<Data>(Data::Kind::lift, dim, dim);
    data->spectators = spectators;
    data->norm_bound = local.norm_bound();
    data->first = std::move(local.data_);
    data->gather = std::move(gather);
    data->restore = std::move(restore);
    data_ = std::move(data);
}

OperatorAction::OperatorAction(OperatorAction left, OperatorAction right) {
    auto data = std::make_shared<Data>(Data::Kind::tensor, product(left.rows(), right.rows()),
                                       product(left.cols(), right.cols()));
    data->first = std::move(left.data_);
    data->second = std::move(right.data_);
    data_ = std::move(data);
}

OperatorAction OperatorAction::compose(OperatorAction left, OperatorAction right) {
    if (left.cols() != right.rows())
        throw std::invalid_argument("composed operator actions need matching intermediate dimensions");
    auto data = std::make_shared<Data>(Data::Kind::product, left.rows(), right.cols());
    data->first = std::move(left.data_);
    data->second = std::move(right.data_);
    return OperatorAction(std::move(data));
}

OperatorAction OperatorAction::add(OperatorAction left, OperatorAction right) {
    if (left.rows() != right.rows() || left.cols() != right.cols())
        throw std::invalid_argument("summed operator actions need the same shape");
    auto data = std::make_shared<Data>(Data::Kind::add, left.rows(), left.cols());
    data->norm_bound = std::nextafter(left.norm_bound() + right.norm_bound(),
                                     std::numeric_limits<double>::infinity());
    data->first = std::move(left.data_);
    data->second = std::move(right.data_);
    return OperatorAction(std::move(data));
}

OperatorAction OperatorAction::blocks(OperatorAction left, OperatorAction right, bool split_rows, bool split_cols) {
    auto data = std::make_shared<Data>(Data::Kind::blocks, combined(left.rows(), right.rows(), split_rows),
                                       combined(left.cols(), right.cols(), split_cols));
    data->first = std::move(left.data_);
    data->second = std::move(right.data_);
    data->split_rows = split_rows;
    data->split_cols = split_cols;
    return OperatorAction(std::move(data));
}

OperatorAction OperatorAction::identity(std::size_t dim) {
    return OperatorAction(std::make_shared<Data>(Data::Kind::identity, dim, dim));
}

OperatorAction OperatorAction::zero(std::size_t rows, std::size_t cols) {
    return OperatorAction(std::make_shared<Data>(Data::Kind::zero, rows, cols));
}

OperatorAction OperatorAction::scaled(Complex scale) const {
    if (scale == Complex{}) return zero(rows(), cols());
    if (scale == Complex{1}) return *this;
    auto data = std::make_shared<Data>(Data::Kind::scaled, rows(), cols());
    data->first = data_;
    data->coefficient = scale;
    return OperatorAction(std::move(data));
}

OperatorAction OperatorAction::dual() const {
    auto data = std::make_shared<Data>(Data::Kind::dual, cols(), rows());
    data->first = data_;
    return OperatorAction(std::move(data));
}

std::size_t OperatorAction::rows() const noexcept { return data_ ? data_->rows : 0; }
std::size_t OperatorAction::cols() const noexcept { return data_ ? data_->cols : 0; }
std::size_t OperatorAction::dimension() const noexcept { return rows() == cols() ? rows() : 0; }

const Array* OperatorAction::dense() const noexcept {
    return data_ && data_->kind == Data::Kind::dense ? &data_->matrix : nullptr;
}

const Array* OperatorAction::diagonal_rates() const noexcept {
    return data_ && data_->rates.storage ? &data_->rates : nullptr;
}

double OperatorAction::row_work() const noexcept {
    if (data_->kind == Data::Kind::sparse)
        return double(data_->forward.entries) / data_->rows;
    return double(data_->cols);
}

double OperatorAction::norm_bound() const noexcept {
    return data_ ? data_->norm_bound : std::numeric_limits<double>::infinity();
}

void OperatorAction::apply(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch, Complex alpha) const {
    if (!data_ || in.rows != data_->input(dual) || out.rows != data_->output(dual) || out.cols != in.cols)
        throw std::invalid_argument("operator action shape does not match its input columns");
    if (in.cols)
        data_->apply(rt, out, in, dual, scratch, alpha);
}

} // namespace hb
