#include "operator_action.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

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
        case Kind::blocks:
            apply_blocks(rt, out, in, dual, scratch, child, alpha);
            return;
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

    void apply_blocks(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch, Scratch& child,
                      Complex alpha) const {
        const bool split_input = dual ? split_rows : split_cols;
        const bool split_output = dual ? split_cols : split_rows;
        const auto width = runtime_ops::batch_width(rt, std::max(in.rows, out.rows), in.cols);
        for (std::size_t begin = 0; begin < in.cols; begin += width) {
            const auto count = std::min(width, in.cols - begin);
            const auto batch = in.view(in.rows, count, begin * in.rows);
            auto target = out.view(out.rows, count, begin * out.rows);
            const auto block = [&](const Data& op, std::size_t src, std::size_t dst, bool add) {
                const auto n = op.input(dual), d = op.output(dual);
                auto x = batch;
                if (split_input && count == 1) {
                    x = batch.view(n, 1, src);
                } else if (split_input) {
                    x = scratch_view(rt, scratch.input, n, count);
                    rt.copy_rows(x, 0, batch, src, n);
                }
                const bool pack = split_output && count > 1;
                auto y = pack || add ? scratch_view(rt, scratch.output, d, count)
                                     : target.view(d, count, dst);
                op.apply(rt, y, x, dual, child, alpha);
                if (pack)
                    rt.copy_rows(target, dst, y, 0, d);
                else if (add)
                    rt.linear(target, {target, y}, {1, 1});
            };
            block(*first, 0, 0, false);
            block(*second, split_input ? first->input(dual) : 0, split_output ? first->output(dual) : 0,
                  !split_output);
        }
    }

    void apply_tensor(Runtime& rt, Array& out, const Array& in, bool dual, Scratch& scratch, Scratch& child,
                      Complex alpha) const {
        const auto a = first->input(dual), b = second->input(dual);
        const auto p = first->output(dual), q = second->output(dual);
        const auto middle = product(a, q), largest = std::max(middle, out.rows);
        const auto width = runtime_ops::batch_width(rt, largest, in.cols);
        auto transposed = scratch_view(rt, scratch.input, middle, width);
        auto operated = scratch_view(rt, scratch.output, largest, width);
        // Fast-to-slow axes (q,a,count) -> (a,count,q). After A acts on
        // the contiguous a axis, rotate (p,count,q) back to (q,p,count).
        for (std::size_t begin = 0; begin < in.cols; begin += width) {
            const auto count = std::min(width, in.cols - begin);
            auto current = operated.view(q, a * count);
            second->apply(rt, current, in.view(b, a * count, begin * in.rows), dual, child);
            auto packed = transposed.view(a, q * count);
            runtime_ops::transpose_view(rt, packed, current, q, false);
            auto next = operated.view(p, q * count);
            first->apply(rt, next, packed, dual, child, alpha);
            auto target = out.view(q, p * count, begin * out.rows);
            runtime_ops::transpose_view(rt, target, next, p * count, false);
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
        const auto width = runtime_ops::batch_width(rt, rows, in.cols);
        auto gathered = scratch_view(rt, scratch.input, rows, width);
        auto operated = scratch_view(rt, scratch.output, rows, width);
        for (std::size_t begin = 0; begin < in.cols; begin += width) {
            const auto count = std::min(width, in.cols - begin);
            auto packed = gathered.view(rows, count);
            rt.copy_rows(packed, 0, in.view(rows, count, begin * rows), 0, rows, gather);
            auto batch = operated.view(local, spectators * count);
            first->apply(rt, batch, packed.view(local, spectators * count), dual, child, alpha);
            auto target = out.view(rows, count, begin * rows);
            rt.copy_rows(target, 0, batch.view(rows, count), 0, rows, restore);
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

std::size_t OperatorAction::storage_bytes(bool fp32) const {
    const std::size_t item=fp32?8:16;
    std::unordered_set<const Data*> seen;
    std::unordered_set<const void*> buffers;
    std::vector<const Data*> pending;if(data_)pending.push_back(data_.get());
    std::size_t bytes=0;
    while(!pending.empty()){
        const auto* data=pending.back();pending.pop_back();
        if(!seen.insert(data).second)continue;
        bytes+=sizeof(Data);
        for(const auto* array:{&data->matrix,&data->rates})
            if(array->storage&&buffers.insert(array->storage.get()).second)bytes+=array->size()*item;
        for(const auto* array:{&data->forward,&data->adjoint})
            if(array->storage&&buffers.insert(array->storage.get()).second)
                bytes+=array->entries*(item+sizeof(Index))+(array->rows+1)*sizeof(Index);
        for(const auto* indices:{&data->gather,&data->restore})
            if(indices->storage&&buffers.insert(indices->storage.get()).second)bytes+=indices->size*sizeof(Index);
        if(data->first)pending.push_back(data->first.get());
        if(data->second)pending.push_back(data->second.get());
    }
    return bytes;
}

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
