#include "runtime_ops.hpp"

#include <cmath>

namespace hb::runtime_ops {

void check_finite(Runtime& runtime, const Array& value) {
    if (value.size() && !std::isfinite(runtime.max_abs(value)))
        throw std::runtime_error("propagation encountered a nonfinite array");
}

Array identity(Runtime& runtime, std::size_t dimension) {
    auto result = runtime.zeros(dimension, dimension);
    auto one = runtime.empty(dimension, 1);
    runtime.fill(one, 1);
    std::vector<Index> diagonal(dimension);
    for (std::size_t i = 0; i < dimension; ++i)
        diagonal[i] = static_cast<Index>(i * (dimension + 1));
    runtime.scatter(result, one, runtime.indices(diagonal));
    return result;
}

Array scratch_view(Runtime& runtime, Array& storage, std::size_t rows, std::size_t cols) {
    if (!storage.storage || storage.size() < rows * cols)
        storage = runtime.empty(rows, cols);
    return storage.view(rows, cols);
}

Array product(Runtime& runtime, const Array& a, const Array& b, bool ad, bool bd) {
    if ((ad ? a.rows : a.cols) != (bd ? b.cols : b.rows))
        throw std::invalid_argument("incompatible matrix product");
    auto out = runtime.empty(ad ? a.cols : a.rows, bd ? b.rows : b.cols);
    runtime.gemm(out, a, b, ad, bd, 1, 0);
    return out;
}

Array combination(Runtime& runtime, const std::vector<Array>& values, const std::vector<Complex>& weights) {
    if (values.empty() || weights.size() != values.size())
        throw std::invalid_argument("one weight is required for each array");
    auto out = runtime.empty(values[0].rows, values[0].cols);
    for (const auto& a : values)
        if (a.rows != out.rows || a.cols != out.cols)
            throw std::invalid_argument("array shapes do not agree");
    runtime.linear(out, values, weights);
    return out;
}

Array placed(Runtime& runtime, const std::vector<Array>& arrays, const std::vector<Indices>& indices,
             std::size_t rows, std::size_t cols) {
    if (arrays.size() != indices.size())
        throw std::invalid_argument("one index set is required for each block");
    auto out = runtime.zeros(rows, cols);
    for (std::size_t i = 0; i < arrays.size(); ++i) {
        if (arrays[i].size() != indices[i].size)
            throw std::invalid_argument("scatter index count must match the input size");
        runtime.scatter(out, arrays[i], indices[i]);
    }
    return out;
}

namespace {

Array adjoint(Runtime& r, const Array& a) {
    auto out = r.empty(a.cols, a.rows);
    r.transform(out, a, true, true);
    return out;
}

} // namespace

Array normalized(Runtime& r, const Array& a, bool pure, double budget) {
    if (pure) {
        const double weight = r.dot(a, a).real();
        if (!std::isfinite(weight) || weight <= 0 || std::abs(weight - 1) > budget)
            throw std::runtime_error("integration lost ket normalization; tighten solver tolerances");
        return combination(r, {a}, {1 / std::sqrt(weight)});
    }
    const auto mass = r.trace(a);
    const auto dual = adjoint(r, a);
    if (!std::isfinite(std::abs(mass)) || mass.real() <= 0 || std::abs(mass - 1.0) > budget ||
        r.max_abs(combination(r, {a, dual}, {1, -1})) > budget)
        throw std::runtime_error("integration lost density normalization or Hermiticity; tighten solver tolerances");
    const double s = 0.5 / mass.real();
    return combination(r, {a, dual}, {s, s});
}

void validate(Runtime& r, const Array& a, bool pure, bool positivity, double tol) {
    if (pure) {
        const double weight = r.dot(a, a).real();
        if (!std::isfinite(weight) || std::abs(weight - 1) > tol)
            throw std::invalid_argument("state ket must have unit norm");
    } else {
        const auto dual = adjoint(r, a);
        if (r.max_abs(combination(r, {a, dual}, {1, -1})) > tol)
            throw std::invalid_argument("density must be Hermitian");
        const auto mass = r.trace(a);
        if (!std::isfinite(std::abs(mass)) || std::abs(mass - 1.0) > tol)
            throw std::invalid_argument("density must have trace one");
        if (positivity && r.lowest_eigenvalue(combination(r, {a, dual}, {0.5, 0.5})) < -tol)
            throw std::invalid_argument("density must be positive semidefinite");
    }
}

Array full(Runtime& r, std::size_t rows, std::size_t cols, Complex value) {
    auto out = r.empty(rows, cols);
    r.fill(out, value);
    return out;
}

Array transform(Runtime& r, const Array& a, bool transpose, bool conjugate) {
    auto out = r.empty(transpose ? a.cols : a.rows, transpose ? a.rows : a.cols);
    r.transform(out, a, transpose, conjugate);
    return out;
}

Array kron(Runtime& r, const Array& a, const Array& b) {
    auto out = r.empty(a.rows * b.rows, a.cols * b.cols);
    r.kron(out, a, b);
    return out;
}

Array join_columns(Runtime& r, std::size_t rows, const std::vector<Array>& values) {
    if (values.size() == 1 && values[0].rows == rows)
        return values[0];
    std::size_t columns = 0;
    for (const auto& a : values) {
        if (a.rows != rows) throw std::invalid_argument("column batches have different row counts");
        columns += a.cols;
    }

    auto out = r.empty(rows, columns);
    std::size_t first = 0;
    for (const auto& a : values) {
        auto part = out.view(rows, a.cols, first);
        r.linear(part, {a}, {1});
        first += a.size();
    }
    return out;
}

Array gather(Runtime& r, const Array& a, const Indices& ix, std::size_t rows, std::size_t cols) {
    if (ix.size != rows * cols)
        throw std::invalid_argument("gather result shape does not match index count");
    auto out = r.empty(rows, cols);
    r.gather(out, a, ix, false);
    return out;
}

Array partial_sum(Runtime& r, const Array& a, const Indices& ix, std::size_t rows,
                  std::size_t cols, std::size_t terms) {
    if (ix.size != rows * cols * terms)
        throw std::invalid_argument("contraction shape does not match indices");
    auto out = r.empty(rows, cols);
    r.partial_sum(out, a, ix, terms);
    return out;
}

Array spmm(Runtime& r, const SparseArray& a, const Array& b) {
    if (a.cols != b.rows)
        throw std::invalid_argument("incompatible sparse matrix product");

    auto out = r.empty(a.rows, b.cols);
    r.spmm(out, a, b, 1, 0);
    return out;
}

Array diagonal_exp(Runtime& r, const Array& rates, const Array& state, double duration) {
    if (rates.cols != 1 || rates.rows != state.rows || !std::isfinite(duration))
        throw std::invalid_argument("diagonal generator and state shapes do not match");

    auto out = r.empty(state.rows, state.cols);
    r.diagonal_exp(out, rates, state, duration);
    return out;
}

Complex dot(Runtime& r, const Array& a, const Array& b) {
    if (a.size() != b.size()) throw std::invalid_argument("inner product shape mismatch");
    return r.dot(a, b);
}

Complex trace(Runtime& r, const Array& a) {
    if (a.rows != a.cols) throw std::invalid_argument("trace requires a square operator");
    return r.trace(a);
}

} // namespace hb::runtime_ops
