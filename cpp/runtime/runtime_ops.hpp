#pragma once

#include "runtime.hpp"

#include <algorithm>
#include <limits>

namespace hb::runtime_ops {

inline double storage_epsilon(const Runtime& rt) {
    return rt.fp32 ? std::numeric_limits<float>::epsilon() : std::numeric_limits<double>::epsilon();
}

// Bound temporary arrays by bytes per column, allowing one complete column.
inline std::size_t batch_width(const Runtime& rt, std::size_t entries, std::size_t columns) {
    constexpr std::size_t workspace = 8 * 1024 * 1024;
    const auto bytes = rt.fp32 ? sizeof(std::complex<float>) : sizeof(Complex);
    return std::min(columns, std::max(std::size_t{1}, workspace / bytes / entries));
}

// Transpose the whole batch by treating its fast rows as one matrix axis.
// No per-plane index table or submission is needed.
inline void transpose_view(Runtime& rt, Array& out, const Array& in, std::size_t rows, bool conjugate) {
    const auto cols = in.size() / rows;
    auto target = out.view(cols, rows);
    rt.transform(target, in.view(rows, cols), true, conjugate);
}

// The caller holds the runtime mutex.
void check_finite(Runtime& runtime, const Array& value);
Array identity(Runtime& runtime, std::size_t dimension);
// Shift the diagonal in place using O(min(rows,cols)) workspace on the same
// Runtime. Avoid allocating a full identity for residual/orthogonality checks.
void shift_diagonal(Runtime& runtime, Array& matrix, Complex value);
Array scratch_view(Runtime& runtime, Array& storage, std::size_t rows, std::size_t cols);
inline void copy_to(Runtime& runtime, Array& out, const Array& in) { runtime.linear(out, {in}, {1}); }

Array product(Runtime& runtime, const Array& a, const Array& b, bool ad, bool bd);
Array combination(Runtime& runtime, const std::vector<Array>& values, const std::vector<Complex>& weights);
Array placed(Runtime& runtime, const std::vector<Array>& arrays, const std::vector<Indices>& indices,
             std::size_t rows, std::size_t cols);
Array full(Runtime& r, std::size_t rows, std::size_t cols, Complex value);
Array transform(Runtime& r, const Array& a, bool transpose, bool conjugate);
Array kron(Runtime& r, const Array& a, const Array& b);
Array join_columns(Runtime& r, std::size_t rows, const std::vector<Array>& values);
Array gather(Runtime& r, const Array& a, const Indices& ix, std::size_t rows, std::size_t cols);
Array partial_sum(Runtime& r, const Array& a, const Indices& ix, std::size_t rows,
                  std::size_t cols, std::size_t terms);
Array spmm(Runtime& r, const SparseArray& a, const Array& b);
Array diagonal_exp(Runtime& r, const Array& rates, const Array& state, double duration);
Complex dot(Runtime& r, const Array& a, const Array& b);
Complex trace(Runtime& r, const Array& a);

} // namespace hb::runtime_ops
