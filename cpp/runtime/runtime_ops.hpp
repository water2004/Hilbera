#pragma once

#include "runtime.hpp"

#include <limits>

namespace hb::runtime_ops {

inline double storage_epsilon(const Runtime& rt) {
    return rt.fp32 ? std::numeric_limits<float>::epsilon() : std::numeric_limits<double>::epsilon();
}

// The caller holds the runtime mutex.
void check_finite(Runtime& runtime, const Array& value);
Array identity(Runtime& runtime, std::size_t dimension);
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
