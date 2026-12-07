#include "density_ops.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>

namespace hb {

std::size_t square_dimension(std::size_t rows) {
    auto d = static_cast<std::size_t>(std::sqrt(static_cast<long double>(rows)));
    if (!d || rows % d || rows / d != d)
        throw std::invalid_argument("density coordinates must have d*d rows");
    return d;
}

void apply_diagonal_sandwich(Runtime& rt, Array& out, const Array& in, const Array& rates,
                            double duration, Array& scratch) {
    const auto d = rates.rows;
    const auto plane = d * d;
    const auto width = runtime_ops::batch_width(rt, plane, in.cols);
    for (std::size_t start = 0; start < in.cols; start += width) {
        const auto cols = d * std::min(width, in.cols - start);
        auto target = out.view(d, cols, start * plane);
        auto adjoint = runtime_ops::scratch_view(rt, scratch, d, cols);
        rt.diagonal_exp(target, rates, in.view(d, cols, start * plane), duration);
        runtime_ops::transpose_view(rt, adjoint, target, d, true);
        rt.diagonal_exp(adjoint, rates, adjoint, duration);
        runtime_ops::transpose_view(rt, target, adjoint, cols, true);
    }
}

void apply_sandwich(Runtime& rt, Array& out, const Array& in, const Array& left,
                    const Array& right, bool adjoint, Array& scratch, Complex beta) {
    if (!in.cols)
        return;
    const std::size_t d = left.rows, plane = d * d;
    const auto width = runtime_ops::batch_width(rt, plane, in.cols);
    if (scratch.size() < plane * width)
        scratch = rt.empty(plane, width);
    auto work = scratch.view(d, d);
    for (std::size_t first = 0; first < in.cols; first += width) {
        const auto count = std::min(width, in.cols - first);
        auto target = out.view(d, d, first * plane);
        auto batch = scratch.view(d, d * count);
        rt.gemm(batch, left, in.view(d, d * count, first * plane), false, false, 1, 0);
        rt.gemm_batch(target, work, right, false, adjoint, 1, beta, count, plane, plane, 0);
    }
}

Array normalized_state(Runtime& r, const Array& a, bool pure, double budget) {
    if (pure) {
        const double weight = r.dot(a, a).real();
        if (!std::isfinite(weight) || weight <= 0 || std::abs(weight - 1) > budget)
            throw std::runtime_error("integration lost ket normalization; tighten solver tolerances");
        return runtime_ops::combination(r, {a}, {1 / std::sqrt(weight)});
    }
    const auto mass = r.trace(a);
    const auto dual = runtime_ops::transform(r, a, true, true);
    if (!std::isfinite(std::abs(mass)) || mass.real() <= 0 || std::abs(mass - 1.0) > budget ||
        r.max_abs(runtime_ops::combination(r, {a, dual}, {1, -1})) > budget)
        throw std::runtime_error("integration lost density normalization or Hermiticity; tighten solver tolerances");
    const double s = 0.5 / mass.real();
    return runtime_ops::combination(r, {a, dual}, {s, s});
}

void validate_state(Runtime& r, const Array& a, bool pure, bool positivity, double tol) {
    if (pure) {
        const double weight = r.dot(a, a).real();
        if (!std::isfinite(weight) || std::abs(weight - 1) > tol)
            throw std::invalid_argument("state ket must have unit norm");
    } else {
        const auto dual = runtime_ops::transform(r, a, true, true);
        if (r.max_abs(runtime_ops::combination(r, {a, dual}, {1, -1})) > tol)
            throw std::invalid_argument("density must be Hermitian");
        const auto mass = r.trace(a);
        if (!std::isfinite(std::abs(mass)) || std::abs(mass - 1.0) > tol)
            throw std::invalid_argument("density must have trace one");
        if (positivity && r.lowest_eigenvalue(runtime_ops::combination(r, {a, dual}, {0.5, 0.5})) < -tol)
            throw std::invalid_argument("density must be positive semidefinite");
    }
}

} // namespace hb
