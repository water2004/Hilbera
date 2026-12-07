#pragma once

#include "runtime/runtime.hpp"

namespace hb {

std::size_t square_dimension(std::size_t rows);
Array normalized_state(Runtime& r, const Array& a, bool pure, double budget);
void validate_state(Runtime& r, const Array& a, bool pure, bool positivity, double tol);

void apply_diagonal_sandwich(Runtime& rt, Array& out, const Array& in, const Array& rates,
                            double duration, Array& scratch);

void apply_sandwich(Runtime& rt, Array& out, const Array& in, const Array& left,
                    const Array& right, bool adjoint, Array& scratch, Complex beta);

template<class Recycling>
void apply_density(Runtime& rt, Array& out, const Array& in, const Array& left_drift,
                   const Array& right_drift, bool adjoint, Array& scratch, Recycling recycling) {
    if (!in.cols)
        return;
    const std::size_t d = left_drift.rows, plane = d * d;
    auto rho = in.view(d, d), target = out.view(d, d);
    auto batch = out.view(d, d * in.cols);
    rt.gemm(batch, left_drift, in.view(d, d * in.cols), false, false, 1, 0);
    rt.gemm_batch(target, rho, right_drift, false, adjoint, 1, 1, in.cols, plane, plane, 0);
    recycling([&](const Array& left, const Array& right, bool right_adjoint) {
        apply_sandwich(rt, out, in, left, right, right_adjoint, scratch, 1);
    });
}

} // namespace hb
