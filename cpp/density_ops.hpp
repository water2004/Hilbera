#pragma once

#include "runtime.hpp"

#include <utility>

namespace hb {

std::size_t square_dimension(std::size_t rows);
void apply_sandwich(Runtime& rt, Array& out, const Array& in, const Array& left,
                    const Array& right, bool adjoint, Array& scratch, Complex beta);

// Left and right factors have their final orientation.
Array density_action(Runtime& rt, const Array& state, const Array& left_drift,
                     const Array& right_drift,
                     const std::vector<std::pair<Array, Array>>& recycling = {});

template<class Recycling>
void apply_density(Runtime& rt, Array& out, const Array& in, const Array& left_drift,
                   const Array& right_drift, bool adjoint, Array& scratch, Recycling recycling) {
    if (!in.cols)
        return;
    const std::size_t d = left_drift.rows, plane = d * d;
    auto rho = in.view(d, d), target = out.view(d, d);
    rt.gemm_batch(target, left_drift, rho, false, false, 1, 0, in.cols, plane, 0, plane);
    rt.gemm_batch(target, rho, right_drift, false, adjoint, 1, 1, in.cols, plane, plane, 0);
    recycling([&](const Array& left, const Array& right, bool right_adjoint) {
        apply_sandwich(rt, out, in, left, right, right_adjoint, scratch, 1);
    });
}

} // namespace hb
