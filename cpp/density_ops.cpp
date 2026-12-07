#include "density_ops.hpp"
#include "runtime_ops.hpp"

#include <algorithm>
#include <cmath>

namespace hb {
using runtime_ops::check_finite;

std::size_t square_dimension(std::size_t rows) {
    auto d = static_cast<std::size_t>(std::sqrt(static_cast<long double>(rows)));
    if (!d || rows % d || rows / d != d)
        throw std::invalid_argument("density coordinates must have d*d rows");
    return d;
}

void apply_sandwich(Runtime& rt, Array& out, const Array& in, const Array& left,
                    const Array& right, bool adjoint, Array& scratch, Complex beta) {
    if (!in.cols)
        return;
    const std::size_t d = left.rows, plane = d * d;
    constexpr std::size_t scratch_elements = (16 * 1024 * 1024) / sizeof(Complex);
    const auto width = std::min({in.cols, std::size_t{32}, std::max(std::size_t{1}, scratch_elements / plane)});
    if (scratch.size() < plane * width)
        scratch = rt.empty(plane, width);
    auto work = scratch.view(d, d);
    for (std::size_t first = 0; first < in.cols; first += width) {
        const auto count = std::min(width, in.cols - first);
        auto rho = in.view(d, d, first * plane), target = out.view(d, d, first * plane);
        rt.gemm_batch(work, left, rho, false, false, 1, 0, count, plane, 0, plane);
        rt.gemm_batch(target, work, right, false, adjoint, 1, beta, count, plane, plane, 0);
    }
}

Array density_action(Runtime& rt, const Array& state, const Array& left_drift,
                     const Array& right_drift, const std::vector<std::pair<Array, Array>>& recycling) {
    const auto d = square_dimension(state.rows);
    const auto square = [d](const Array& a) { return a.storage && a.rows == d && a.cols == d; };
    if (!square(left_drift) || !square(right_drift))
        throw std::invalid_argument("density action drift factors must be d-by-d matrices");
    for (const auto& [left, right] : recycling) {
        if (!square(left) || !square(right))
            throw std::invalid_argument("density action recycling factors must be d-by-d matrices");
    }
    auto out = rt.empty(state.rows, state.cols);
    Array scratch;
    apply_density(rt, out, state, left_drift, right_drift, false, scratch, [&](auto add) {
        for (const auto& [left, right] : recycling)
            add(left, right, false);
    });
    check_finite(rt, out);
    return out;
}

} // namespace hb
