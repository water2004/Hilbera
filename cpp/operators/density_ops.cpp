#include "density_ops.hpp"

#include <algorithm>
#include <cmath>

namespace hb {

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

} // namespace hb
