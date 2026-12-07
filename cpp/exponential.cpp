#include "exponential.hpp"

namespace hb {
using runtime_ops::check_finite;
using runtime_ops::copy_to;
using runtime_ops::identity;

Array exponential(Runtime& rt, const Array& generator, double scale) {
    if (generator.rows != generator.cols || !std::isfinite(scale))
        throw std::invalid_argument("matrix exponential requires a square matrix and finite scale");
    const auto n = generator.rows;
    if (!n)
        return rt.empty(0, 0);
    const double bound = rt.max_abs(generator);
    if (!std::isfinite(bound))
        throw std::runtime_error("nonfinite constant generator");
    auto id = identity(rt, n);
    if (scale == 0 || bound == 0)
        return id;

    // Evaluate the series by Horner's rule at a matrix infinity norm <= 1.
    const double log_norm = std::log2(bound) + std::log2(double(n)) + std::log2(std::abs(scale));
    const int squares = std::max(0, static_cast<int>(std::ceil(log_norm)));
    auto scaled = rt.empty(n, n);
    rt.linear(scaled, {generator}, {std::ldexp(scale, -squares)});
    auto result = rt.copy(id), work = rt.empty(n, n);
    const int order = rt.fp32 ? 12 : 18;
    for (int k = order; k > 0; --k) {
        copy_to(rt, work, id);
        rt.gemm(work, scaled, result, false, false, 1.0 / k, 1);
        std::swap(result, work);
    }
    for (int k = 0; k < squares; ++k) {
        rt.gemm(work, result, result, false, false, 1, 0);
        std::swap(result, work);
    }
    check_finite(rt, result);
    return result;
}

} // namespace hb
