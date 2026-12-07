#pragma once

#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hb {

// Use after Runtime CSR index validation. A preuploaded constant action can
// certify its growth even when its caller supplies no norm. Sum the separate
// real/imaginary magnitudes, including duplicate coordinates, in one pass.
inline double csr_one_norm_bound(std::size_t cols, const std::vector<Index>& columns,
                                 const std::vector<Complex>& values, bool fp32) {
    std::vector<double> sums(cols);
    double bound = 0;
    for (std::size_t k = 0; k < values.size(); ++k) {
        const Complex z = fp32 ? Complex(static_cast<std::complex<float>>(values[k])) : values[k];
        const double magnitude = std::abs(z.real()) + std::abs(z.imag());
        if (!std::isfinite(magnitude))
            return std::numeric_limits<double>::infinity();
        auto& sum = sums[static_cast<std::size_t>(columns[k])];
        sum += magnitude;
        bound = std::max(bound, sum);
    }
    return bound * (1 + (2. + values.size()) * std::numeric_limits<double>::epsilon());
}

} // namespace hb
