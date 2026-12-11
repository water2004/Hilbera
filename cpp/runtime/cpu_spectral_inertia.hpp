#pragma once

#include "runtime/runtime.hpp"

namespace hb::cpu_detail {

// A widened numerical check of the selected-precision Hermitian coefficients.
// This is not an exact algebraic rank or sign certificate.
HermitianInertia sparse_hermitian_inertia(bool single, std::size_t dimension,
    const std::vector<Index>& offsets, const std::vector<Index>& columns,
    const std::vector<Complex>& values, double shift, std::size_t byte_budget);

} // namespace hb::cpu_detail
