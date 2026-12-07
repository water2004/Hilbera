#pragma once

#include "runtime/runtime.hpp"

#include <functional>
#include <limits>

namespace hb::detail {

using SparseExponentialAction = std::function<void(Array&, const Array&)>;

Array sparse_exponential_action(Runtime& rt, const Array& state, double duration,
                                double rtol, double atol, const SparseExponentialAction& apply,
                                std::size_t basis_size = 36,
                                double cycle_budget = std::numeric_limits<double>::infinity());

} // namespace hb::detail
