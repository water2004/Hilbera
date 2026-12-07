#pragma once

#include "runtime/runtime.hpp"

#include <functional>

namespace hb::detail {

using SparseExponentialAction = std::function<void(Array&, const Array&)>;

Array sparse_exponential_action(Runtime& rt, const Array& state, double duration,
                                double rtol, double atol, const SparseExponentialAction& apply);

} // namespace hb::detail
