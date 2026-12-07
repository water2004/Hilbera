#pragma once

#include "runtime/runtime.hpp"

#include <functional>
#include <utility>

namespace hb::detail {

using SparseExponentialAction = std::function<void(Array&, const Array&)>;

// Return the output buffer and the number of completed leading columns.
// A narrower first input need not predict restarts for a later input.
std::pair<Array, std::size_t> sparse_exponential_action(
    Runtime& rt, const Array& state, double duration, double rtol, double atol,
    const SparseExponentialAction& apply, std::size_t basis_size, double cycle_budget,
    double log_norm, double semigroup_cap);

} // namespace hb::detail
