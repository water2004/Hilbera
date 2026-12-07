#pragma once
#include "exponential.hpp"

namespace hb {

Array chebyshev_action(Runtime& rt, const Array& state, double duration, const ScaledAction& apply,
                       ActionPolynomial polynomial);

} // namespace hb
