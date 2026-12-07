#pragma once

#include "propagation/integration.hpp"

#include <functional>
#include <tuple>
#include <utility>

namespace hb {

class NoJumpFlow {
public:
    // Modes must equal -i H - sum(L^dagger L)/2 on the same runtime and in
    // the same basis as the Generator. Supply a finite period only if proved.
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> amplitude_modes,
               double period = std::numeric_limits<double>::infinity());

    // Proved constant terms on distinct tensor axes. Each index pair groups
    // and restores a whole joint ket; neither survival nor jumps factorize.
    using LocalDrift = std::tuple<std::size_t, std::vector<Complex>, Indices, Indices>;
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension, std::vector<LocalDrift> factors);
    ~NoJumpFlow();

    static bool fits(std::size_t dimension, std::size_t modes) noexcept;
    bool matches(const Runtime& runtime, std::size_t dimension) const noexcept;
    bool useful(bool mixed) const noexcept;
    double fastest() const noexcept;

    // The caller holds the runtime mutex and supplies one joint survival weight.
    Integrator::Result wait(const Array& state, bool mixed, double elapsed, Clock clock,
                            double initial_weight, double threshold,
                            const std::function<double(const Array&)>& weight) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hb
