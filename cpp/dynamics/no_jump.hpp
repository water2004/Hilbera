#pragma once

#include "propagation/integration.hpp"

#include <functional>
#include <optional>
#include <tuple>
#include <utility>

namespace hb {

class OperatorAction;
class Generator;
using SurvivalWeight = std::function<double(const Array&)>;
using WaitingAction = std::function<void(Array&, double, bool)>;

// Use an existing linear action to locate a survival crossing.
Integrator::Result wait_on_propagator(Runtime& rt, Array& waiting, double elapsed, const Clock& clock,
                                      double initial_weight, double threshold, const WaitingAction& apply,
                                      const SurvivalWeight& weight, std::optional<double> endpoint_weight = {});
Integrator::Result diagonal_wait(Runtime& rt, Array& out, Array& scratch, const Array& rates,
                                 const Array& state, bool mixed, double elapsed, const Clock& clock,
                                 double initial_weight, double threshold);
Integrator::Result propagate_sparse_drift(Runtime& rt, const OperatorAction& drift, const Array& state,
                                          double elapsed, const Clock& clock, double initial_weight,
                                          double threshold, const SurvivalWeight& weight = {});

class NoJumpFlow : public std::enable_shared_from_this<NoJumpFlow> {
public:
    // Modes must equal -i H - sum(L^dagger L)/2 on the same runtime and in
    // the same basis as the Generator. Supply a finite period only if proved.
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> amplitude_modes,
               double period = std::numeric_limits<double>::infinity());

    // Proved constant terms on distinct tensor axes. Each index pair groups
    // and restores the joint Hilbert coordinates; neither survival nor jumps factorize.
    using LocalDrift = std::tuple<std::size_t, std::vector<Complex>, Indices, Indices>;
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension, std::vector<LocalDrift> factors);
    // The same product proof can reuse full local harmonic propagators. Each
    // local flow keeps its own time ordering, including noncommuting modes.
    using LocalFlow = std::tuple<std::shared_ptr<NoJumpFlow>, Indices, Indices>;
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension, std::vector<LocalFlow> factors);
    // Non-Fourier local coefficients reuse the existing native scalar program
    // and deterministic no-jump action, including opaque CPU callbacks.
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::size_t dimension, std::shared_ptr<Generator> generator);
    ~NoJumpFlow();

    static bool fits(std::size_t dimension, std::size_t modes) noexcept;
    bool matches(const Runtime& runtime, std::size_t dimension) const noexcept;
    bool useful() const noexcept;
    bool checks_hamiltonian() const noexcept;
    double fastest() const noexcept;
    // Retained flow arrays and indices, excluding a separately owned Generator.
    std::size_t storage_bytes() const;
    // The numerical owner supplies a weak callback under the Runtime
    // transaction. Notify only retained growth/shrinkage, including exceptions.
    void observe_storage(std::function<void(std::size_t)> observer);
    Array propagate(const Array& state, const Options& options) const;

    // The caller holds the runtime mutex and supplies one joint survival weight.
    Integrator::Result wait(const Array& state, bool mixed, double elapsed, Clock clock,
                            double initial_weight, double threshold,
                            const SurvivalWeight& weight) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    std::function<void(std::size_t)> storage_observer_;
    mutable std::size_t observed_bytes_=0;
    void storage_updated() const noexcept;
    struct StorageUpdate {
        const NoJumpFlow& owner;
        ~StorageUpdate(){owner.storage_updated();}
    };
};

} // namespace hb
