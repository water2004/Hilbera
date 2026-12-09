#pragma once

#include "scalar_program.hpp"
#include "operators/operator_action.hpp"

#include <functional>
#include <optional>

namespace hb {

using UniformCallback = std::function<double()>;

struct Options;
class NoJumpFlow;
class LindbladEvolution;

class Generator {
public:
    // Groups are the Hamiltonian followed by collapse channels in model order.
    // A callback instruction's a operand is an index into callbacks.
    // Set verified_hamiltonian only with a structural proof for all times.
    // static_drift, if supplied, must equal -i H - sum(L^dagger L)/2 for all times.
    Generator(std::shared_ptr<Runtime> runtime, std::vector<Instruction> code,
              std::vector<std::vector<OperatorTerm>> groups,
              std::vector<ScalarCallback> callbacks = {}, bool verified_hamiltonian = false,
              std::optional<OperatorAction> static_drift = std::nullopt);
    ~Generator();

    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    // The members below lock the runtime. A callback must not restart the
    // same prepared generator while it is already executing.
    Array coherent(const Array& state, const Options& options) const;
    // Column-major vectorizations of d-by-d matrices, one per column.
    // Silent channels contribute loss but no recycling. No normalization.
    Array density(const Array& state, const Options& options,
                  const std::vector<Index>& silent = {}) const;
    // Explicit full-layout endpoint; timed generators retain their normal flow.
    std::optional<Array> density_matrix(const Options& options, const std::vector<Index>& silent) const;
    // The input and output follow active order. A boolean symbolic closure can
    // certify invariance for the whole interval. Otherwise verify every active
    // basis column at evaluation time, preserving the internal checked path.
    Array density_projected(const Array& state, const Options& options,
                            const std::vector<Index>& active,
                            const std::vector<Index>& silent = {}, bool invariant = false) const;
    // A ket batch (d-by-columns) represents one pure state with spectators.
    // A mixed trajectory takes and returns a square density matrix.
    Array once(const Array& state, const Options& options, bool mixed = false,
               UniformCallback uniform = {}, const NoJumpFlow* waiting_flow = nullptr) const;

private:
    std::unique_ptr<LindbladEvolution> evolution_;
};

} // namespace hb
