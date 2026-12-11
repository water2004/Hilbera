#pragma once

#include "scalar_program.hpp"
#include "operators/operator_action.hpp"
#include "trajectory_loop.hpp"
#include "propagation/implicit.hpp"

#include <functional>
#include <optional>
#include <tuple>

namespace hb {

using UniformCallback = std::function<double()>;

struct Options;
class NoJumpFlow;
class LindbladEvolution;

class Generator : public std::enable_shared_from_this<Generator> {
public:
    // Groups are the Hamiltonian followed by collapse channels in model order.
    // A callback instruction's a operand is an index into callbacks.
    // verified_hamiltonian is the established all-time numerical validation;
    // it need not prove EXACT Hermiticity. Only an exact all-time H=H^H
    // certificate may establish dissipativity for an implicit solve.
    // static_drift, if supplied, must equal -i H - sum(L^dagger L)/2 for all times.
    Generator(std::shared_ptr<Runtime> runtime, std::vector<Instruction> code,
              std::vector<std::vector<OperatorTerm>> groups,
              std::vector<ScalarCallback> callbacks = {}, bool verified_hamiltonian = false,
              std::optional<OperatorAction> static_drift = std::nullopt,
              std::function<bool()> certify_dissipation = {});
    ~Generator();

    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    // The members below lock the runtime. A callback must not restart the
    // same prepared generator while it is already executing.
    Array coherent(const Array& state, const Options& options) const;
    Array amplitude(const Array& state, const Options& options) const;
    ImplicitStatistics implicit_statistics() const;
    bool matches(const Runtime& runtime, std::size_t dimension) const noexcept;
    // Caller holds the Runtime transaction. Immutable borrowed actions are
    // excluded; this reports the programs, workspace and endpoint retention.
    std::size_t storage_bytes() const noexcept;
    void observe_storage(std::function<void(std::size_t)> observer);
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
               UniformCallback uniform = {}, const NoJumpFlow* waiting_flow = nullptr,
               JumpObserver observe = {}) const;
    using ProductOperator = std::tuple<Complex, Index, std::vector<std::optional<OperatorAction>>>;
    using ProductResult = std::tuple<std::vector<Complex>, std::vector<std::vector<Array>>, std::optional<Array>>;
    // An exact finite product sum uses the same joint trajectory loop. Only
    // state actions and whole-state Gram reductions differ from dense arrays.
    ProductResult once_factored(std::vector<Complex> coefficients, std::vector<std::vector<Array>> terms,
                               const Options& options, const std::vector<std::shared_ptr<NoJumpFlow>>& local_flows,
                               const Indices& restore, const std::vector<Instruction>& jump_code,
                               const std::vector<std::vector<ProductOperator>>& jump_channels,
                               std::vector<ScalarCallback> callbacks, UniformCallback uniform,
                               const NoJumpFlow* waiting_flow, JumpObserver observe = {}) const;

private:
    std::unique_ptr<LindbladEvolution> evolution_;
    std::function<void(std::size_t)> storage_observer_;
    mutable std::size_t observed_bytes_=0;
    void storage_updated() const noexcept;
    struct StorageUpdate {
        const Generator& owner;
        ~StorageUpdate(){owner.storage_updated();}
    };
};

} // namespace hb
