#pragma once

#include "runtime.hpp"

#include <functional>
#include <limits>
#include <tuple>
#include <utility>

namespace hb {

struct Options {
    double start = 0;
    double stop = 0;
    double rtol = 1e-9;
    double atol = 1e-11;
    double max_step = std::numeric_limits<double>::infinity();
};

using ScalarCallback = std::function<Complex(double)>;
using UniformCallback = std::function<double()>;

// These primitives do not acquire runtime.mutex. The caller must hold it.
Array exponential(Runtime& runtime, const Array& matrix, double scale = 1);

// left_drift * rho + rho * right_drift + sum(left * rho * right).
// Right factors are supplied in their final orientation, with no implicit adjoint.
Array density_action(Runtime& runtime, const Array& state, const Array& left_drift,
                     const Array& right_drift,
                     const std::vector<std::pair<Array, Array>>& recycling = {});

class LinearFlow {
public:
    // Sum exp(i * frequency * absolute_time) * matrix. Supply a finite period
    // only when the mode decomposition proves it; infinity disables reuse.
    LinearFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes,
               double period = std::numeric_limits<double>::infinity());
    ~LinearFlow();

    LinearFlow(const LinearFlow&) = delete;
    LinearFlow& operator=(const LinearFlow&) = delete;

    // One or more state columns. This acquires runtime.mutex.
    Array apply(const Array& state, const Options& options) const;

private:
    friend class NoJumpFlow;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class SparseFlow {
public:
    // Each mode is (angular frequency, immutable CSR matrix, bound on the
    // maximum absolute column sum). No mode is materialized as a dense array.
    SparseFlow(std::shared_ptr<Runtime> runtime, std::vector<std::tuple<double, SparseArray, double>> modes);
    ~SparseFlow();

    SparseFlow(const SparseFlow&) = delete;
    SparseFlow& operator=(const SparseFlow&) = delete;

    // One or more state columns. This acquires runtime.mutex.
    Array apply(const Array& state, const Options& options) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NoJumpFlow {
public:
    // Modes must equal the Generator's -i H - sum(L^dagger L)/2 on the same
    // runtime and in the same basis. Supply a finite period only if proved.
    NoJumpFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> amplitude_modes,
               double period = std::numeric_limits<double>::infinity());
    ~NoJumpFlow();

    NoJumpFlow(const NoJumpFlow&) = delete;
    NoJumpFlow& operator=(const NoJumpFlow&) = delete;

private:
    friend class Generator;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Generator {
public:
    // Groups are the Hamiltonian followed by collapse channels in model order.
    // A callback instruction's a operand is an index into callbacks.
    // Set verified_hamiltonian only with a structural proof for all times.
    Generator(std::shared_ptr<Runtime> runtime, std::vector<Instruction> code,
              std::vector<std::vector<Term>> groups,
              std::vector<ScalarCallback> callbacks = {}, bool verified_hamiltonian = false);
    ~Generator();

    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    bool is_static() const noexcept;
    std::size_t dimension() const noexcept; // zero if there are no terms
    std::size_t channel_count() const noexcept;

    // Checks the total H, not individual terms. The time is used as given.
    bool verify_hamiltonian(double time, double tolerance = 1e-12) const;
    // Returns -i H or -i H - sum(L^dagger L)/2, without exposing cached storage.
    Array constant_generator(bool no_jump = false) const;

    // The members below lock the runtime. A callback must not restart the
    // same prepared generator while it is already executing.
    Array coherent(const Array& state, const Options& options) const;
    // Column-major vectorizations of d-by-d matrices, one per column.
    // Silent channels contribute loss but no recycling. No normalization.
    Array density(const Array& state, const Options& options,
                  const std::vector<Index>& silent = {}) const;
    // Instantaneous action of the same full density generator, at time as given.
    Array density_action(const Array& state, double time,
                         const std::vector<Index>& silent = {}) const;
    // The input and output follow active order. Proves that the full density
    // generator does not leak from any active basis column at evaluation time.
    Array density_projected(const Array& state, const Options& options,
                            const std::vector<Index>& active,
                            const std::vector<Index>& silent = {}) const;
    // A ket batch (d-by-columns) represents one pure state with spectators.
    // A mixed trajectory takes and returns a square density matrix.
    Array once(const Array& state, const Options& options, bool mixed = false,
               UniformCallback uniform = {}, const NoJumpFlow* waiting_flow = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hb
