#pragma once

#include "runtime.hpp"
#include <limits>
#include <tuple>
#include <utility>

namespace hb {

struct Options;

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

} // namespace hb
