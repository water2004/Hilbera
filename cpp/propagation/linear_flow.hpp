#pragma once

#include "runtime/runtime.hpp"
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

namespace hb {

struct Options;
class HarmonicFlow;

class LinearFlow {
public:
    // Sum exp(i * frequency * absolute_time) * matrix. Supply a finite period
    // only when the mode decomposition proves it; infinity disables reuse.
    LinearFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes,
               double period = std::numeric_limits<double>::infinity());
    // Sparse support analysis may supply the disjoint feed sets and the
    // shifted augmented blocks directly, without expanding every mode.
    LinearFlow(std::shared_ptr<Runtime> runtime, Array base,
               std::vector<std::tuple<double, double, Array>> feed,
               std::vector<Index> source, std::vector<Index> target);
    ~LinearFlow();

    LinearFlow(const LinearFlow&) = delete;
    LinearFlow& operator=(const LinearFlow&) = delete;

    // One or more state columns. This acquires runtime.mutex.
    Array apply(const Array& state, const Options& options) const;
    std::optional<Array> matrix(const Options& options) const;
    std::size_t storage_bytes() const;

private:
    std::shared_ptr<Runtime> runtime_;
    std::unique_ptr<HarmonicFlow> flow_;
};

class SparseFlow {
public:
    // Each mode is an angular frequency and an immutable CSR matrix.
    SparseFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, SparseArray>> modes,
               double one_norm_bound = std::numeric_limits<double>::infinity(),
               double period = std::numeric_limits<double>::infinity());
    SparseFlow(std::shared_ptr<Runtime> runtime, std::size_t size,
               const std::vector<Index>& offsets, const std::vector<Index>& columns,
               const std::vector<Complex>& values);
    std::optional<SparseArray> constant_mode() const;
    ~SparseFlow();
    double action_work(const Options& options) const;
    std::pair<double, double> matrix_work(const Options& options) const;
    std::size_t storage_bytes() const;

    SparseFlow(const SparseFlow&) = delete;
    SparseFlow& operator=(const SparseFlow&) = delete;

    // One or more state columns. This acquires runtime.mutex.
    Array apply(const Array& state, const Options& options) const;
    std::optional<Array> matrix(const Options& options) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hb
