#pragma once

#include "runtime/runtime.hpp"

#include <optional>

namespace hb {

// Reusable eigenbasis of a constant, contractive amplitude generator.
class SpectralAmplitude {
public:
    SpectralAmplitude(Runtime& runtime, const Array& generator);
    double error_bound(double duration) const;
    Array matrix(Runtime& runtime, double duration) const;
    std::size_t storage_bytes() const {
        return (values_.size()+vectors_.size()+inverse_.size())*sizeof(Complex)
             + modes_.capacity()*sizeof(Mode);
    }

private:
    struct Mode {
        double real, magnitude, residual;
    };
    Array values_, vectors_, inverse_;
    std::vector<Mode> modes_;
    double inverse_norm_ = 0, inverse_defect_ = 0, condition_ = 0, growth_ = 0;
};

// Optional acceleration for a constant CP, trace-nonincreasing flow.
class SpectralDensity {
public:
    SpectralDensity(std::shared_ptr<Runtime> engine, const SparseArray& generator, std::size_t hilbert_dimension = 0);
    std::optional<Array> apply(const Array& state, double duration, double rtol);
    std::optional<Array> matrix(double duration, double rtol);
    std::size_t storage_bytes() const {
        return (values_.size() + vectors_.size() + inverse_.size() + residuals_.size()) * sizeof(Complex);
    }

private:
    double operator_error(double duration) const;
    std::shared_ptr<Runtime> runtime_;
    Array values_, vectors_, inverse_, residuals_;
    double basis_norm_ = 0, basis_trace_bound_ = 0, inverse_norm_ = 0;
    double inverse_defect_ = 0, rate_defect_ = 0, growth_ = 0, fastest_ = 0;
};

} // namespace hb
