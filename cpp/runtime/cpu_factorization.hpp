#pragma once

#include "runtime/cpu_linalg.hpp"

namespace hb::cpu_detail {

// One scratch owner per Runtime, shared by all QR/SVD consumers under its
// transaction. These buffers do not retain mathematical expressions or factors.
template<class Real> struct FactorizationWorkspace {
    std::vector<Real> real, auxiliary;
    std::vector<std::complex<Real>> complex;
    std::size_t bytes() const noexcept {
        return (real.capacity() + auxiliary.capacity()) * sizeof(Real) +
               complex.capacity() * sizeof(std::complex<Real>);
    }
    struct RetentionScope {
        FactorizationWorkspace& workspace;
        ~RetentionScope() {
            // Larger legal decompositions may use temporary workspace, but
            // one such call must not pin an unbounded scratch pool forever.
            if (workspace.bytes() > (32u << 20)) {
                std::vector<Real>().swap(workspace.real);
                std::vector<Real>().swap(workspace.auxiliary);
                std::vector<std::complex<Real>>().swap(workspace.complex);
            }
        }
    };
};

struct FactorizationDiagnostics {
    double relative_residual = 0, orthogonality_error = 0, rounding_allowance = 0;
    std::size_t numerical_rank = 0;
    double rank_threshold = 0, reciprocal_condition_estimate = 0;
};

template<class Real, class Entry>
FactorizationDiagnostics qr_decomposition(Values<Real> input, std::size_t rows,
    std::size_t cols, Entry* orthogonal, Entry* triangular,
    std::vector<Index>& permutation, bool pivoted, FactorizationWorkspace<Real>& workspace);

template<class Real, class Entry>
FactorizationDiagnostics svd_decomposition(Values<Real> input, std::size_t rows,
    std::size_t cols, Entry* left, Real* values, Entry* right, bool full,
    FactorizationWorkspace<Real>& workspace);

} // namespace hb::cpu_detail
