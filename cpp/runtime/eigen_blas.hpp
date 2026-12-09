#pragma once

#include "host_blas.hpp"

#include <Eigen/src/misc/blas.h>

namespace hb::host_blas {

template<Routine routine, class... P, class... A>
void eigen_call(int (*openblas)(P...), A... args) {
    if (const auto mkl = mkl_routines[static_cast<std::size_t>(routine)]) {
        const MklThreads limit;
        reinterpret_cast<void (*)(P...)>(mkl)(args...);
    } else {
        openblas(args...);
    }
}

} // namespace hb::host_blas

// Eigen's specializations call the Fortran names unqualified. Override that
// lookup here without exporting replacement BLAS symbols from _core.
namespace Eigen::internal {

#define HB_EIGEN_CALL(name) \
    template<class... Args> void name##_(Args... args) { \
        hb::host_blas::eigen_call<hb::host_blas::Routine::name>(::name##_, args...); \
    }
HB_EIGEN_BLAS_ROUTINES(HB_EIGEN_CALL)
#undef HB_EIGEN_CALL

} // namespace Eigen::internal
