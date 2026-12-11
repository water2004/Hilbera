#include "runtime/host_blas.hpp"

#include <stdexcept>
#include <vector>

// OpenBLAS exposes the LP64 Fortran entry points. Only character arguments
// require trailing lengths; oneMKL's dynamically loaded entry points do not.
#define HB_DECLARE_FACTOR(prefix, T) \
extern "C" void prefix##getrf_(const int*, const int*, T*, const int*, int*, int*); \
extern "C" void prefix##getrs_(const char*, const int*, const int*, const T*, const int*, \
                              const int*, T*, const int*, int*, std::size_t);
HB_DECLARE_FACTOR(s, float)
HB_DECLARE_FACTOR(d, double)
HB_DECLARE_FACTOR(c, std::complex<float>)
HB_DECLARE_FACTOR(z, std::complex<double>)
#undef HB_DECLARE_FACTOR

extern "C" void sgecon_(const char*, const int*, const float*, const int*, const float*,
                        float*, float*, int*, int*, std::size_t);
extern "C" void dgecon_(const char*, const int*, const double*, const int*, const double*,
                        double*, double*, int*, int*, std::size_t);
extern "C" void cgecon_(const char*, const int*, const std::complex<float>*, const int*, const float*,
                        float*, std::complex<float>*, float*, int*, std::size_t);
extern "C" void zgecon_(const char*, const int*, const std::complex<double>*, const int*, const double*,
                        double*, std::complex<double>*, double*, int*, std::size_t);

namespace hb::host_blas {

#define HB_DEFINE_FACTOR(prefix, T) \
int lu_factor(int n, T* a, int* pivots) { \
    int info = 0; \
    if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##getrf)]) { \
        const MklThreads limit; \
        reinterpret_cast<decltype(&prefix##getrf_)>(mkl)(&n, &n, a, &n, pivots, &info); \
    } else prefix##getrf_(&n, &n, a, &n, pivots, &info); \
    return info; \
} \
int lu_solve(int n, int columns, const T* a, const int* pivots, T* rhs) { \
    const char trans = 'N'; \
    int info = 0; \
    if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##getrs)]) { \
        const MklThreads limit; \
        using Function = void (*)(const char*, const int*, const int*, const T*, const int*, \
                                  const int*, T*, const int*, int*); \
        reinterpret_cast<Function>(mkl)(&trans, &n, &columns, a, &n, pivots, rhs, &n, &info); \
    } else prefix##getrs_(&trans, &n, &columns, a, &n, pivots, rhs, &n, &info, 1); \
    return info; \
}
HB_DEFINE_FACTOR(s, float)
HB_DEFINE_FACTOR(d, double)
HB_DEFINE_FACTOR(c, std::complex<float>)
HB_DEFINE_FACTOR(z, std::complex<double>)
#undef HB_DEFINE_FACTOR

#define HB_DEFINE_REAL_CONDITION(prefix, T) \
double lu_condition(int n, const T* a, double one_norm) { \
    const char norm = '1'; \
    const T scale = static_cast<T>(one_norm); \
    T result = 0; int info = 0; \
    std::vector<T> work(std::size_t(n) * 4); std::vector<int> integer(n); \
    if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##gecon)]) { \
        const MklThreads limit; \
        using Function = void (*)(const char*, const int*, const T*, const int*, const T*, \
                                  T*, T*, int*, int*); \
        reinterpret_cast<Function>(mkl)(&norm, &n, a, &n, &scale, &result, work.data(), integer.data(), &info); \
    } else prefix##gecon_(&norm, &n, a, &n, &scale, &result, work.data(), integer.data(), &info, 1); \
    if (info) throw std::runtime_error("LAPACK LU condition estimation failed"); \
    return result; \
}
HB_DEFINE_REAL_CONDITION(s, float)
HB_DEFINE_REAL_CONDITION(d, double)
#undef HB_DEFINE_REAL_CONDITION

#define HB_DEFINE_COMPLEX_CONDITION(prefix, Real) \
double lu_condition(int n, const std::complex<Real>* a, double one_norm) { \
    using T = std::complex<Real>; \
    const char norm = '1'; \
    const Real scale = static_cast<Real>(one_norm); \
    Real result = 0; int info = 0; \
    std::vector<T> work(std::size_t(n) * 2); std::vector<Real> real(std::size_t(n) * 2); \
    if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##gecon)]) { \
        const MklThreads limit; \
        using Function = void (*)(const char*, const int*, const T*, const int*, const Real*, \
                                  Real*, T*, Real*, int*); \
        reinterpret_cast<Function>(mkl)(&norm, &n, a, &n, &scale, &result, work.data(), real.data(), &info); \
    } else prefix##gecon_(&norm, &n, a, &n, &scale, &result, work.data(), real.data(), &info, 1); \
    if (info) throw std::runtime_error("LAPACK LU condition estimation failed"); \
    return result; \
}
HB_DEFINE_COMPLEX_CONDITION(c, float)
HB_DEFINE_COMPLEX_CONDITION(z, double)
#undef HB_DEFINE_COMPLEX_CONDITION

} // namespace hb::host_blas
