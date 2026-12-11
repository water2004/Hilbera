#include "runtime/host_blas.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#define HB_DECLARE_QR(prefix, T, generate) \
extern "C" void prefix##geqrf_(const int*, const int*, T*, const int*, T*, T*, const int*, int*); \
extern "C" void generate##_(const int*, const int*, const int*, T*, const int*, const T*, T*, const int*, int*);
HB_DECLARE_QR(s, float, sorgqr)
HB_DECLARE_QR(d, double, dorgqr)
HB_DECLARE_QR(c, std::complex<float>, cungqr)
HB_DECLARE_QR(z, std::complex<double>, zungqr)
#undef HB_DECLARE_QR

#define HB_DECLARE_REAL(prefix, Real) \
extern "C" void prefix##geqp3_(const int*, const int*, Real*, const int*, int*, Real*, Real*, const int*, int*); \
extern "C" void prefix##gesvd_(const char*, const char*, const int*, const int*, Real*, const int*, Real*, \
    Real*, const int*, Real*, const int*, Real*, const int*, int*, std::size_t, std::size_t);
HB_DECLARE_REAL(s, float)
HB_DECLARE_REAL(d, double)
#undef HB_DECLARE_REAL

#define HB_DECLARE_COMPLEX(prefix, Real) \
extern "C" void prefix##geqp3_(const int*, const int*, std::complex<Real>*, const int*, int*, \
    std::complex<Real>*, std::complex<Real>*, const int*, Real*, int*); \
extern "C" void prefix##gesvd_(const char*, const char*, const int*, const int*, std::complex<Real>*, const int*, \
    Real*, std::complex<Real>*, const int*, std::complex<Real>*, const int*, std::complex<Real>*, const int*, \
    Real*, int*, std::size_t, std::size_t);
HB_DECLARE_COMPLEX(c, float)
HB_DECLARE_COMPLEX(z, double)
#undef HB_DECLARE_COMPLEX

namespace hb::host_blas {
namespace {
template<class T> int workspace_size(T query) {
    const double size = std::ceil(static_cast<double>(std::real(query)));
    if (!std::isfinite(size) || size < 1 || size > (std::numeric_limits<int>::max)())
        throw std::runtime_error("LAPACK factorization workspace exceeds LP64 dimensions");
    return static_cast<int>(size);
}
template<class T> void workspace(std::vector<T>& work, int size) {
    // Retain capacity across calls but expose only the requested workspace to
    // LAPACK. The owning Runtime transaction serializes access to this scratch.
    if (work.size() < static_cast<std::size_t>(size)) work.resize(size);
}
}

#define HB_DEFINE_COMMON(prefix, T, generate) \
static int unpivoted_qr(int m, int n, T* a, T* tau, std::vector<T>& work) { \
    int info = 0, lwork = -1; T query{}; \
    const auto invoke = [&](T* scratch) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##geqrf)]) { \
            const MklThreads limit; \
            using Function = void (*)(const int*, const int*, T*, const int*, T*, T*, const int*, int*); \
            reinterpret_cast<Function>(mkl)(&m, &n, a, &m, tau, scratch, &lwork, &info); \
        } else prefix##geqrf_(&m, &n, a, &m, tau, scratch, &lwork, &info); \
    }; \
    invoke(&query); if (info) return info; \
    lwork = workspace_size(query); workspace(work, lwork); invoke(work.data()); return info; \
} \
int qr_vectors(int m, int n, int k, T* a, const T* tau, std::vector<T>& work) { \
    int info = 0, lwork = -1; T query{}; \
    const auto invoke = [&](T* scratch) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::generate)]) { \
            const MklThreads limit; \
            using Function = void (*)(const int*, const int*, const int*, T*, const int*, const T*, T*, const int*, int*); \
            reinterpret_cast<Function>(mkl)(&m, &n, &k, a, &m, tau, scratch, &lwork, &info); \
        } else generate##_(&m, &n, &k, a, &m, tau, scratch, &lwork, &info); \
    }; \
    invoke(&query); if (info) return info; \
    lwork = workspace_size(query); workspace(work, lwork); invoke(work.data()); return info; \
}
HB_DEFINE_COMMON(s, float, sorgqr)
HB_DEFINE_COMMON(d, double, dorgqr)
HB_DEFINE_COMMON(c, std::complex<float>, cungqr)
HB_DEFINE_COMMON(z, std::complex<double>, zungqr)
#undef HB_DEFINE_COMMON

#define HB_DEFINE_REAL(prefix, Real) \
int qr_factor(int m, int n, Real* a, Real* tau, int* permutation, \
              std::vector<Real>& work, std::vector<Real>&) { \
    if (!permutation) return unpivoted_qr(m, n, a, tau, work); \
    int info = 0, lwork = -1; Real query{}; \
    const auto invoke = [&](Real* scratch) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##geqp3)]) { \
            const MklThreads limit; \
            using Function = void (*)(const int*, const int*, Real*, const int*, int*, Real*, Real*, const int*, int*); \
            reinterpret_cast<Function>(mkl)(&m, &n, a, &m, permutation, tau, scratch, &lwork, &info); \
        } else prefix##geqp3_(&m, &n, a, &m, permutation, tau, scratch, &lwork, &info); \
    }; \
    invoke(&query); if (info) return info; \
    lwork = workspace_size(query); workspace(work, lwork); invoke(work.data()); return info; \
} \
int singular_value_decomposition(int m, int n, Real* a, Real* values, Real* left, Real* right_adjoint, \
                                 bool full, std::vector<Real>& work, std::vector<Real>&) { \
    const char job = full ? 'A' : 'S'; const int ldvt = full ? n : std::min(m, n); \
    int info = 0, lwork = -1; Real query{}; \
    const auto invoke = [&](Real* scratch) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##gesvd)]) { \
            const MklThreads limit; \
            using Function = void (*)(const char*, const char*, const int*, const int*, Real*, const int*, Real*, \
                Real*, const int*, Real*, const int*, Real*, const int*, int*); \
            reinterpret_cast<Function>(mkl)(&job, &job, &m, &n, a, &m, values, left, &m, right_adjoint, &ldvt, scratch, &lwork, &info); \
        } else prefix##gesvd_(&job, &job, &m, &n, a, &m, values, left, &m, right_adjoint, &ldvt, scratch, &lwork, &info, 1, 1); \
    }; \
    invoke(&query); if (info) return info; \
    lwork = workspace_size(query); workspace(work, lwork); invoke(work.data()); return info; \
}
HB_DEFINE_REAL(s, float)
HB_DEFINE_REAL(d, double)
#undef HB_DEFINE_REAL

#define HB_DEFINE_COMPLEX(prefix, Real) \
int qr_factor(int m, int n, std::complex<Real>* a, std::complex<Real>* tau, int* permutation, \
              std::vector<std::complex<Real>>& work, std::vector<Real>& auxiliary) { \
    using C = std::complex<Real>; \
    if (!permutation) return unpivoted_qr(m, n, a, tau, work); \
    workspace(auxiliary, 2*n); int info = 0, lwork = -1; C query{}; \
    const auto invoke = [&](C* scratch) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##geqp3)]) { \
            const MklThreads limit; \
            using Function = void (*)(const int*, const int*, C*, const int*, int*, C*, C*, const int*, Real*, int*); \
            reinterpret_cast<Function>(mkl)(&m, &n, a, &m, permutation, tau, scratch, &lwork, auxiliary.data(), &info); \
        } else prefix##geqp3_(&m, &n, a, &m, permutation, tau, scratch, &lwork, auxiliary.data(), &info); \
    }; \
    invoke(&query); if (info) return info; \
    lwork = workspace_size(query); workspace(work, lwork); invoke(work.data()); return info; \
} \
int singular_value_decomposition(int m, int n, std::complex<Real>* a, Real* values, std::complex<Real>* left, \
                                 std::complex<Real>* right_adjoint, bool full, \
                                 std::vector<std::complex<Real>>& work, std::vector<Real>& auxiliary) { \
    using C = std::complex<Real>; \
    const char job = full ? 'A' : 'S'; const int k = std::min(m, n), ldvt = full ? n : k; \
    workspace(auxiliary, 5*k); int info = 0, lwork = -1; C query{}; \
    const auto invoke = [&](C* scratch) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##gesvd)]) { \
            const MklThreads limit; \
            using Function = void (*)(const char*, const char*, const int*, const int*, C*, const int*, Real*, \
                C*, const int*, C*, const int*, C*, const int*, Real*, int*); \
            reinterpret_cast<Function>(mkl)(&job, &job, &m, &n, a, &m, values, left, &m, right_adjoint, &ldvt, scratch, &lwork, auxiliary.data(), &info); \
        } else prefix##gesvd_(&job, &job, &m, &n, a, &m, values, left, &m, right_adjoint, &ldvt, scratch, &lwork, auxiliary.data(), &info, 1, 1); \
    }; \
    invoke(&query); if (info) return info; \
    lwork = workspace_size(query); workspace(work, lwork); invoke(work.data()); return info; \
}
HB_DEFINE_COMPLEX(c, float)
HB_DEFINE_COMPLEX(z, double)
#undef HB_DEFINE_COMPLEX

} // namespace hb::host_blas
