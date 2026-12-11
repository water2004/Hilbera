#include "runtime/host_blas.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

// The existing providers expose LP64 Fortran integers and logicals. OpenBLAS
// character arguments have trailing lengths; oneMKL's entry points do not.
#define HB_DECLARE_SCHUR(prefix, Real) \
extern "C" void prefix##gees_(const char*, const char*, int (*)(std::complex<Real>*), \
    const int*, std::complex<Real>*, const int*, int*, std::complex<Real>*, \
    std::complex<Real>*, const int*, std::complex<Real>*, const int*, Real*, int*, int*, \
    std::size_t, std::size_t); \
extern "C" void prefix##trsyl_(const char*, const char*, const int*, const int*, const int*, \
    const std::complex<Real>*, const int*, const std::complex<Real>*, const int*, \
    std::complex<Real>*, const int*, Real*, int*, std::size_t, std::size_t);
HB_DECLARE_SCHUR(c, float)
HB_DECLARE_SCHUR(z, double)
#undef HB_DECLARE_SCHUR

namespace hb::host_blas {
namespace {
template<class Real> int no_selection(std::complex<Real>*) { return 0; }
int checked_workspace(double value) {
    const auto size = std::ceil(value);
    if (!std::isfinite(size) || size < 1 || size > (std::numeric_limits<int>::max)())
        throw std::runtime_error("LAPACK Schur workspace exceeds LP64 dimensions");
    return static_cast<int>(size);
}
}

#define HB_DEFINE_SCHUR(prefix, Real) \
int schur(int n, std::complex<Real>* triangular, std::complex<Real>* vectors) { \
    using C = std::complex<Real>; \
    const char job = 'V', sort = 'N'; \
    int selected = 0, info = 0, lwork = -1, logical = 0; \
    C query{}; \
    std::vector<C> eigenvalues(n); std::vector<Real> rwork(n); \
    const auto invoke = [&](C* work) { \
        if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##gees)]) { \
            const MklThreads limit; \
            using Function = void (*)(const char*, const char*, int (*)(C*), const int*, \
                C*, const int*, int*, C*, C*, const int*, C*, const int*, Real*, int*, int*); \
            reinterpret_cast<Function>(mkl)(&job, &sort, &no_selection<Real>, &n, triangular, \
                &n, &selected, eigenvalues.data(), vectors, &n, work, &lwork, rwork.data(), &logical, &info); \
        } else prefix##gees_(&job, &sort, &no_selection<Real>, &n, triangular, &n, &selected, \
                eigenvalues.data(), vectors, &n, work, &lwork, rwork.data(), &logical, &info, 1, 1); \
    }; \
    invoke(&query); \
    if (info) return info; \
    lwork = checked_workspace(query.real()); \
    std::vector<C> work(lwork); invoke(work.data()); \
    return info; \
} \
int triangular_sylvester(int m, int n, const std::complex<Real>* a, \
                         const std::complex<Real>* b, std::complex<Real>* rhs, \
                         bool adjoint, Real& scale) { \
    using C = std::complex<Real>; \
    const char trans = adjoint ? 'C' : 'N'; \
    const int sign = 1; int info = 0; scale = 1; \
    if (auto mkl = mkl_routines[static_cast<std::size_t>(Routine::prefix##trsyl)]) { \
        const MklThreads limit; \
        using Function = void (*)(const char*, const char*, const int*, const int*, const int*, \
            const C*, const int*, const C*, const int*, C*, const int*, Real*, int*); \
        reinterpret_cast<Function>(mkl)(&trans, &trans, &sign, &m, &n, a, &m, b, &n, rhs, &m, &scale, &info); \
    } else prefix##trsyl_(&trans, &trans, &sign, &m, &n, a, &m, b, &n, rhs, &m, &scale, &info, 1, 1); \
    return info; \
}
HB_DEFINE_SCHUR(c, float)
HB_DEFINE_SCHUR(z, double)
#undef HB_DEFINE_SCHUR

} // namespace hb::host_blas
