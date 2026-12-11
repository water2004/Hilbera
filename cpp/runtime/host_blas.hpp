#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <shared_mutex>
#include <vector>

namespace hb::host_blas {

// BLAS users share the lock; only an explicit thread setting takes it exclusively.
extern std::shared_mutex thread_limit;

bool intel_cpu();
void initialize(const std::filesystem::path& mkl, int requested);
int threads();
void set_threads(int requested);

// The BLAS entry points used by Eigen, shared by its private declarations
// and the MKL symbol table. Both providers use 32-bit BLAS dimensions.
#define HB_EIGEN_BLAS_ROUTINES(X) \
    X(sgemm) X(dgemm) X(cgemm) X(zgemm) \
    X(sgemv) X(dgemv) X(cgemv) X(zgemv) \
    X(strmm) X(dtrmm) X(ctrmm) X(ztrmm) \
    X(strsm) X(dtrsm) X(ctrsm) X(ztrsm) \
    X(ssymm) X(dsymm) X(chemm) X(zhemm) \
    X(ssymv) X(dsymv) X(chemv) X(zhemv) \
    X(ssyrk) X(dsyrk)

#define HB_BLAS_ENUM(name) name,
#define HB_LAPACK_LU_ROUTINES(X) \
    X(sgetrf) X(dgetrf) X(cgetrf) X(zgetrf) \
    X(sgetrs) X(dgetrs) X(cgetrs) X(zgetrs) \
    X(sgecon) X(dgecon) X(cgecon) X(zgecon)
#define HB_LAPACK_FACTORIZATION_ROUTINES(X) \
    X(sgeqrf) X(dgeqrf) X(cgeqrf) X(zgeqrf) \
    X(sgeqp3) X(dgeqp3) X(cgeqp3) X(zgeqp3) \
    X(sorgqr) X(dorgqr) X(cungqr) X(zungqr) \
    X(sgesvd) X(dgesvd) X(cgesvd) X(zgesvd)
enum class Routine { HB_EIGEN_BLAS_ROUTINES(HB_BLAS_ENUM) HB_LAPACK_LU_ROUTINES(HB_BLAS_ENUM)
                     HB_LAPACK_FACTORIZATION_ROUTINES(HB_BLAS_ENUM)
                     zgeev, cgeev, zheevd, cheevd, zlacn2, clacn2,
                     zgees, cgees, ztrsyl, ctrsyl, count };
#undef HB_BLAS_ENUM

using Symbol = void (*)();
extern std::array<Symbol, static_cast<std::size_t>(Routine::count)> mkl_routines;

// MKL can be shared with other extensions. Limit only the calling thread
// while running a Hilbera kernel, then restore its previous override.
class MklThreads {
    int previous_;
public:
    MklThreads();
    ~MklThreads();
    MklThreads(const MklThreads&) = delete;
    MklThreads& operator=(const MklThreads&) = delete;
};

void geev(const char* jobvl, const char* jobvr, const int* n,
          std::complex<double>* a, const int* lda, std::complex<double>* w,
          std::complex<double>* vl, const int* ldvl, std::complex<double>* vr, const int* ldvr,
          std::complex<double>* work, const int* lwork, double* rwork, int* info);
void geev_single(const char* jobvl, const char* jobvr, const int* n,
                 std::complex<float>* a, const int* lda, std::complex<float>* w,
                 std::complex<float>* vl, const int* ldvl, std::complex<float>* vr, const int* ldvr,
                 std::complex<float>* work, const int* lwork, float* rwork, int* info);
void heevd(const char* jobz, const char* uplo, const int* n, std::complex<double>* a,
           const int* lda, double* w, std::complex<double>* work, const int* lwork,
           double* rwork, const int* lrwork, int* iwork, const int* liwork, int* info);
void heevd_single(const char* jobz, const char* uplo, const int* n, std::complex<float>* a,
                  const int* lda, float* w, std::complex<float>* work, const int* lwork,
                  float* rwork, const int* lrwork, int* iwork, const int* liwork, int* info);

// Square, column-major LP64 LU. Callers hold thread_limit; these wrappers
// preserve the provider and the thread-local oneMKL override used by BLAS.
#define HB_DECLARE_LU(T) \
    int lu_factor(int n, T* a, int* pivots); \
    int lu_solve(int n, int columns, const T* a, const int* pivots, T* rhs); \
    double lu_condition(int n, const T* a, double one_norm);
HB_DECLARE_LU(float)
HB_DECLARE_LU(double)
HB_DECLARE_LU(std::complex<float>)
HB_DECLARE_LU(std::complex<double>)
#undef HB_DECLARE_LU

void lacn2(const int* n, std::complex<double>* v, std::complex<double>* x,
           double* estimate, int* kase, int* isave);
void lacn2_single(const int* n, std::complex<float>* v, std::complex<float>* x,
                  float* estimate, int* kase, int* isave);

// Complex Schur form is used for real inputs too, giving a uniform triangular
// representation without a separate real quasi-triangular execution path.
int schur(int n, std::complex<double>* triangular, std::complex<double>* vectors);
int schur(int n, std::complex<float>* triangular, std::complex<float>* vectors);
int triangular_sylvester(int m, int n, const std::complex<double>* a,
                         const std::complex<double>* b, std::complex<double>* rhs,
                         bool adjoint, double& scale);
int triangular_sylvester(int m, int n, const std::complex<float>* a,
                         const std::complex<float>* b, std::complex<float>* rhs,
                         bool adjoint, float& scale);

// LP64 column-major decompositions. The caller retains these work vectors for
// subsequent calls and holds thread_limit throughout the complete operation.
#define HB_DECLARE_QR_SVD(T, Real) \
int qr_factor(int m, int n, T* a, T* tau, int* permutation, \
              std::vector<T>& work, std::vector<Real>& auxiliary); \
int qr_vectors(int m, int n, int k, T* a, const T* tau, std::vector<T>& work); \
int singular_value_decomposition(int m, int n, T* a, Real* values, T* left, T* right_adjoint, \
                                 bool full, std::vector<T>& work, std::vector<Real>& auxiliary);
HB_DECLARE_QR_SVD(float, float)
HB_DECLARE_QR_SVD(double, double)
HB_DECLARE_QR_SVD(std::complex<float>, float)
HB_DECLARE_QR_SVD(std::complex<double>, double)
#undef HB_DECLARE_QR_SVD

} // namespace hb::host_blas
