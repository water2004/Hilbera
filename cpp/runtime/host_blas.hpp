#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <shared_mutex>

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
enum class Routine { HB_EIGEN_BLAS_ROUTINES(HB_BLAS_ENUM) zgeev, count };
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

} // namespace hb::host_blas
