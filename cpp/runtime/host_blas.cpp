#include "host_blas.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bitset>
#if defined(_M_X64)
#include <intrin.h>
#endif
#elif defined(__linux__)
#include <dlfcn.h>
#include <sched.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#endif

static_assert(sizeof(int) == 4);
using Complex = std::complex<double>;
static_assert(sizeof(Complex) == 2 * sizeof(double));

extern "C" char* openblas_get_config();
extern "C" int openblas_get_num_threads();
extern "C" int openblas_get_num_procs();
extern "C" void openblas_set_num_threads(int);
// OpenBLAS's LP64 Fortran ABI includes the character argument lengths.
extern "C" void zgeev_(const char*, const char*, const int*, Complex*, const int*, Complex*,
                       Complex*, const int*, Complex*, const int*, Complex*, const int*,
                       double*, int*, std::size_t, std::size_t);
extern "C" void cgeev_(const char*, const char*, const int*, std::complex<float>*, const int*, std::complex<float>*,
                       std::complex<float>*, const int*, std::complex<float>*, const int*, std::complex<float>*,
                       const int*, float*, int*, std::size_t, std::size_t);
extern "C" void zheevd_(const char*, const char*, const int*, Complex*, const int*, double*, Complex*,
                        const int*, double*, const int*, int*, const int*, int*, std::size_t, std::size_t);
extern "C" void cheevd_(const char*, const char*, const int*, std::complex<float>*, const int*, float*,
                        std::complex<float>*, const int*, float*, const int*, int*, const int*, int*,
                        std::size_t, std::size_t);
extern "C" void zlacn2_(const int*, Complex*, Complex*, double*, int*, int*);
extern "C" void clacn2_(const int*, std::complex<float>*, std::complex<float>*, float*, int*, int*);

namespace hb::host_blas {

std::shared_mutex thread_limit;
std::array<Symbol, static_cast<std::size_t>(Routine::count)> mkl_routines{};

namespace {

using SetMklThreads = int (*)(int);
SetMklThreads set_mkl_threads_local = nullptr;
int mkl_threads = 0;

int available_processors(int reported) {
    int affinity = 0;
#if defined(_WIN32)
    DWORD_PTR process = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system))
        affinity = static_cast<int>(std::bitset<sizeof(DWORD_PTR) * 8>(process).count());
#elif defined(__linux__) && defined(CPU_COUNT)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        affinity = CPU_COUNT(&mask);
#endif
    const int count = (std::max)(1, reported);
    return affinity > 0 ? (std::min)(count, affinity) : count;
}

bool environment_matches(const char* name, const char* expected) {
    const char* value = std::getenv(name);
    if (!value || !*value) return true;
    std::string setting(value);
    for (auto& ch : setting)
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return setting == expected;
}

void initialize_mkl(const std::filesystem::path& path, int requested) {
#if defined(_WIN32) || defined(__linux__)
#if defined(_WIN32)
    using Handle = HMODULE;
    const auto unload = [](Handle handle) { FreeLibrary(handle); };
    const Handle handle = LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!handle)
        throw std::runtime_error("could not load Intel oneMKL (Windows error " +
                                 std::to_string(GetLastError()) + ")");
    const auto lookup = [handle](const char* name) {
        return reinterpret_cast<Symbol>(GetProcAddress(handle, name));
    };
#else
    using Handle = void*;
    const auto unload = [](Handle handle) { dlclose(handle); };
    const Handle handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(std::string("could not load Intel oneMKL: ") + dlerror());
    const auto lookup = [handle](const char* name) {
        return reinterpret_cast<Symbol>(dlsym(handle, name));
    };
#endif
    std::unique_ptr<std::remove_pointer_t<Handle>, decltype(unload)> module(handle, unload);
    const auto symbol = [&](const char* name) {
        if (auto address = lookup(name)) return address;
        throw std::runtime_error(std::string("Intel oneMKL is missing ") + name);
    };

    // Use the C service entry points: on Windows the lowercase names may
    // be Fortran aliases. Never change a conflicting shared MKL layer.
    using Layer = int (*)(int);
    const auto interface_layer = reinterpret_cast<Layer>(symbol("MKL_Set_Interface_Layer"));
    const auto threading_layer = reinterpret_cast<Layer>(symbol("MKL_Set_Threading_Layer"));
    constexpr int query = -1, lp64 = 0, intel_openmp = 0;
    const int current_interface = interface_layer(query), current_threading = threading_layer(query);
    if ((current_interface != query && current_interface != lp64) ||
        (current_interface == query && !environment_matches("MKL_INTERFACE_LAYER", "LP64")))
        throw std::runtime_error("Hilbera requires the Intel oneMKL LP64 interface");
    if ((current_threading != query && current_threading != intel_openmp) ||
        (current_threading == query && !environment_matches("MKL_THREADING_LAYER", "INTEL")))
        throw std::runtime_error("Hilbera requires the Intel OpenMP threading layer of oneMKL");

    decltype(mkl_routines) routines;
#define HB_LOOKUP_BLAS(name) routines[static_cast<std::size_t>(Routine::name)] = symbol(#name);
    HB_EIGEN_BLAS_ROUTINES(HB_LOOKUP_BLAS)
    HB_LAPACK_LU_ROUTINES(HB_LOOKUP_BLAS)
    HB_LAPACK_FACTORIZATION_ROUTINES(HB_LOOKUP_BLAS)
    HB_LOOKUP_BLAS(zgeev)
    HB_LOOKUP_BLAS(cgeev)
    HB_LOOKUP_BLAS(zheevd)
    HB_LOOKUP_BLAS(cheevd)
    HB_LOOKUP_BLAS(zlacn2)
    HB_LOOKUP_BLAS(clacn2)
    HB_LOOKUP_BLAS(zgees)
    HB_LOOKUP_BLAS(cgees)
    HB_LOOKUP_BLAS(ztrsyl)
    HB_LOOKUP_BLAS(ctrsyl)
#undef HB_LOOKUP_BLAS
    const auto set_local = reinterpret_cast<SetMklThreads>(symbol("MKL_Set_Num_Threads_Local"));
    const auto max_threads = reinterpret_cast<int (*)()>(symbol("MKL_Get_Max_Threads"));
    if (interface_layer(lp64) != lp64 || threading_layer(intel_openmp) != intel_openmp)
        throw std::runtime_error("could not initialize the LP64 Intel OpenMP oneMKL runtime");
    const int available = available_processors(static_cast<int>(std::thread::hardware_concurrency()));
    mkl_threads = (std::min)(requested ? requested : (std::max)(1, max_threads()), available);
    set_mkl_threads_local = set_local;
    mkl_routines = routines;
    // Hold the runtime (and its kernel entry points) until process exit.
    module.release();
#else
    (void)path;
    (void)requested;
    throw std::runtime_error("Intel oneMKL is unavailable on this platform");
#endif
}

} // namespace

bool intel_cpu() {
#if defined(_WIN32) && defined(_M_X64)
    int id[4]{};
    __cpuid(id, 0);
    return id[1] == 0x756e6547 && id[3] == 0x49656e69 && id[2] == 0x6c65746e; // GenuineIntel
#elif defined(__linux__) && defined(__x86_64__)
    unsigned size, vendor0, vendor1, vendor2;
    __cpuid(0, size, vendor0, vendor2, vendor1);
    return vendor0 == 0x756e6547 && vendor1 == 0x49656e69 && vendor2 == 0x6c65746e;
#else
    return false;
#endif
}

void initialize(const std::filesystem::path& mkl, int requested) {
    const std::unique_lock lock(thread_limit);
    if (!mkl.empty()) {
        initialize_mkl(mkl, requested);
        return;
    }
    const char* config = openblas_get_config();
    if (std::strstr(config, "USE64BITINT") || std::strstr(config, "NO_LAPACK "))
        throw std::runtime_error("Hilbera requires LP64 OpenBLAS with LAPACK enabled");
    const int current = openblas_get_num_threads();
    const int limit = (std::min)(requested ? requested : current, available_processors(openblas_get_num_procs()));
    if (current != limit) openblas_set_num_threads(limit);
}

int threads() {
    const std::shared_lock lock(thread_limit);
    return set_mkl_threads_local ? mkl_threads : openblas_get_num_threads();
}

void set_threads(int requested) {
    if (requested < 1)
        throw std::invalid_argument("cpu_threads must be positive");
    const std::unique_lock lock(thread_limit);
    if (set_mkl_threads_local) {
        mkl_threads = (std::min)(requested, available_processors(static_cast<int>(std::thread::hardware_concurrency())));
    } else {
        const int limit = (std::min)(requested, available_processors(openblas_get_num_procs()));
        if (limit != openblas_get_num_threads()) openblas_set_num_threads(limit);
    }
}

MklThreads::MklThreads() : previous_(set_mkl_threads_local(mkl_threads)) {}
MklThreads::~MklThreads() { set_mkl_threads_local(previous_); }

void geev(const char* jobvl, const char* jobvr, const int* n, Complex* a, const int* lda, Complex* w,
          Complex* vl, const int* ldvl, Complex* vr, const int* ldvr, Complex* work, const int* lwork,
          double* rwork, int* info) {
    if (const auto mkl = mkl_routines[static_cast<std::size_t>(Routine::zgeev)]) {
        const MklThreads limit;
        reinterpret_cast<decltype(&geev)>(mkl)(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, rwork, info);
    } else {
        zgeev_(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, rwork, info, 1, 1);
    }
}

void geev_single(const char* jobvl, const char* jobvr, const int* n, std::complex<float>* a,
                 const int* lda, std::complex<float>* w, std::complex<float>* vl, const int* ldvl,
                 std::complex<float>* vr, const int* ldvr, std::complex<float>* work, const int* lwork,
                 float* rwork, int* info) {
    if (const auto mkl = mkl_routines[static_cast<std::size_t>(Routine::cgeev)]) {
        const MklThreads limit;
        reinterpret_cast<decltype(&geev_single)>(mkl)(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr,
                                                    work, lwork, rwork, info);
    } else cgeev_(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, rwork, info, 1, 1);
}

void heevd(const char* jobz, const char* uplo, const int* n, Complex* a, const int* lda, double* w,
           Complex* work, const int* lwork, double* rwork, const int* lrwork, int* iwork,
           const int* liwork, int* info) {
    if (const auto mkl = mkl_routines[static_cast<std::size_t>(Routine::zheevd)]) {
        const MklThreads limit;
        reinterpret_cast<decltype(&heevd)>(mkl)(jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork,
                                               iwork, liwork, info);
    } else zheevd_(jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork, iwork, liwork, info, 1, 1);
}

void heevd_single(const char* jobz, const char* uplo, const int* n, std::complex<float>* a,
                  const int* lda, float* w, std::complex<float>* work, const int* lwork,
                  float* rwork, const int* lrwork, int* iwork, const int* liwork, int* info) {
    if (const auto mkl = mkl_routines[static_cast<std::size_t>(Routine::cheevd)]) {
        const MklThreads limit;
        reinterpret_cast<decltype(&heevd_single)>(mkl)(jobz, uplo, n, a, lda, w, work, lwork,
                                                      rwork, lrwork, iwork, liwork, info);
    } else cheevd_(jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork, iwork, liwork, info, 1, 1);
}

void lacn2(const int* n, Complex* v, Complex* x, double* estimate, int* kase, int* isave) {
    if (const auto mkl=mkl_routines[static_cast<std::size_t>(Routine::zlacn2)]) {
        const MklThreads limit;
        reinterpret_cast<decltype(&lacn2)>(mkl)(n,v,x,estimate,kase,isave);
    } else zlacn2_(n,v,x,estimate,kase,isave);
}

void lacn2_single(const int* n, std::complex<float>* v, std::complex<float>* x,
                  float* estimate, int* kase, int* isave) {
    if (const auto mkl=mkl_routines[static_cast<std::size_t>(Routine::clacn2)]) {
        const MklThreads limit;
        reinterpret_cast<decltype(&lacn2_single)>(mkl)(n,v,x,estimate,kase,isave);
    } else clacn2_(n,v,x,estimate,kase,isave);
}

} // namespace hb::host_blas
