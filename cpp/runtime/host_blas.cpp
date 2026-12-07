#include "host_blas.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bitset>
#elif defined(__linux__)
#include <sched.h>
#endif

extern "C" char* openblas_get_config();
extern "C" int openblas_get_num_threads();
extern "C" int openblas_get_num_procs();
extern "C" void openblas_set_num_threads(int);

namespace hb::host_blas {

std::shared_mutex thread_limit;

namespace {

int available_processors() {
    const int reported = (std::max)(1, openblas_get_num_procs());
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
    return affinity > 0 ? (std::min)(reported, affinity) : reported;
}

} // namespace

void initialize() {
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        const std::unique_lock lock(thread_limit);
        const char* config = openblas_get_config();
        if (std::strstr(config, "USE64BITINT") || std::strstr(config, "NO_LAPACK "))
            throw std::runtime_error("Hilbera requires LP64 OpenBLAS with LAPACK enabled");

        // Keep the library's startup policy and user environment, but never
        // let the initial limit exceed the CPUs the process can schedule on.
        const int available = available_processors();
        if (openblas_get_num_threads() > available)
            openblas_set_num_threads(available);
    });
}

int threads() {
    const std::shared_lock lock(thread_limit);
    return openblas_get_num_threads();
}

void set_threads(int requested) {
    if (requested < 1)
        throw std::invalid_argument("cpu_threads must be positive");
    const std::unique_lock lock(thread_limit);
    const int limit = (std::min)(requested, available_processors());
    if (limit != openblas_get_num_threads())
        openblas_set_num_threads(limit);
}

} // namespace hb::host_blas
