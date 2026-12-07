#include "cpu_linalg.hpp"
#include "host_blas.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

// LP64 Fortran ABI, including the trailing lengths of the character arguments.
static_assert(sizeof(int) == 4);
static_assert(sizeof(hb::Complex) == 2 * sizeof(double));
extern "C" void zgeev_(const char* jobvl, const char* jobvr, const int* n,
                       hb::Complex* a, const int* lda, hb::Complex* w,
                       hb::Complex* vl, const int* ldvl, hb::Complex* vr, const int* ldvr,
                       hb::Complex* work, const int* lwork, double* rwork, int* info,
                       std::size_t jobvl_len, std::size_t jobvr_len);

namespace hb::cpu_detail {

bool general_eigenbasis(Values<double> input, std::size_t rows, Complex* values, Complex* vectors) {
    const auto size = rows * rows;
    // GEEV overwrites its input.
    std::vector<Complex> matrix;
    if (input.is_complex)
        matrix.assign(input.complex, input.complex + size);
    else
        matrix.assign(input.real, input.real + size);
    const auto finite = [](Complex z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); };
    if (!std::all_of(matrix.begin(), matrix.end(), finite)) return false;
    const auto n = static_cast<int>(rows);
    const char jobvl = 'N', jobvr = 'V';
    const int ldvl = 1;
    Complex vl{}, query{};
    int info = 0, lwork = -1;
    std::vector<double> rwork(2 * rows);
    const std::shared_lock lock(host_blas::thread_limit);
    const auto geev = [&](Complex* work) {
        zgeev_(&jobvl, &jobvr, &n, matrix.data(), &n, values, &vl, &ldvl, vectors, &n,
               work, &lwork, rwork.data(), &info, 1, 1);
    };
    geev(&query);
    const auto recommended = std::ceil(query.real());
    if (info != 0 || !std::isfinite(recommended) || recommended < 1 ||
        recommended > (std::numeric_limits<int>::max)()) return false;
    lwork = (std::max)(2 * n, static_cast<int>(recommended));
    std::vector<Complex> work(lwork);
    geev(work.data());
    if (info != 0) return false;
    return std::all_of(values, values + rows, finite) && std::all_of(vectors, vectors + size, finite);
}

} // namespace hb::cpu_detail
