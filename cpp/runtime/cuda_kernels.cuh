#pragma once

#include "runtime.hpp"

#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cub/block/block_reduce.cuh>
#include <cuda/std/complex>
#include <curand_kernel.h> // NVIDIA device code; see packaging/cuda/LICENSE-CUDA.txt.
#include <math_constants.h>

namespace hb::cuda_detail {

constexpr int block_size = 256;
constexpr int max_blocks = 256;
constexpr int batch_size = 32;
constexpr int uniform_batch_size = 128;
constexpr std::size_t diagonal_tile_cols = 8;

inline int blocks(std::size_t n) {
    const auto needed = n / block_size + (n % block_size != 0);
    return static_cast<int>(needed < max_blocks ? needed : max_blocks);
}

__device__ inline std::size_t thread_index() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ inline std::size_t grid_stride() { return gridDim.x * blockDim.x; }

template<class Z>
__host__ __device__ Z zcast(double re, double im) {
    using Real = decltype(Z{}.x);
    return {static_cast<Real>(re), static_cast<Real>(im)};
}

template<class Z> __host__ Z zcast(Complex a) { return zcast<Z>(a.real(), a.imag()); }

template<class To, class From>
__global__ void cast_state_kernel(To* out, const From* in, std::size_t n) {
    for (auto i = thread_index(); i < n; i += grid_stride())
        out[i] = zcast<To>(in[i].x, in[i].y);
}

template<class Z> __device__ Z plus(Z a, Z b) { return {a.x + b.x, a.y + b.y}; }

template<class Z> __device__ Z times(Z a, Z b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

template<class Z>
__global__ void fill_kernel(Z* out, std::size_t n, Z value) {
    for (auto i = thread_index(); i < n; i += grid_stride()) out[i] = value;
}

template<class Z>
__global__ void scale_batch_kernel(Z* out, std::size_t n, std::size_t matrix_size,
                                   std::size_t stride, Z beta) {
    for (auto i = thread_index(); i < n; i += grid_stride()) {
        auto& dst = out[stride == matrix_size ? i : (i / matrix_size) * stride + i % matrix_size];
        if (beta.y == 0) dst = beta.x == 0 ? Z{} : Z{beta.x * dst.x, beta.x * dst.y};
        else dst = times(beta, dst);
    }
}

template<class Z, class Rate>
__global__ void diagonal_exp_kernel(Z* out, const Rate* rates, const Z* state,
                                    std::size_t rows, std::size_t cols, std::size_t tiles,
                                    double duration) {
    for (auto i = thread_index(); i < tiles; i += grid_stride()) {
        const auto r = i % rows, first = (i / rows) * diagonal_tile_cols;
        const auto rest = cols - first;
        const auto count = rest < diagonal_tile_cols ? rest : diagonal_tile_cols;
        const auto rate = rates[r];
        const auto factor = cuda::std::exp(cuda::std::complex<double>{rate.x * duration, rate.y * duration});
        const auto weight = zcast<Z>(factor.real(), factor.imag());
        for (std::size_t j = 0; j < count; ++j) {
            const auto index = r + (first + j) * rows;
            out[index] = times(weight, state[index]);
        }
    }
}

template<class Z, class Weight> struct Combination {
    const Z* inputs[batch_size];
    Weight weights[batch_size];
    int size;
};

template<class Z> __device__ Z weight_at(Z w, const cuDoubleComplex*) { return w; }
template<class Z> __device__ Z weight_at(Index w, const cuDoubleComplex* regs) {
    const auto z = regs[w];
    return zcast<Z>(z.x, z.y);
}

// The small descriptor travels in launch parameters, including for every RK stage.
template<class Z, class Weight>
__global__ void combination_kernel(Z* out, std::size_t n,
                                   const __grid_constant__ Combination<Z, Weight> batch,
                                   const cuDoubleComplex* regs, bool add) {
    for (auto i = thread_index(); i < n; i += grid_stride()) {
        auto sum = add ? out[i] : Z{};
        for (int j = 0; j < batch.size; ++j) {
            const auto w = weight_at<Z>(batch.weights[j], regs);
            if (w.x == 0 && w.y == 0) continue;
            const auto value = batch.inputs[j][i];
            // Keep a real scale (especially the exact copy scale 1) componentwise.
            const auto term = w.y == 0 ? Z{w.x * value.x, w.x * value.y} : times(w, value);
            sum = plus(sum, term);
        }
        out[i] = sum;
    }
}

template<class Z>
__global__ void transform_kernel(Z* out, const Z* a, std::size_t n, std::size_t rows,
                                 std::size_t cols, bool transpose, bool conjugate) {
    for (auto i = thread_index(); i < n; i += grid_stride()) {
        const auto j = transpose ? i / cols + (i % cols) * rows : i;
        auto z = a[j];
        if (conjugate) z.y = -z.y;
        out[i] = z;
    }
}

template<class Z>
__global__ void kron_kernel(Z* out, const Z* a, const Z* b, std::size_t n,
                            std::size_t rows, std::size_t ar, std::size_t br, std::size_t bc) {
    for (auto i = thread_index(); i < n; i += grid_stride()) {
        const auto r = i % rows, c = i / rows;
        out[i] = times(a[r / br + (c / bc) * ar], b[r % br + (c % bc) * br]);
    }
}

template<class Z>
__global__ void gather_kernel(Z* out, const Z* a, const Index* ix, std::size_t n, bool add, bool conjugate=false) {
    for (auto i = thread_index(); i < n; i += grid_stride()) {
        const auto j = ix[i];
        if (j >= 0) { auto value=a[j];if(conjugate)value.y=-value.y;out[i] = add ? plus(out[i], value) : value; }
        else if (!add) out[i] = {};
    }
}

template<class Z>
__global__ void copy_rows_kernel(Z* out, std::size_t out_stride, const Z* in, std::size_t in_stride,
                                 const Index* order, std::size_t rows, std::size_t count) {
    for (auto i = thread_index(); i < count; i += grid_stride()) {
        const auto col = i / rows, row = i % rows;
        out[col * out_stride + row] = in[col * in_stride + (order ? order[row] : row)];
    }
}

template<class Z>
__global__ void scatter_kernel(Z* out, const Z* a, const Index* ix, std::size_t n) {
    for (auto i = thread_index(); i < n; i += grid_stride()) out[ix[i]] = a[i];
}

template<class Z>
__global__ void partial_sum_kernel(Z* out, const Z* a, const Index* ix, std::size_t n,
                                  std::size_t terms) {
    for (auto i = thread_index(); i < n; i += grid_stride()) {
        Z sum{};
        for (std::size_t j = 0; j < terms; ++j) {
            const auto k = ix[i * terms + j];
            if (k >= 0) sum = plus(sum, a[k]);
        }
        out[i] = sum;
    }
}

struct ComplexSum {
    __device__ cuDoubleComplex operator()(cuDoubleComplex a, cuDoubleComplex b) const {
        return plus(a, b);
    }
};
struct Maximum {
    __device__ double operator()(double a, double b) const { return fmax(a, b); }
};

template<class T, class Read, class Combine>
__global__ void reduce_kernel(T* out, std::size_t n, Read read, Combine combine, T initial = {}) {
    using Reduce = cub::BlockReduce<T, block_size>;
    __shared__ typename Reduce::TempStorage scratch;
    T part = initial;
    for (auto i = thread_index(); i < n; i += grid_stride()) part = combine(part, read(i));
    const auto result = Reduce(scratch).Reduce(part, combine);
    if (threadIdx.x == 0) out[blockIdx.x] = result;
}

template<class T> struct ReadPartial {
    const T* data;
    __device__ T operator()(std::size_t i) const { return data[i]; }
};

template<class Z> struct ReadDot {
    const Z* a;
    const Z* b;
    __device__ cuDoubleComplex operator()(std::size_t i) const {
        const auto u = a[i], v = b[i];
        return times(cuDoubleComplex{u.x, -u.y}, cuDoubleComplex{v.x, v.y});
    }
};

template<class Z> struct ReadNormSquared {
    const Z* data;
    __device__ double operator()(std::size_t i) const {
        const double re = data[i].x, im = data[i].y;
        return re * re + im * im;
    }
};

struct RealSum {
    __device__ double operator()(double a, double b) const { return a + b; }
};

template<class Z, class Rate> struct ReadDiagonalDecay {
    const Rate* rates;
    const Z* state;
    std::size_t rows;
    double duration;
    DecayPart part;
    bool trace;
    __device__ double operator()(std::size_t i) const {
        const double rate = rates[i % rows].x;
        if ((rate == 0) != (part == DecayPart::stationary))
            return 0;
        const auto z = state[trace ? i * (rows + 1) : i];
        const double re = z.x, im = z.y;
        const double population = trace ? re : re * re + im * im;
        const double x = 2 * (rate * duration);
        const double factor = part == DecayPart::stationary ? 1 :
                              part == DecayPart::lost ? -expm1(x) : exp(x);
        return population * factor;
    }
};

template<class Z> struct ReadTrace {
    const Z* a;
    std::size_t stride;
    __device__ cuDoubleComplex operator()(std::size_t i) const {
        const auto z = a[i * stride];
        return {z.x, z.y};
    }
};

template<class Z> struct ReadIndexed {
    const Z* a;
    const Index* indices;
    __device__ cuDoubleComplex operator()(std::size_t i) const {
        if(indices[i]<0)return {};
        const auto z=a[indices[i]];
        return {static_cast<double>(z.x),static_cast<double>(z.y)};
    }
};

template<class Z> __device__ double magnitude(Z a) {
    if (!isfinite(a.x) || !isfinite(a.y)) return CUDART_INF;
    return hypot(static_cast<double>(a.x), static_cast<double>(a.y));
}

template<class Z> struct ReadAbs {
    const Z* a;
    __device__ double operator()(std::size_t i, std::size_t = 0) const { return magnitude(a[i]); }
};

template<bool Max, class Out, class Read>
__global__ void column_sum_kernel(Out* out, Read read, std::size_t rows, std::size_t cols) {
    using Reduce = cub::BlockReduce<double, block_size>;
    __shared__ typename Reduce::TempStorage scratch;
    double maximum = -CUDART_INF;
    for (std::size_t col = blockIdx.x; col < cols; col += gridDim.x) {
        double sum = 0;
        for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x)
            sum += read(row + col * rows, row);
        const auto total = Reduce(scratch).Sum(sum);
        if (threadIdx.x == 0) {
            const auto value = isfinite(total) ? total : CUDART_INF;
            if constexpr (Max) maximum = fmax(maximum, value);
            else out[col] = zcast<Out>(value, 0);
        }
        __syncthreads(); // Reuse the block reduction storage for the next column.
    }
    if constexpr (Max) {
        if (threadIdx.x == 0) out[blockIdx.x] = maximum;
    }
}

template<class Z> struct ReadSpectralResidual {
    const Z* residuals;
    const Z* eigenvalues;
    const Z* projected;
    double duration;

    __device__ double operator()(std::size_t i, std::size_t row) const {
        const auto residual = residuals[row];
        const auto eigenvalue = eigenvalues[row];
        const auto amplitude = magnitude(projected[i]);
        if (!isfinite(amplitude) || !isfinite(residual.x) || residual.x < 0 || residual.y != 0 ||
            !isfinite(eigenvalue.x) || !isfinite(eigenvalue.y)) return CUDART_INF;

        const double rate = eigenvalue.x;
        const double exponent = rate * duration;
        // Scale by time near zero so subnormal exponents do not lose relative accuracy.
        const double integral = exponent == 0 ? duration :
            fabs(exponent) < 1 ? duration * (expm1(exponent) / exponent) : expm1(exponent) / rate;
        const double contribution = amplitude * (static_cast<double>(residual.x) * integral);
        return isfinite(contribution) ? contribution : CUDART_INF;
    }
};

template<class Z> struct ReadError {
    const Z* a;
    const Z* b;
    const Z* delta;
    double rtol, atol;
    __device__ double operator()(std::size_t i) const {
        const auto x = magnitude(a[i]), y = magnitude(b[i]), d = magnitude(delta[i]);
        if (!isfinite(x) || !isfinite(y) || !isfinite(d)) return CUDART_INF;
        const auto scale = atol + rtol * fmax(x, y);
        return scale == 0 ? (d == 0 ? 0 : CUDART_INF) : d / scale;
    }
};

__device__ inline cuda::std::complex<double> scalar(const cuDoubleComplex* regs, int i) {
    return {regs[i].x, regs[i].y};
}

__device__ inline cuda::std::complex<double> scalar_power(cuda::std::complex<double> a,
                                                          cuda::std::complex<double> b) {
    // Complex exp(b * log(a)) does not handle a zero base with a real exponent.
    if (b.imag() == 0 && a.imag() == 0 && a.real() >= 0)
        return {::pow(a.real(), b.real()), copysign(0.0, a.imag())};
    return cuda::std::pow(a, b);
}

__global__ void evaluate_kernel(const Instruction* code, std::size_t n, double time,
                                cuDoubleComplex* regs) {
    using namespace cuda::std;
    for (std::size_t i = 0; i < n; ++i) {
        const auto op = code[i];
        complex<double> z;
        switch (op.op) {
        case Op::constant: z = {op.re, op.im}; break;
        case Op::time: z = time; break;
        case Op::add: z = scalar(regs, op.a) + scalar(regs, op.b); break;
        case Op::multiply: z = scalar(regs, op.a) * scalar(regs, op.b); break;
        case Op::divide: z = scalar(regs, op.a) / scalar(regs, op.b); break;
        case Op::negate: z = -scalar(regs, op.a); break;
        case Op::power: z = scalar_power(scalar(regs, op.a), scalar(regs, op.b)); break;
        case Op::conjugate: z = conj(scalar(regs, op.a)); break;
        case Op::exp: z = exp(scalar(regs, op.a)); break;
        case Op::sin: z = sin(scalar(regs, op.a)); break;
        case Op::cos: z = cos(scalar(regs, op.a)); break;
        case Op::sqrt: z = sqrt(scalar(regs, op.a)); break;
        case Op::log: z = log(scalar(regs, op.a)); break;
        case Op::abs: z = abs(scalar(regs, op.a)); break;
        case Op::select_interval: z = scalar(regs,op.re <= time && time < op.im ? op.a : op.b); break;
        default: z = {CUDART_NAN, CUDART_NAN}; break; // Rejected at upload.
        }
        regs[i] = {z.real(), z.imag()};
    }
}

using Rng = curandStatePhilox4_32_10_t;

__global__ void seed_kernel(Rng* state, std::uint64_t seed) { curand_init(seed, 0, 0, state); }

__global__ void uniform_batch_kernel(Rng* state, double* out) {
    auto rng = *state;
    for (int i = 0; i < uniform_batch_size; ++i) {
        // Use 53 random bits. cuRAND's scalar double helper for Philox uses one word.
        const std::uint64_t hi = curand(&rng), lo = curand(&rng);
        out[i] = static_cast<double>((hi << 21) | (lo >> 11)) * 0x1p-53;
    }
    *state = rng;
}

} // namespace hb::cuda_detail
