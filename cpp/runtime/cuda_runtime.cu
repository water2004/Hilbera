#include "csr_bound.hpp"
#include "cuda_kernels.cuh"
#include "cuda_resources.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <type_traits>

namespace hb {
namespace {

using namespace cuda_detail;

void launch_check() { check(cudaGetLastError(), "launch CUDA kernel"); }

std::int64_t dimension(std::size_t n) {
    if (n > (std::numeric_limits<std::int64_t>::max)())
        throw std::overflow_error("CUDA library dimension exceeds int64");
    return static_cast<std::int64_t>(n);
}

struct Readback {
    struct Buffers {
        unsigned char scalar[sizeof(cuDoubleComplex)];
        double uniform[uniform_batch_size];
    };
    const int device;
    Buffers* data;

    explicit Readback(int ordinal) : device(ordinal) {
        DeviceScope on_device(device);
        check(on_device.status, "select CUDA device");
        void* ptr = nullptr;
        check(cudaMallocHost(&ptr, sizeof(Buffers)), "allocate pinned CUDA readback buffer");
        data = ::new (ptr) Buffers;
    }
    ~Readback() {
        DeviceScope on_device(device);
        if (on_device.status == cudaSuccess) cudaFreeHost(data);
    }
};

struct LU {
    Array matrix;
    std::shared_ptr<void> pivots;
};

template<class Z> struct ReadNonfinite {
    const Z* values;
    __device__ double operator()(std::size_t i) const {
        const auto z = values[i];
        return !isfinite(z.x) || !isfinite(z.y);
    }
};

struct Csr {
    const int device;
    const std::size_t rows, cols, entries;
    std::shared_ptr<void> offsets, columns, values;
    cusparseConstSpMatDescr_t descriptor = nullptr;

    ~Csr() {
        if (!descriptor) return;
        DeviceScope on_device(device);
        if (on_device.status == cudaSuccess) cusparseDestroySpMat(descriptor);
    }
};

template<class Input, class Output, auto Destroy>
struct SparseDenseOperands {
    Input input = nullptr;
    Output output = nullptr;

    ~SparseDenseOperands() {
        if (output) Destroy(output);
        if (input) Destroy(input);
    }
};

bool overlaps(const Array& a, const Array& b) {
    return a.storage.get() == b.storage.get() && a.size() && b.size() &&
           a.offset < b.offset + b.size() && b.offset < a.offset + a.size();
}

void reject_overlap(const Array& out, const Array& a) {
    require(!overlaps(out, a), "CUDA operation does not support overlapping input and output");
}

class CudaRuntime final : public Runtime {
    std::shared_ptr<Stream> stream_;
    Readback readback_; // Libraries synchronizes the stream before this buffer is destroyed.
    Libraries lib_;
    // Runtime::mutex is reserved for higher-level, multi-operation transactions.
    std::mutex calls_;
    std::shared_ptr<void> partial_, scalar_, info_, rng_, rng_batch_;
    std::shared_ptr<void> workspace_;
    std::size_t workspace_bytes_ = 0;
    int next_uniform_ = uniform_batch_size;

    struct Call {
        std::lock_guard<std::mutex> lock;
        DeviceScope on_device;
        explicit Call(CudaRuntime& rt) : lock(rt.calls_), on_device(rt.device) {
            check(on_device.status, "select CUDA device");
        }
    };

    cudaStream_t stream() const { return stream_->handle; }
    Kind state_kind() const { return fp32 ? Kind::complex32 : Kind::complex64; }
    std::size_t state_bytes() const { return fp32 ? sizeof(cuFloatComplex) : sizeof(cuDoubleComplex); }
    cudaDataType state_type() const { return fp32 ? CUDA_C_32F : CUDA_C_64F; }

    template<class F> decltype(auto) precision(F f) const {
        if (fp32) return f(cuFloatComplex{});
        return f(cuDoubleComplex{});
    }

    std::shared_ptr<void> allocate(std::size_t count, std::size_t item_size, Kind kind = Kind::scratch,
                                   Index lo = 0, Index hi = -1) {
        return allocate_buffer(stream_, count, item_size, kind, lo, hi);
    }

    void* workspace(std::size_t needed) {
        if (needed > workspace_bytes_) {
            workspace_ = allocate(needed, 1);
            workspace_bytes_ = needed;
        }
        return workspace_.get();
    }

    const DeviceDelete& allocation(const std::shared_ptr<void>& storage) const {
        return allocation_record(*stream_, storage);
    }

    const DeviceDelete& check_array(const Array& a, Kind kind) const {
        const auto& record = allocation(a.storage);
        require(record.kind == kind, "CUDA array precision mismatch");
        require(a.offset <= record.count && product(a.rows, a.cols) <= record.count - a.offset,
                "CUDA array view exceeds storage");
        return record;
    }

    std::size_t batch_end(const Array& a, std::size_t stride, std::size_t count) const {
        const auto& record = check_array(a, state_kind());
        const auto first_end = a.offset + a.size();
        require(count == 1 || stride <= (record.count - first_end) / (count - 1),
                "CUDA GEMM batch exceeds storage");
        return first_end + (count - 1) * stride;
    }

    template<class Z> Z* ptr(const Array& a) const {
        constexpr auto kind = std::is_same_v<Z, cuFloatComplex> ? Kind::complex32 : Kind::complex64;
        check_array(a, kind);
        return static_cast<Z*>(a.storage.get()) + a.offset;
    }

    void* state_ptr(const Array& a) const {
        check_array(a, state_kind());
        return static_cast<char*>(a.storage.get()) + a.offset * state_bytes();
    }

    Array make_array(std::size_t rows, std::size_t cols, Kind kind) {
        const auto item_size = kind == Kind::complex32 ? sizeof(cuFloatComplex) : sizeof(cuDoubleComplex);
        return {allocate(product(rows, cols), item_size, kind), rows, cols, 0};
    }

    Array make_state(std::size_t rows, std::size_t cols) { return make_array(rows, cols, state_kind()); }

    void synchronize_stream() { check(cudaStreamSynchronize(stream()), "synchronize CUDA stream"); }

    void enqueue_upload(void* out, const void* host, std::size_t bytes) {
        if (bytes)
            check(cudaMemcpyAsync(out, host, bytes, cudaMemcpyHostToDevice, stream()), "upload CUDA buffer");
    }

    void upload_bytes(void* out, const void* host, std::size_t bytes) {
        if (!bytes) return;
        enqueue_upload(out, host, bytes);
        synchronize_stream();
    }

    void to_host(void* host, const void* src, std::size_t bytes) {
        if (bytes)
            check(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, stream()), "download CUDA buffer");
    }

    template<class T> T read_scalar(const T* src) {
        static_assert(sizeof(T) <= sizeof(Readback::Buffers::scalar));
        to_host(readback_.data->scalar, src, sizeof(T));
        synchronize_stream();
        T result;
        std::memcpy(&result, readback_.data->scalar, sizeof(T));
        return result;
    }

    void copy_state(void* out, const void* src, std::size_t size) {
        if (size)
            check(cudaMemcpyAsync(out, src, size * state_bytes(), cudaMemcpyDeviceToDevice, stream()),
                  "copy CUDA array");
    }

    template<class Z> void fill_state(Z* out, std::size_t n, Z value) {
        if (n) {
            fill_kernel<<<blocks(n), block_size, 0, stream()>>>(out, n, value);
            launch_check();
        }
    }

    const Index* index_ptr(const Indices& ix, std::size_t extent, bool allow_negative) const {
        const auto& record = allocation(ix.storage);
        require(record.kind == Kind::indices && record.count == ix.size, "invalid CUDA index table");
        require((allow_negative || record.lo >= 0) &&
                (record.hi < 0 || static_cast<std::size_t>(record.hi) < extent),
                "CUDA index out of range");
        return static_cast<const Index*>(ix.storage.get());
    }

    template<class T, class Reader, class Combine>
    void reduce_to(T* out, std::size_t n, Reader read, Combine combine) {
        if (!n) {
            check(cudaMemsetAsync(out, 0, sizeof(T), stream()), "clear CUDA reduction");
            return;
        }
        const auto count = blocks(n);
        auto* work = static_cast<T*>(partial_.get());
        reduce_kernel<<<count, block_size, 0, stream()>>>(count == 1 ? out : work, n, read, combine);
        if (count > 1)
            reduce_kernel<<<1, block_size, 0, stream()>>>(out, count, ReadPartial<T>{work}, combine);
        launch_check();
    }

    template<class T, class Reader, class Combine>
    T reduce(std::size_t n, Reader read, Combine combine) {
        if (!n) return {};
        auto* out = static_cast<T*>(scalar_.get());
        reduce_to(out, n, read, combine);
        return read_scalar(out);
    }

    double state_max_abs(const Array& a) {
        return precision([&](auto z) {
            using Z = decltype(z);
            return reduce<double>(a.size(), ReadAbs<Z>{ptr<Z>(a)}, Maximum{});
        });
    }

    template<class Read>
    double max_column_sum(std::size_t rows, std::size_t cols, Read read) {
        if (!rows || !cols) return 0;
        const auto count = static_cast<int>((std::min)(cols, std::size_t{max_blocks}));
        auto* work = static_cast<double*>(partial_.get());
        auto* out = static_cast<double*>(scalar_.get());
        column_sum_kernel<true><<<count, block_size, 0, stream()>>>(count == 1 ? out : work, read, rows, cols);
        if (count > 1) {
            const auto initial = -std::numeric_limits<double>::infinity();
            reduce_kernel<<<1, block_size, 0, stream()>>>(out, count, ReadPartial<double>{work}, Maximum{}, initial);
        }
        launch_check();
        return read_scalar(out);
    }

    int* info_ptr() { return static_cast<int*>(info_.get()); }

    void check_info(const char* operation, const char* positive) {
        const auto info = read_scalar(info_ptr());
        if (info > 0) throw std::runtime_error(positive);
        if (info < 0) throw std::runtime_error(std::string(operation) + ": invalid argument " +
                                               std::to_string(-info));
    }

    void reseed(std::uint64_t value) {
        next_uniform_ = uniform_batch_size;
        seed_kernel<<<1, 1, 0, stream()>>>(static_cast<Rng*>(rng_.get()), value);
        launch_check();
    }

public:
    CudaRuntime(bool single, int ordinal, std::uint64_t seed)
        : Runtime(single, ordinal), stream_(std::make_shared<Stream>(ordinal)), readback_(ordinal), lib_(*stream_) {
        Call call(*this);
        partial_ = allocate(max_blocks, sizeof(cuDoubleComplex));
        scalar_ = allocate(1, sizeof(cuDoubleComplex));
        info_ = allocate(1, sizeof(int));
        rng_ = allocate(1, sizeof(Rng));
        rng_batch_ = allocate(uniform_batch_size, sizeof(double));
        reseed(seed);
    }

    Array empty(std::size_t rows, std::size_t cols) override {
        Call call(*this);
        return make_state(rows, cols);
    }

    Array upload(std::size_t rows, std::size_t cols, const Complex* host) override {
        Call call(*this);
        const auto n = product(rows, cols);
        require(host || !n, "null CUDA upload source");
        auto a = make_state(rows, cols);
        // std::complex<double> has interleaved real and imaginary components.
        static_assert(sizeof(Complex) == sizeof(cuDoubleComplex));
        if (fp32) {
            std::vector<cuFloatComplex> converted(n);
            for (std::size_t i = 0; i < n; ++i) converted[i] = zcast<cuFloatComplex>(host[i]);
            upload_bytes(a.storage.get(), converted.data(), n * sizeof(cuFloatComplex));
        } else {
            upload_bytes(a.storage.get(), host, n * sizeof(cuDoubleComplex));
        }
        return a;
    }

    Array copy_from(Runtime& source, const Array& a) override {
        auto* gpu = dynamic_cast<CudaRuntime*>(&source);
        if (!gpu || gpu->device != device) return Runtime::copy_from(source, a);
        Call call(*this);
        auto out = make_state(a.rows, a.cols);
        if (!a.size()) return out;

        struct Event {
            cudaEvent_t handle;
            Event() { check(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming), "create CUDA transfer event"); }
            ~Event() { cudaEventDestroy(handle); }
        } ready, copied;
        // Order the read after the source writes, and the source's eventual free after the read.
        check(cudaEventRecord(ready.handle, gpu->stream()), "record CUDA transfer source");
        check(cudaStreamWaitEvent(stream(), ready.handle, 0), "wait for CUDA transfer source");
        try {
            if (fp32 == gpu->fp32) {
                check(cudaMemcpyAsync(state_ptr(out), gpu->state_ptr(a), a.size() * state_bytes(),
                                      cudaMemcpyDeviceToDevice, stream()), "copy CUDA state");
            } else if (fp32) {
                cast_state_kernel<<<blocks(a.size()), block_size, 0, stream()>>>(
                    ptr<cuFloatComplex>(out), gpu->ptr<cuDoubleComplex>(a), a.size());
                check(cudaGetLastError(), "cast CUDA state to FP32");
            } else {
                cast_state_kernel<<<blocks(a.size()), block_size, 0, stream()>>>(
                    ptr<cuDoubleComplex>(out), gpu->ptr<cuFloatComplex>(a), a.size());
                check(cudaGetLastError(), "cast CUDA state to FP64");
            }
            check(cudaEventRecord(copied.handle, stream()), "record CUDA transfer completion");
            check(cudaStreamWaitEvent(gpu->stream(), copied.handle, 0), "order CUDA source release");
        } catch (...) {
            cudaStreamSynchronize(stream());
            throw;
        }
        return out;
    }

    std::vector<Complex> download(const Array& a) override {
        host_download_count.fetch_add(1, std::memory_order_relaxed);
        Call call(*this);
        const auto single = allocation(a.storage).kind == Kind::complex32;
        check_array(a, single ? Kind::complex32 : Kind::complex64);
        std::vector<Complex> result(a.size());
        if (result.empty()) return result;
        if (single) {
            std::vector<cuFloatComplex> converted(a.size());
            to_host(converted.data(), ptr<cuFloatComplex>(a), converted.size() * sizeof(cuFloatComplex));
            synchronize_stream();
            for (std::size_t i = 0; i < a.size(); ++i) result[i] = {converted[i].x, converted[i].y};
        } else {
            to_host(result.data(), ptr<cuDoubleComplex>(a), a.size() * sizeof(cuDoubleComplex));
            synchronize_stream();
        }
        return result;
    }

    Indices indices(const std::vector<Index>& host) override {
        Call call(*this);
        const auto bounds = std::minmax_element(host.begin(), host.end());
        auto data = allocate(host.size(), sizeof(Index), Kind::indices,
                             host.empty() ? 0 : *bounds.first, host.empty() ? -1 : *bounds.second);
        upload_bytes(data.get(), host.data(), host.size() * sizeof(Index));
        return {std::move(data), host.size()};
    }

    void fill(Array& out, Complex value) override {
        Call call(*this);
        precision([&](auto z) {
            using Z = decltype(z);
            fill_state(ptr<Z>(out), out.size(), zcast<Z>(value));
        });
    }

    void linear(Array& out, const std::vector<Array>& arrays,
                const std::vector<Complex>& weights) override {
        Call call(*this);
        auto* dest = state_ptr(out);
        require(arrays.size() == weights.size(), "CUDA linear weight count mismatch");
        bool aliased = false;
        for (const auto& a : arrays) {
            check_array(a, state_kind());
            require(a.size() == out.size(), "CUDA linear array size mismatch");
            if (overlaps(out, a)) {
                require(out.offset == a.offset, "CUDA linear only supports aliases at the same offset");
                aliased = true;
            }
        }
        if (!out.size()) return;
        if (arrays.size() == 1 && weights.front() == Complex{1, 0}) {
            if (!aliased) copy_state(dest, state_ptr(arrays.front()), out.size());
            return;
        }
        // Later batches must still see the original input when it is also the output.
        const auto staged = aliased && arrays.size() > batch_size;
        auto tmp = staged ? make_state(out.rows, out.cols) : Array{};
        precision([&](auto z) {
            using Z = decltype(z);
            auto* target = staged ? ptr<Z>(tmp) : static_cast<Z*>(dest);
            if (arrays.empty()) fill_state(target, out.size(), Z{});
            for (std::size_t first = 0; first < arrays.size(); first += batch_size) {
                Combination<Z, Z> batch{};
                batch.size = static_cast<int>((std::min)(arrays.size() - first, std::size_t{batch_size}));
                for (int j = 0; j < batch.size; ++j) {
                    batch.inputs[j] = ptr<Z>(arrays[first + j]);
                    batch.weights[j] = zcast<Z>(weights[first + j]);
                }
                combination_kernel<<<blocks(out.size()), block_size, 0, stream()>>>(
                    target, out.size(), batch, nullptr, first != 0);
                launch_check();
            }
        });
        if (staged) copy_state(dest, state_ptr(tmp), out.size());
    }

    void gemm(Array& out, const Array& a, const Array& b, bool adjoint_a, bool adjoint_b,
              Complex alpha, Complex beta) override {
        gemm_batch(out, a, b, adjoint_a, adjoint_b, alpha, beta, 1, 0, 0, 0);
    }

    void gemm_batch(Array& out, const Array& a, const Array& b, bool adjoint_a, bool adjoint_b,
                    Complex alpha, Complex beta, std::size_t batch_count, std::size_t stride_out,
                    std::size_t stride_a, std::size_t stride_b) override {
        if (!batch_count) return;
        Call call(*this);
        const auto m = adjoint_a ? a.cols : a.rows, k = adjoint_a ? a.rows : a.cols;
        const auto n = adjoint_b ? b.rows : b.cols;
        require(k == (adjoint_b ? b.cols : b.rows) && out.rows == m && out.cols == n,
                "CUDA GEMM shape mismatch");
        const auto end_out = batch_end(out, stride_out, batch_count);
        const auto end_a = batch_end(a, stride_a, batch_count);
        const auto end_b = batch_end(b, stride_b, batch_count);
        if (!out.size()) return;
        require(batch_count == 1 || stride_out >= out.size(), "CUDA GEMM batch outputs overlap");
        const auto no_overlap = [&](const Array& in, std::size_t end) {
            return !in.size() || out.storage.get() != in.storage.get() ||
                   end <= out.offset || end_out <= in.offset;
        };
        require(no_overlap(a, end_a) && no_overlap(b, end_b), "CUDA GEMM input and output overlap");
        const auto op_a = adjoint_a ? CUBLAS_OP_C : CUBLAS_OP_N;
        const auto op_b = adjoint_b ? CUBLAS_OP_C : CUBLAS_OP_N;
        precision([&](auto z) {
            using Z = decltype(z);
            auto* c = ptr<Z>(out);
            const auto x = zcast<Z>(alpha), y = zcast<Z>(beta);
            if (!k || alpha == Complex{}) {
                if (beta != Complex{1, 0}) {
                    const auto total = batch_count * out.size();
                    scale_batch_kernel<<<blocks(total), block_size, 0, stream()>>>(
                        c, total, out.size(), batch_count == 1 ? out.size() : stride_out, y);
                    launch_check();
                }
                return;
            }
            const auto lda = dimension(a.rows), ldb = dimension(b.rows);
            const auto dm = dimension(m), dn = dimension(n), dk = dimension(k);
            const auto* ap = ptr<Z>(a);
            const auto* bp = ptr<Z>(b);
            if (batch_count > 1) {
                const auto sa = dimension(stride_a), sb = dimension(stride_b), sc = dimension(stride_out);
                const auto count = dimension(batch_count);
                if constexpr (std::is_same_v<Z, cuFloatComplex>)
                    check(cublasCgemmStridedBatched_64(lib_.blas, op_a, op_b, dm, dn, dk, &x, ap, lda,
                                                     sa, bp, ldb, sb, &y, c, dm, sc, count),
                          "cuBLAS complex strided batched GEMM");
                else
                    check(cublasZgemmStridedBatched_64(lib_.blas, op_a, op_b, dm, dn, dk, &x, ap, lda,
                                                     sa, bp, ldb, sb, &y, c, dm, sc, count),
                          "cuBLAS double complex strided batched GEMM");
                return;
            }
            if constexpr (std::is_same_v<Z, cuFloatComplex>) {
                if (n == 1 && !adjoint_b)
                    check(cublasCgemv_64(lib_.blas, op_a, lda, dimension(a.cols), &x, ap, lda, bp,
                                         1, &y, c, 1), "cuBLAS complex GEMV");
                else
                    check(cublasCgemm_64(lib_.blas, op_a, op_b, dm, dn, dk,
                                         &x, ap, lda, bp, ldb, &y, c, dm), "cuBLAS complex GEMM");
            } else {
                if (n == 1 && !adjoint_b)
                    check(cublasZgemv_64(lib_.blas, op_a, lda, dimension(a.cols), &x, ap, lda, bp,
                                         1, &y, c, 1), "cuBLAS double complex GEMV");
                else
                    check(cublasZgemm_64(lib_.blas, op_a, op_b, dm, dn, dk,
                                         &x, ap, lda, bp, ldb, &y, c, dm), "cuBLAS double complex GEMM");
            }
        });
    }

    void transform(Array& out, const Array& a, bool transpose, bool conjugate) override {
        Call call(*this);
        check_array(out, state_kind());
        check_array(a, state_kind());
        require(out.rows == (transpose ? a.cols : a.rows) && out.cols == (transpose ? a.rows : a.cols),
                "CUDA transform shape mismatch");
        if (!out.size()) return;
        const auto staged = overlaps(out, a) && (transpose || out.offset != a.offset);
        auto tmp = staged ? make_state(out.rows, out.cols) : Array{};
        precision([&](auto z) {
            using Z = decltype(z);
            transform_kernel<<<blocks(out.size()), block_size, 0, stream()>>>(
                ptr<Z>(staged ? tmp : out), ptr<Z>(a), out.size(), a.rows, a.cols, transpose, conjugate);
            launch_check();
        });
        if (staged) copy_state(state_ptr(out), state_ptr(tmp), out.size());
    }

    void kron(Array& out, const Array& a, const Array& b) override {
        Call call(*this);
        check_array(out, state_kind());
        check_array(a, state_kind());
        check_array(b, state_kind());
        require(out.rows == product(a.rows, b.rows) && out.cols == product(a.cols, b.cols),
                "CUDA Kronecker product shape mismatch");
        reject_overlap(out, a);
        reject_overlap(out, b);
        if (!out.size()) return;
        precision([&](auto z) {
            using Z = decltype(z);
            kron_kernel<<<blocks(out.size()), block_size, 0, stream()>>>(
                ptr<Z>(out), ptr<Z>(a), ptr<Z>(b), out.size(), out.rows, a.rows, b.rows, b.cols);
            launch_check();
        });
    }

    void gather(Array& out, const Array& a, const Indices& ix, bool add) override {
        Call call(*this);
        check_array(out, state_kind());
        check_array(a, state_kind());
        require(out.size() == ix.size, "CUDA gather size mismatch");
        const auto* table = index_ptr(ix, a.size(), true);
        reject_overlap(out, a);
        if (!ix.size) return;
        precision([&](auto z) {
            using Z = decltype(z);
            gather_kernel<<<blocks(ix.size), block_size, 0, stream()>>>(
                ptr<Z>(out), ptr<Z>(a), table, ix.size, add);
            launch_check();
        });
    }

    void conjugate_gather(Array& out,const Array& a,const Indices& ix) override {
        Call call(*this);
        check_array(out,state_kind());check_array(a,state_kind());
        require(out.size()==ix.size,"CUDA gather size mismatch");
        const auto* table=index_ptr(ix,a.size(),true);
        reject_overlap(out,a);
        if(!ix.size)return;
        precision([&](auto z){
            using Z=decltype(z);
            gather_kernel<<<blocks(ix.size),block_size,0,stream()>>>(ptr<Z>(out),ptr<Z>(a),table,ix.size,false,true);
            launch_check();
        });
    }

    Complex indexed_sum(const Array& a,const Indices& ix) override {
        Call call(*this);
        const auto* table=index_ptr(ix,a.size(),true);
        const auto result=precision([&](auto z){
            using Z=decltype(z);
            return reduce<cuDoubleComplex>(ix.size,ReadIndexed<Z>{ptr<Z>(a),table},ComplexSum{});
        });
        return {result.x,result.y};
    }

    void copy_rows(Array& out, std::size_t dst, const Array& in, std::size_t src,
                   std::size_t rows, const Indices& order) override {
        Call call(*this);
        check_array(out, state_kind());
        check_array(in, state_kind());
        require(in.cols == out.cols && src <= in.rows && rows <= in.rows - src &&
                dst <= out.rows && rows <= out.rows - dst && (!order.size || order.size == rows),
                "invalid CUDA batched row copy");
        reject_overlap(out, in);
        const auto count = product(rows, in.cols);
        if (!count) return;
        const auto* indices = order.size ? index_ptr(order, rows, false) : nullptr;
        precision([&](auto z) {
            using Z = decltype(z);
            copy_rows_kernel<<<blocks(count), block_size, 0, stream()>>>(
                ptr<Z>(out) + dst, out.rows, ptr<Z>(in) + src, in.rows, indices, rows, count);
            launch_check();
        });
    }

    void scatter(Array& out, const Array& a, const Indices& ix) override {
        Call call(*this);
        check_array(out, state_kind());
        check_array(a, state_kind());
        require(a.size() == ix.size, "CUDA scatter size mismatch");
        const auto* table = index_ptr(ix, out.size(), false);
        reject_overlap(out, a);
        if (!ix.size) return;
        precision([&](auto z) {
            using Z = decltype(z);
            scatter_kernel<<<blocks(ix.size), block_size, 0, stream()>>>(
                ptr<Z>(out), ptr<Z>(a), table, ix.size);
            launch_check();
        });
    }

    void partial_sum(Array& out, const Array& a, const Indices& ix, std::size_t terms) override {
        Call call(*this);
        check_array(out, state_kind());
        check_array(a, state_kind());
        require(product(out.size(), terms) == ix.size, "CUDA partial sum size mismatch");
        const auto* table = index_ptr(ix, a.size(), true);
        reject_overlap(out, a);
        if (!out.size()) return;
        precision([&](auto z) {
            using Z = decltype(z);
            partial_sum_kernel<<<blocks(out.size()), block_size, 0, stream()>>>(
                ptr<Z>(out), ptr<Z>(a), table, out.size(), terms);
            launch_check();
        });
    }

    SparseArray sparse(std::size_t rows, std::size_t cols, const std::vector<Index>& offsets,
                       const std::vector<Index>& columns, const std::vector<Complex>& values) override {
        const auto m = dimension(rows), n = dimension(cols), nnz = dimension(values.size());
        require(offsets.size() == rows + 1 && columns.size() == values.size(), "CUDA CSR size mismatch");
        require(offsets.front() == 0 && offsets.back() == nnz && std::is_sorted(offsets.begin(), offsets.end()),
                "invalid CUDA CSR row offsets");
        require(std::all_of(columns.begin(), columns.end(), [n](Index col) { return col >= 0 && col < n; }),
                "CUDA CSR column index out of range");
        // cuSPARSE accepts unsorted columns, but does not guarantee correctness for duplicates.
        std::vector<Index> sorted_row;
        for (std::size_t i = 0; i < rows; ++i) {
            const auto first = columns.begin() + offsets[i], last = columns.begin() + offsets[i + 1];
            if (std::is_sorted(first, last)) {
                require(std::adjacent_find(first, last) == last, "duplicate CUDA CSR column in row");
            } else {
                sorted_row.assign(first, last);
                std::sort(sorted_row.begin(), sorted_row.end());
                require(std::adjacent_find(sorted_row.begin(), sorted_row.end()) == sorted_row.end(),
                        "duplicate CUDA CSR column in row");
            }
        }

        Call call(*this);
        auto csr = std::shared_ptr<Csr>(new Csr{device, rows, cols, values.size(), {}, {}, {}},
                                        std::default_delete<Csr>{});
        csr->offsets = allocate(offsets.size(), sizeof(Index), Kind::indices);
        csr->columns = allocate(columns.size(), sizeof(Index), Kind::indices);
        csr->values = allocate(values.size(), state_bytes(), state_kind());
        const void* host_values = values.data();
        std::vector<cuFloatComplex> converted;
        if (fp32) {
            converted.resize(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) converted[i] = zcast<cuFloatComplex>(values[i]);
            host_values = converted.data();
        }
        try {
            enqueue_upload(csr->offsets.get(), offsets.data(), offsets.size() * sizeof(Index));
            enqueue_upload(csr->columns.get(), columns.data(), columns.size() * sizeof(Index));
            enqueue_upload(csr->values.get(), host_values, values.size() * state_bytes());
        } catch (...) {
            cudaStreamSynchronize(stream()); // Keep upload sources alive if only part of the batch was queued.
            throw;
        }
        synchronize_stream();
        if (nnz)
            check(cusparseCreateConstCsr(&csr->descriptor, m, n, nnz, csr->offsets.get(), csr->columns.get(),
                                        csr->values.get(), CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I,
                                        CUSPARSE_INDEX_BASE_ZERO, state_type()), "create cuSPARSE CSR descriptor");
        return {std::move(csr), rows, cols, values.size(), csr_one_norm_bound(cols, columns, values, fp32)};
    }

    void spmm(Array& out, const SparseArray& a, const Array& b, Complex alpha, Complex beta) override {
        Call call(*this);
        require(std::get_deleter<std::default_delete<Csr>>(a.storage) != nullptr, "invalid CUDA CSR matrix");
        const auto& csr = *static_cast<const Csr*>(a.storage.get());
        allocation(csr.values); // Check that the prepared matrix belongs to this stream.
        require(a.rows == csr.rows && a.cols == csr.cols && a.entries == csr.entries, "invalid CUDA CSR view");
        require(b.rows == a.cols && out.rows == a.rows && out.cols == b.cols, "CUDA SpMM shape mismatch");
        const auto* input = state_ptr(b);
        auto* output = state_ptr(out);
        reject_overlap(out, b);
        if (!out.size()) return;

        precision([&](auto z) {
            using Z = decltype(z);
            const auto x = zcast<Z>(alpha), y = zcast<Z>(beta);
            if (!csr.descriptor || (x.x == 0 && x.y == 0)) {
                if (beta != Complex{1, 0}) {
                    scale_batch_kernel<<<blocks(out.size()), block_size, 0, stream()>>>(
                        static_cast<Z*>(output), out.size(), out.size(), out.size(), y);
                    launch_check();
                }
                return;
            }
            const auto handle = lib_.sparse_handle();
            const auto m = dimension(out.rows), n = dimension(out.cols), k = dimension(b.rows);
            constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
            const auto type = state_type();
            std::size_t needed = 0;
            if (n == 1) {
                constexpr auto alg = CUSPARSE_SPMV_CSR_ALG1;
                SparseDenseOperands<cusparseConstDnVecDescr_t, cusparseDnVecDescr_t, cusparseDestroyDnVec> operands;
                check(cusparseCreateConstDnVec(&operands.input, k, input, type), "create cuSPARSE input vector");
                check(cusparseCreateDnVec(&operands.output, m, output, type), "create cuSPARSE output vector");
                check(cusparseSpMV_bufferSize(handle, op, &x, csr.descriptor, operands.input, &y,
                                              operands.output, type, alg, &needed), "query cuSPARSE SpMV workspace");
                check(cusparseSpMV(handle, op, &x, csr.descriptor, operands.input, &y, operands.output,
                                   type, alg, workspace(needed)), "cuSPARSE CSR SpMV");
                return;
            }
            constexpr auto alg = CUSPARSE_SPMM_CSR_ALG1;
            SparseDenseOperands<cusparseConstDnMatDescr_t, cusparseDnMatDescr_t, cusparseDestroyDnMat> operands;
            check(cusparseCreateConstDnMat(&operands.input, k, n, k, input, type, CUSPARSE_ORDER_COL),
                  "create cuSPARSE input descriptor");
            check(cusparseCreateDnMat(&operands.output, m, n, m, output, type, CUSPARSE_ORDER_COL),
                  "create cuSPARSE output descriptor");
            check(cusparseSpMM_bufferSize(handle, op, op, &x, csr.descriptor, operands.input, &y,
                                          operands.output, type, alg, &needed), "query cuSPARSE SpMM workspace");
            check(cusparseSpMM(handle, op, op, &x, csr.descriptor, operands.input, &y, operands.output,
                               type, alg, workspace(needed)), "cuSPARSE CSR SpMM");
        });
    }

    void diagonal_exp(Array& out, const Array& rates, const Array& state, double duration) override {
        Call call(*this);
        require(std::isfinite(duration), "CUDA diagonal exponential requires finite duration");
        require(rates.cols == 1 && rates.rows == state.rows && state.cols &&
                out.rows == state.rows && out.cols == state.cols, "CUDA diagonal exponential shape mismatch");
        const auto rate_kind = allocation(rates.storage).kind;
        require(rate_kind == state_kind() || rate_kind == Kind::complex64, "CUDA diagonal rate precision mismatch");
        check_array(rates, rate_kind);
        check_array(state, state_kind());
        check_array(out, state_kind());
        reject_overlap(out, rates);
        require(!overlaps(out, state) || out.offset == state.offset, "CUDA diagonal exponential partially overlaps state");
        if (!out.size()) return;

        const auto col_tiles = (out.cols - 1) / diagonal_tile_cols + 1;
        const auto tiles = out.rows * col_tiles;
        precision([&](auto z) {
            using Z = decltype(z);
            const auto launch = [&](const auto* values) {
                diagonal_exp_kernel<<<blocks(tiles), block_size, 0, stream()>>>(
                    ptr<Z>(out), values, ptr<Z>(state), out.rows, out.cols, tiles, duration);
            };
            if (rate_kind == Kind::complex64) launch(ptr<cuDoubleComplex>(rates));
            else launch(ptr<cuFloatComplex>(rates));
            launch_check();
        });
    }

    double diagonal_decay_sum(const Array& rates, const Array& state, bool trace,
                              double duration, DecayPart part) override {
        Call call(*this);
        require(rates.cols == 1 && rates.rows == state.rows && (!trace || state.rows == state.cols),
                "CUDA diagonal decay sum dimension mismatch");
        return precision([&](auto z) {
            using Z = decltype(z);
            const auto sum = [&](auto rate_type) {
                using Rate = decltype(rate_type);
                const ReadDiagonalDecay<Z, Rate> read{ptr<Rate>(rates), ptr<Z>(state), state.rows,
                                                     duration, part, trace};
                return reduce<double>(trace ? state.rows : state.size(), read, RealSum{});
            };
            return allocation(rates.storage).kind == Kind::complex64
                ? sum(cuDoubleComplex{}) : sum(cuFloatComplex{});
        });
    }

    Complex dot(const Array& a, const Array& b) override {
        Call call(*this);
        const auto result = precision([&](auto z) {
            using Z = decltype(z);
            const auto* ap = ptr<Z>(a);
            const auto* bp = ptr<Z>(b);
            require(a.size() == b.size(), "CUDA dot size mismatch");
            return reduce<cuDoubleComplex>(a.size(), ReadDot<Z>{ap, bp}, ComplexSum{});
        });
        return {result.x, result.y};
    }

    std::vector<double> squared_norms(const std::vector<Array>& arrays) override {
        if (arrays.size() <= 1) return Runtime::squared_norms(arrays);
        Call call(*this);
        std::vector<double> weights(arrays.size());
        const auto bytes = product(weights.size(), sizeof(double));
        auto* out = static_cast<double*>(workspace(bytes));
        precision([&](auto z) {
            using Z = decltype(z);
            for (std::size_t i = 0; i < arrays.size(); ++i) {
                const auto& a = arrays[i];
                reduce_to(out + i, a.size(), ReadNormSquared<Z>{ptr<Z>(a)}, RealSum{});
            }
        });
        to_host(weights.data(), out, bytes);
        synchronize_stream();
        return weights;
    }

    Complex trace(const Array& a) override {
        Call call(*this);
        require(a.rows == a.cols, "CUDA trace requires a square matrix");
        const auto result = precision([&](auto z) {
            using Z = decltype(z);
            return reduce<cuDoubleComplex>(a.rows, ReadTrace<Z>{ptr<Z>(a), a.rows + 1}, ComplexSum{});
        });
        return {result.x, result.y};
    }

    double max_abs(const Array& a) override {
        Call call(*this);
        return state_max_abs(a);
    }

    double one_norm(const Array& a) override {
        Call call(*this);
        return precision([&](auto z) {
            using Z = decltype(z);
            return max_column_sum(a.rows, a.cols, ReadAbs<Z>{ptr<Z>(a)});
        });
    }

    Array absolute_column_sums(const Array& a) override {
        Call call(*this);
        check_array(a, state_kind());
        auto result = make_state(1, a.cols);
        if (!a.cols) return result;
        const auto count = static_cast<int>((std::min)(a.cols, std::size_t{max_blocks}));
        precision([&](auto z) {
            using Z = decltype(z);
            column_sum_kernel<false><<<count, block_size, 0, stream()>>>(
                ptr<Z>(result), ReadAbs<Z>{ptr<Z>(a)}, a.rows, a.cols);
            launch_check();
        });
        return result;
    }

    double spectral_residual(const Array& residuals, const Array& eigenvalues,
                             const Array& projected, double duration) override {
        Call call(*this);
        return precision([&](auto z) {
            using Z = decltype(z);
            const ReadSpectralResidual<Z> read{ptr<Z>(residuals), ptr<Z>(eigenvalues), ptr<Z>(projected), duration};
            require(residuals.size() == projected.rows && eigenvalues.size() == projected.rows,
                    "CUDA spectral residual size mismatch");
            if (!std::isfinite(duration)) return std::numeric_limits<double>::infinity();
            return max_column_sum(projected.rows, projected.cols, read);
        });
    }

    double error(const Array& a, const Array& b, const Array& delta,
                 double rtol, double atol) override {
        Call call(*this);
        require(std::isfinite(rtol) && std::isfinite(atol) && rtol >= 0 && atol >= 0,
                "CUDA error tolerances must be finite and nonnegative");
        return precision([&](auto z) {
            using Z = decltype(z);
            const ReadError<Z> read{ptr<Z>(a), ptr<Z>(b), ptr<Z>(delta), rtol, atol};
            require(a.size() == b.size() && a.size() == delta.size(), "CUDA error size mismatch");
            return reduce<double>(a.size(), read, Maximum{});
        });
    }

    double lowest_eigenvalue(const Array& a) override {
        Call call(*this);
        require(a.rows == a.cols && a.rows > 0, "CUDA Hermitian solve requires a nonempty square matrix");
        require(std::isfinite(state_max_abs(a)), "CUDA Hermitian solve requires finite input");
        auto matrix = make_state(a.rows, a.cols);
        copy_state(matrix.storage.get(), state_ptr(a), a.size());
        const auto n = dimension(a.rows);
        const auto real_type = fp32 ? CUDA_R_32F : CUDA_R_64F;
        const auto type = state_type();
        const auto values = allocate(a.rows, fp32 ? sizeof(float) : sizeof(double));
        constexpr auto mode = CUSOLVER_EIG_MODE_NOVECTOR;
        constexpr auto triangle = CUBLAS_FILL_MODE_LOWER;
        std::size_t device_bytes = 0, host_bytes = 0;
        check(cusolverDnXsyevd_bufferSize(lib_.solver, lib_.params, mode, triangle, n, type,
                                        matrix.storage.get(), n, real_type, values.get(), type,
                                        &device_bytes, &host_bytes), "query cuSOLVER eigensolver workspace");
        auto work = allocate(device_bytes, 1);
        std::vector<char> host_work(host_bytes);
        check(cusolverDnXsyevd(lib_.solver, lib_.params, mode, triangle, n, type,
                             matrix.storage.get(), n, real_type, values.get(), type,
                             work.get(), device_bytes, host_work.data(), host_bytes, info_ptr()),
              "cuSOLVER Hermitian eigensolve");
        float single = 0;
        double result = 0;
        if (fp32) to_host(&single, values.get(), sizeof(single));
        else to_host(&result, values.get(), sizeof(result));
        check_info("cuSOLVER Hermitian eigensolve", "CUDA Hermitian eigensolver did not converge");
        if (fp32) result = single;
        if (!std::isfinite(result)) throw std::runtime_error("nonfinite CUDA eigenvalue");
        return result;
    }

    std::size_t eigenbasis_limit() const noexcept override {
#if CUDART_VERSION >= 13020
        return fp32 ? 0 : 2048;
#else
        return 0;
#endif
    }

    Eigenbasis eigenbasis(const Array& a) override {
        if(!a.rows || a.rows>eigenbasis_limit())return {};
        return general_eigenvectors(a);
    }

    Eigenbasis general_eigenvectors(const Array& a) {
#if CUDART_VERSION >= 13020
        Call call(*this);
        require(a.rows == a.cols, "CUDA eigenbasis requires a square matrix");
        if (!a.rows) return {};
        const auto* input = state_ptr(a);
        auto matrix = make_state(a.rows, a.cols);
        Eigenbasis basis{make_state(a.rows, 1), make_state(a.rows, a.cols)};
        const auto n = dimension(a.rows);
        const auto type = state_type();
        constexpr auto left = CUSOLVER_EIG_MODE_NOVECTOR;
        constexpr auto right = CUSOLVER_EIG_MODE_VECTOR;
        const auto unsupported = [](cusolverStatus_t status) {
            return status == CUSOLVER_STATUS_NOT_SUPPORTED || status == CUSOLVER_STATUS_ARCH_MISMATCH;
        };
        std::size_t device_bytes = 0, host_bytes = 0;
        const auto query = cusolverDnXgeev_bufferSize(
            lib_.solver, lib_.params, left, right, n, type, matrix.storage.get(), n,
            type, basis.values.storage.get(), type, nullptr, 1, type, basis.vectors.storage.get(), n,
            type, &device_bytes, &host_bytes);
        if (unsupported(query)) return {};
        check(query, "query cuSOLVER general eigensolver workspace");

        auto device_work = device_bytes ? allocate(device_bytes, 1) : std::shared_ptr<void>{};
        void* host_ptr = nullptr;
        if (host_bytes) check(cudaMallocHost(&host_ptr, host_bytes), "allocate cuSOLVER pinned host workspace");
        const std::unique_ptr<void, decltype(&cudaFreeHost)> host_work(host_ptr, cudaFreeHost);
        copy_state(matrix.storage.get(), input, a.size());
        const auto status = cusolverDnXgeev(
            lib_.solver, lib_.params, left, right, n, type, matrix.storage.get(), n,
            type, basis.values.storage.get(), type, nullptr, 1, type, basis.vectors.storage.get(), n,
            type, device_work.get(), device_bytes, host_work.get(), host_bytes, info_ptr());
        if (status != CUSOLVER_STATUS_SUCCESS) {
            synchronize_stream(); // Keep the pinned workspace alive until any queued work is done.
            if (unsupported(status)) return {};
            check(status, "cuSOLVER general eigensolve");
        }
        const auto info = read_scalar(info_ptr());
        if (info > 0) return {};
        if (info < 0)
            throw std::runtime_error("cuSOLVER general eigensolve: invalid argument " + std::to_string(-info));
        return basis;
#else
        (void)a;
        return {};
#endif
    }

    Eigenbasis complete_eigenbasis(const Array& a,bool hermitian) override {
        if(!hermitian) {
            auto result=general_eigenvectors(a);
            if(!result.vectors.storage)
                throw std::runtime_error("general eigenvectors require supported cuSOLVER GEEV on this CUDA Runtime");
            return result;
        }
        Call call(*this);
        require(a.rows==a.cols && a.rows>0,"CUDA Hermitian solve requires a nonempty square matrix");
        require(std::isfinite(state_max_abs(a)),"CUDA Hermitian solve requires finite input");
        auto matrix=make_state(a.rows,a.cols);
        copy_state(matrix.storage.get(),state_ptr(a),a.size());
        const auto n=dimension(a.rows);
        const auto type=state_type();
        const auto real_type=fp32?CUDA_R_32F:CUDA_R_64F;
        const auto values=allocate(a.rows,fp32?sizeof(float):sizeof(double));
        constexpr auto mode=CUSOLVER_EIG_MODE_VECTOR;
        constexpr auto triangle=CUBLAS_FILL_MODE_LOWER;
        std::size_t device_bytes=0,host_bytes=0;
        check(cusolverDnXsyevd_bufferSize(lib_.solver,lib_.params,mode,triangle,n,type,
              matrix.storage.get(),n,real_type,values.get(),type,&device_bytes,&host_bytes),
              "query cuSOLVER Hermitian eigenvectors workspace");
        auto work=allocate(device_bytes,1);
        std::vector<char> host_work(host_bytes);
        check(cusolverDnXsyevd(lib_.solver,lib_.params,mode,triangle,n,type,matrix.storage.get(),n,
              real_type,values.get(),type,work.get(),device_bytes,host_work.data(),host_bytes,info_ptr()),
              "cuSOLVER Hermitian eigenvectors");
        std::vector<Complex> host_values(a.rows);
        if(fp32) {
            std::vector<float> real(a.rows);
            to_host(real.data(),values.get(),real.size()*sizeof(float));
            std::copy(real.begin(),real.end(),host_values.begin());
        } else {
            std::vector<double> real(a.rows);
            to_host(real.data(),values.get(),real.size()*sizeof(double));
            std::copy(real.begin(),real.end(),host_values.begin());
        }
        check_info("cuSOLVER Hermitian eigenvectors","CUDA Hermitian eigensolver did not converge");
        return {upload(a.rows,1,host_values.data()),std::move(matrix)};
    }

    Factorization factor(const Array& a) override {
        Call call(*this);
        require(a.rows == a.cols, "CUDA LU requires a square matrix");
        if (!std::isfinite(state_max_abs(a))) throw std::runtime_error("CUDA LU requires finite input");
        auto matrix = make_state(a.rows, a.cols);
        auto factorization = std::shared_ptr<LU>(new LU{matrix, {}}, std::default_delete<LU>{});
        if (!a.rows) return {std::move(factorization)};
        copy_state(matrix.storage.get(), state_ptr(a), a.size());
        const auto n = dimension(a.rows);
        const auto type = state_type();
        factorization->pivots = allocate(a.rows, sizeof(std::int64_t));
        std::size_t device_bytes = 0, host_bytes = 0;
        check(cusolverDnXgetrf_bufferSize(lib_.solver, lib_.params, n, n, type,
                                        matrix.storage.get(), n, type, &device_bytes, &host_bytes),
              "query cuSOLVER LU workspace");
        auto work = allocate(device_bytes, 1);
        std::vector<char> host_work(host_bytes);
        check(cusolverDnXgetrf(lib_.solver, lib_.params, n, n, type, matrix.storage.get(), n,
                             static_cast<std::int64_t*>(factorization->pivots.get()), type, work.get(), device_bytes,
                             host_work.data(), host_bytes, info_ptr()), "cuSOLVER LU factorization");
        check_info("cuSOLVER LU factorization", "singular CUDA LU factorization");
        if (!std::isfinite(state_max_abs(matrix))) throw std::runtime_error("nonfinite CUDA LU factors");
        return {std::move(factorization)};
    }

    Array solve(const Factorization& factorization, const Array& rhs) override {
        Call call(*this);
        require(std::get_deleter<std::default_delete<LU>>(factorization.storage) != nullptr,
                "invalid CUDA LU factorization");
        const auto& lu = *static_cast<const LU*>(factorization.storage.get());
        const auto* matrix = state_ptr(lu.matrix);
        const auto* source = state_ptr(rhs);
        require(lu.matrix.rows == rhs.rows, "CUDA LU solve shape mismatch");
        auto result = make_state(rhs.rows, rhs.cols);
        if (!rhs.size()) return result;
        copy_state(result.storage.get(), source, rhs.size());
        const auto n = dimension(rhs.rows);
        const auto type = state_type();
        check(cusolverDnXgetrs(lib_.solver, lib_.params, CUBLAS_OP_N, n, dimension(rhs.cols), type,
                             matrix, n, static_cast<const std::int64_t*>(lu.pivots.get()), type,
                             result.storage.get(), n, info_ptr()), "cuSOLVER LU solve");
        check_info("cuSOLVER LU solve", "CUDA LU solve failed");
        const auto nonfinite = precision([&](auto z) {
            using Z = decltype(z);
            return reduce<double>(result.size(), ReadNonfinite<Z>{ptr<Z>(result)}, Maximum{});
        });
        if (nonfinite != 0) throw std::runtime_error("nonfinite CUDA LU solution");
        return result;
    }

    Program program(const std::vector<Instruction>& code) override {
        Call call(*this);
        for (std::size_t i = 0; i < code.size(); ++i) {
            const auto& op = code[i];
            const auto operand = [&](std::int32_t j) {
                require(j >= 0 && static_cast<std::size_t>(j) < i, "scalar operand is not an earlier register");
            };
            switch (op.op) {
            case Op::constant: case Op::time: break;
            case Op::callback: throw std::invalid_argument("CUDA scalar programs do not support callbacks");
            case Op::add: case Op::multiply: case Op::divide: case Op::power: case Op::select_interval:
                operand(op.b);
                [[fallthrough]];
            case Op::negate: case Op::conjugate: case Op::exp: case Op::sin: case Op::cos:
            case Op::sqrt: case Op::log: case Op::abs:
                operand(op.a);
                break;
            default: throw std::invalid_argument("unknown scalar instruction");
            }
        }
        auto data = allocate(code.size(), sizeof(Instruction), Kind::instructions);
        upload_bytes(data.get(), code.data(), code.size() * sizeof(Instruction));
        return {std::move(data), code.size()};
    }

    void evaluate(const Program& code, double time, Array& registers) override {
        Call call(*this);
        const auto& record = allocation(code.storage);
        auto* reg = ptr<cuDoubleComplex>(registers);
        require(record.kind == Kind::instructions && record.count == code.size, "invalid CUDA scalar program");
        require(code.size <= registers.size(), "CUDA scalar register count mismatch");
        require(std::isfinite(time), "CUDA scalar evaluation requires finite time");
        if (!code.size) return;
        evaluate_kernel<<<1, 1, 0, stream()>>>(static_cast<const Instruction*>(code.storage.get()),
                                              code.size, time, reg);
        launch_check();
    }

    Array registers(std::size_t size, const Complex* initial) override {
        Call call(*this);
        auto out = make_array(size, 1, Kind::complex64);
        if (initial)
            upload_bytes(out.storage.get(), initial, size * sizeof(Complex));
        return out;
    }

    void series(Array& out, const std::vector<SeriesTerm>& terms, const Array& registers) override {
        Call call(*this);
        check_array(out, state_kind());
        if (terms.empty()) {
            precision([&](auto z) { fill_state(ptr<decltype(z)>(out), out.size(), z); });
            return;
        }
        const auto* reg = ptr<cuDoubleComplex>(registers);
        reject_overlap(out, registers);
        for (const auto& term : terms) {
            check_array(term.matrix, state_kind());
            require(term.matrix.rows == out.rows && term.matrix.cols == out.cols, "CUDA series shape mismatch");
            require(term.coefficient >= 0 && static_cast<std::size_t>(term.coefficient) < registers.size(),
                    "CUDA series coefficient out of range");
            reject_overlap(out, term.matrix);
        }
        if (!out.size()) return;
        precision([&](auto z) {
            using Z = decltype(z);
            auto* target = ptr<Z>(out);
            for (std::size_t first = 0; first < terms.size(); first += batch_size) {
                Combination<Z, Index> batch{};
                batch.size = static_cast<int>((std::min)(terms.size() - first, std::size_t{batch_size}));
                for (int j = 0; j < batch.size; ++j) {
                    batch.inputs[j] = ptr<Z>(terms[first + j].matrix);
                    batch.weights[j] = terms[first + j].coefficient;
                }
                combination_kernel<<<blocks(out.size()), block_size, 0, stream()>>>(
                    target, out.size(), batch, reg, first != 0);
                launch_check();
            }
        });
    }

    void seed(std::uint64_t value) override {
        Call call(*this);
        reseed(value);
    }

    double uniform() override {
        std::lock_guard lock(calls_);
        if (next_uniform_ == uniform_batch_size) {
            DeviceScope on_device(device);
            check(on_device.status, "select CUDA device");
            auto* values = static_cast<double*>(rng_batch_.get());
            uniform_batch_kernel<<<1, 1, 0, stream()>>>(static_cast<Rng*>(rng_.get()), values);
            launch_check();
            to_host(readback_.data->uniform, values, sizeof(readback_.data->uniform));
            synchronize_stream();
            next_uniform_ = 0;
        }
        return readback_.data->uniform[next_uniform_++];
    }

    void synchronize() override {
        Call call(*this);
        synchronize_stream();
    }
};

} // namespace

std::shared_ptr<Runtime> cuda_runtime(bool fp32, int device, std::uint64_t seed) {
#ifdef HILBERA_CUDA_WHEEL
    int driver = 0;
    if (cudaDriverGetVersion(&driver) != cudaSuccess || driver < CUDART_VERSION)
        throw std::runtime_error("Hilbera CUDA requires an NVIDIA driver supporting CUDA 13.2 or later");
#endif
    return std::make_shared<CudaRuntime>(fp32, device, seed);
}

} // namespace hb
