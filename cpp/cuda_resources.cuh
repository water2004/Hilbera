#pragma once

#include "runtime.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusparse.h>

#include <algorithm>
#include <limits>
#include <string>

namespace hb::cuda_detail {

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}

inline void check(cusolverStatus_t status, const char* operation) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuSOLVER status " +
                                 std::to_string(static_cast<int>(status)));
}

inline void check(cusparseStatus_t status, const char* operation) {
    if (status != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
}

inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

inline std::size_t product(std::size_t a, std::size_t b) {
    if (b != 0 && a > (std::numeric_limits<std::size_t>::max)() / b)
        throw std::overflow_error("CUDA array size overflow");
    return a * b;
}

class DeviceScope {
    int previous_ = -1;
    bool restore_ = false;
public:
    cudaError_t status;

    explicit DeviceScope(int device) noexcept : status(cudaGetDevice(&previous_)) {
        if (status == cudaSuccess && previous_ != device) {
            status = cudaSetDevice(device);
            restore_ = status == cudaSuccess;
        }
    }
    DeviceScope(const DeviceScope&) = delete;
    ~DeviceScope() { if (restore_) cudaSetDevice(previous_); }
};

struct Stream {
    const int device;
    cudaStream_t handle = nullptr;
    cudaMemPool_t pool = nullptr;

    explicit Stream(int ordinal) : device(ordinal) {
        require(ordinal >= 0, "CUDA device ordinal must be nonnegative");
        DeviceScope on_device(device);
        check(on_device.status, "select CUDA device");
        int supported = 0;
        check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device),
              "query CUDA memory pool support");
        if (supported) {
            cudaMemPoolProps props{};
            props.allocType = cudaMemAllocationTypePinned;
            props.location.type = cudaMemLocationTypeDevice;
            props.location.id = device;
            const auto status = cudaMemPoolCreate(&pool, &props);
            if (status == cudaErrorNotSupported) {
                cudaGetLastError();
                pool = nullptr;
            } else {
                check(status, "create CUDA memory pool");
            }
        }
        try {
            if (pool) {
                // Reuse small temporaries across scalar waits without changing the device's default pool.
                std::uint64_t retained = 32 * 1024 * 1024;
                check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &retained),
                      "set CUDA memory pool release threshold");
            }
            check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "create CUDA stream");
        } catch (...) {
            if (pool) cudaMemPoolDestroy(pool);
            throw;
        }
    }
    ~Stream() {
        DeviceScope on_device(device);
        if (on_device.status == cudaSuccess) {
            cudaStreamDestroy(handle);
            if (pool) cudaMemPoolDestroy(pool);
        }
    }
};

struct Libraries {
    const Stream& stream;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    cusolverDnParams_t params = nullptr;
    cusparseHandle_t sparse = nullptr;

    explicit Libraries(const Stream& s) : stream(s) {
        DeviceScope on_device(s.device);
        check(on_device.status, "select CUDA device");
        try {
            check(cublasCreate(&blas), "create cuBLAS handle");
            check(cublasSetStream(blas, s.handle), "set cuBLAS stream");
            check(cusolverDnCreate(&solver), "create cuSOLVER handle");
            check(cusolverDnSetStream(solver, s.handle), "set cuSOLVER stream");
            check(cusolverDnCreateParams(&params), "create cuSOLVER parameters");
        } catch (...) {
            release();
            throw;
        }
    }
    ~Libraries() {
        DeviceScope on_device(stream.device);
        if (on_device.status == cudaSuccess) {
            cudaStreamSynchronize(stream.handle);
            release();
        }
    }
    cusparseHandle_t sparse_handle() {
        if (!sparse) {
            cusparseHandle_t handle = nullptr;
            check(cusparseCreate(&handle), "create cuSPARSE handle");
            const auto status = cusparseSetStream(handle, stream.handle);
            if (status != CUSPARSE_STATUS_SUCCESS) {
                cusparseDestroy(handle);
                check(status, "set cuSPARSE stream");
            }
            sparse = handle;
        }
        return sparse;
    }
private:
    void release() noexcept {
        if (sparse) cusparseDestroy(sparse);
        if (params) cusolverDnDestroyParams(params);
        if (solver) cusolverDnDestroy(solver);
        if (blas) cublasDestroy(blas);
    }
};

enum class Kind { complex32, complex64, indices, instructions, scratch };

// The deleter also records the allocation's extent and keeps its stream alive,
// so freeing a view on a different thread is ordered after all queued uses.
struct DeviceDelete {
    std::shared_ptr<Stream> stream;
    Kind kind;
    std::size_t count;
    Index lo = 0, hi = -1;

    void operator()(void* ptr) const noexcept {
        DeviceScope on_device(stream->device);
        if (on_device.status != cudaSuccess) return;
        if (stream->pool) cudaFreeAsync(ptr, stream->handle);
        else cudaFree(ptr);
    }
};

inline std::shared_ptr<void> allocate_buffer(const std::shared_ptr<Stream>& stream,
                                             std::size_t count, std::size_t item_size,
                                             Kind kind = Kind::scratch, Index lo = 0, Index hi = -1) {
    const auto bytes = (std::max)(std::size_t{1}, product(count, item_size));
    void* ptr = nullptr;
    if (stream->pool)
        check(cudaMallocFromPoolAsync(&ptr, bytes, stream->pool, stream->handle), "allocate CUDA buffer");
    else check(cudaMalloc(&ptr, bytes), "allocate CUDA buffer");
    return {ptr, DeviceDelete{stream, kind, count, lo, hi}};
}

inline const DeviceDelete& allocation_record(const Stream& stream, const std::shared_ptr<void>& storage) {
    const auto* record = std::get_deleter<DeviceDelete>(storage);
    require(record && record->stream.get() == &stream, "buffer belongs to another runtime");
    return *record;
}

} // namespace hb::cuda_detail
