#include "runtime/runtime.hpp"
#include "runtime_abi.hpp"

#include <nanobind/nanobind.h>

namespace nb = nanobind;

NB_MODULE(_cuda, module) {
    // A distinct extension keeps the CPU module independent of CUDA DLLs.
    module.attr("runtime_abi") = hb::runtime_abi;
    module.def("runtime", [](bool fp32, int device, std::uint64_t seed) {
        std::shared_ptr<hb::Runtime> runtime;
        {
            nb::gil_scoped_release release;
            runtime = hb::cuda_runtime(fp32, device, seed);
        }
        return nb::capsule(new std::shared_ptr<hb::Runtime>(std::move(runtime)),
                           hb::runtime_abi, [](void* pointer) noexcept {
            delete static_cast<std::shared_ptr<hb::Runtime>*>(pointer);
        });
    });
}
