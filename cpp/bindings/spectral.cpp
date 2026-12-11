#include "bindings/spectral.hpp"
#include "execution/spectral.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
void bind_spectral(nb::module_& module) {
    using execution::SpectralResult;
    nb::class_<SpectralResult>(module,"NativeSpectralResult")
        .def_ro("values",&SpectralResult::values)
        .def_ro("states",&SpectralResult::states)
        .def_ro("largest_block",&SpectralResult::largest_block)
        .def_ro("numerical_elements",&SpectralResult::numerical_elements)
        .def_ro("product_factors",&SpectralResult::product_factors)
        .def_ro("blocks",&SpectralResult::blocks)
        .def_ro("max_local_relative_residual",&SpectralResult::max_local_relative_residual)
        .def_ro("max_local_orthogonality_error",&SpectralResult::max_local_orthogonality_error)
        .def_ro("cache_hit",&SpectralResult::cache_hit)
        .def_ro("krylov_iterations",&SpectralResult::krylov_iterations)
        .def_ro("max_krylov_dimension",&SpectralResult::max_krylov_dimension)
        .def_ro("partial",&SpectralResult::partial);
    module.def("eigendecomposition",&execution::eigendecomposition,"context"_a,"expression"_a,
               "space"_a=algebra::Space{},"hermitian"_a=true,"count"_a=0,"largest"_a=false,
               "rtol"_a=-1.,"atol"_a=0.,nb::call_guard<nb::gil_scoped_release>());
}
}
