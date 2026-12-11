#include "bindings/operations.hpp"
#include "bindings/foreign.hpp"
#include "execution/operations.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
void bind_operations(nb::module_& module) {
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    nb::class_<OperationValue>(module,"NativeOperationValue")
        .def_ro("expression",&OperationValue::expression)
        .def_ro("pure",&OperationValue::pure)
        .def_ro("positive",&OperationValue::positive)
        .def_ro("normalized",&OperationValue::normalized);
    nb::class_<MeasurementOutcome>(module,"NativeMeasurementOutcome")
        .def_ro("probability",&MeasurementOutcome::probability)
        .def_ro("value",&MeasurementOutcome::value);
    module.def("validate_expression",&validate_expression,"context"_a,"expression"_a,"pure"_a,"positive"_a=false,nogil());
    module.def("validated_buffer",&validated_buffer,nogil());
    module.def("state_resident",&state_resident,"context"_a,"expression"_a,"pure"_a,"positive"_a=false,nogil());
    module.def("norm_expression",&norm_expression,nogil());
    module.def("normalize_expression",&normalize_expression,nogil());
    module.def("trace_expression",&trace_expression,"context"_a,"expression"_a,"space"_a=algebra::Space{},nogil());
    module.def("expectation_expression",&expectation_expression,"context"_a,"state"_a,"operation"_a,
               "pure"_a,"positive"_a=false,nogil());
    module.def("partial_trace_expression",&partial_trace_expression,"context"_a,"expression"_a,"discarded"_a,
               "pure"_a,"density"_a=false,"positive"_a=false,nogil());
    module.def("density_diagnostics",[](Context& context,const algebra::Expr& expression) {
        DensityDiagnostics values;
        {nb::gil_scoped_release release;values=density_diagnostics(context,expression);}
        nb::dict result;
        result["trace"]=values.trace;
        result["hermiticity_error"]=values.hermiticity_error;
        result["minimum_eigenvalue"]=values.minimum_eigenvalue;
        return result;
    });
    module.def("instrument_storage_info",[](const algebra::InstrumentPtr& instrument) {
        StorageInfo info;
        {nb::gil_scoped_release release;info=instrument_storage_info(instrument);}
        auto execution=nb::module_::import_("hilbera.numerics.execution").attr("_execution");
        nb::list owners;
        for(const auto& owner:info.owners) {
            nb::object device=owner->runtime->device<0 ? nb::none() : nb::cast(owner->runtime->device);
            owners.append(execution(owner->backend,device,owner->runtime->fp32 ? "fp32" : "fp64"));
        }
        return nb::make_tuple(nb::tuple(owners),info.single_history);
    });
    module.def("measurement_outcomes_native",&measurement_outcomes,"context"_a,"state"_a,"instrument"_a,
               "pure"_a,"positive"_a=false,nogil());
    module.def("measure_native",&measure,"context"_a,"state"_a,"instrument"_a,"pure"_a,
               "positive"_a=false,"uniform"_a.none()=nb::none(),nogil());
}
} // namespace hb::bindings
