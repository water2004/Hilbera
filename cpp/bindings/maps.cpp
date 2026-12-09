#include "bindings/maps.hpp"
#include "bindings/execution_leaf.hpp"
#include "bindings/algebra_models.hpp"
#include "execution/maps.hpp"
#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
void bind_maps(nb::module_& module) {
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    nb::class_<MapPlan>(module,"NativeMapPlan",nb::dynamic_attr())
        .def_prop_ro("output",[](const MapPlan& plan){return python_execution(plan.output);})
        .def_prop_ro("output_context",[](const MapPlan& plan){return plan.output;})
        .def_ro("homogeneous",&MapPlan::homogeneous)
        .def_ro("has_callback",&MapPlan::has_callback)
        .def_ro("single",&MapPlan::single_history)
        .def("apply",&MapPlan::apply,nogil())
        .def("matrix",&MapPlan::matrix,"retain"_a=true,nogil())
        .def("solve",&MapPlan::solve,nogil());
    module.def("prepare_map_plan",[](const algebra::MapPtr& map,const Contexts& owners,
           nb::object choose,nb::object external) {
        auto choice=std::make_shared<ForeignOwner>(choose);
        EnvironmentResolver resolver=[choice](const Contexts& owners,const std::shared_ptr<const algebra::StageMetadata>& stage) {
            nb::gil_scoped_acquire acquire;
            return nb::cast<std::shared_ptr<Context>>(choice->get()(owners,stage_object(stage)));
        };
        ForeignOwnerPtr callback;
        ExternalEvolution adapter;
        if(!external.is_none()){
            callback=std::make_shared<ForeignOwner>(external);
            adapter=[callback](const algebra::IntervalPtr& interval,const algebra::Space& space,
                const std::vector<Index>& silent,std::shared_ptr<Context> context,const Array& value,bool matrix){
                nb::gil_scoped_acquire acquire;
                return nb::cast<Array>(callback->get()(interval,space,silent,std::move(context),value,matrix));
            };
        }
        std::shared_ptr<MapPlan> result;
        {nb::gil_scoped_release release;result=prepare_map(map,owners,resolver,adapter);}
        if(callback)result->adapter_metadata=std::make_shared<PythonStage>(callback);
        return result;
    },"map"_a,"owners"_a,"choose"_a,"external"_a.none()=nb::none());
    module.def("export_map_plan",&export_map,nogil());
}
}
