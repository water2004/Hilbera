#include "bindings/maps.hpp"
#include "bindings/execution_leaf.hpp"
#include "bindings/algebra_models.hpp"
#include "execution/maps.hpp"
#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
namespace {
struct LanguageAdapters {
    ForeignOwnerPtr callback;
    EnvironmentResolver resolve;
    ExternalEvolution external;
    LanguageAdapters(nb::object choose,nb::object adapter) {
        auto choice=std::make_shared<ForeignOwner>(choose);
        resolve=[choice](const Contexts& owners,const std::shared_ptr<const algebra::StageMetadata>& stage){
            nb::gil_scoped_acquire acquire;
            return nb::cast<std::shared_ptr<Context>>(choice->get()(owners,stage_object(stage)));
        };
        if(!adapter.is_none()) {
            callback=std::make_shared<ForeignOwner>(adapter);
            external=[owner=callback](const algebra::IntervalPtr& interval,const algebra::Space& space,
                const std::vector<Index>& silent,std::shared_ptr<Context> context,const Array& value,bool matrix){
                nb::gil_scoped_acquire acquire;
                return nb::cast<Array>(owner->get()(interval,space,silent,std::move(context),value,matrix));
            };
        }
    }
};
}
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
        .def("solve",[](MapPlan& plan,const algebra::Expr& rhs,std::optional<double> rtol,std::optional<double> atol){
            return plan.solve(rhs,{rtol,atol});
        },"rhs"_a,"rtol"_a=nb::none(),"atol"_a=nb::none(),nogil());
    module.def("prepare_map_plan",[](const algebra::MapPtr& map,const Contexts& owners,
           nb::object choose,nb::object external) {
        LanguageAdapters adapters(choose,external);
        std::shared_ptr<MapPlan> result;
        {nb::gil_scoped_release release;result=prepare_map(map,owners,adapters.resolve,adapters.external);}
        if(result->requires_adapter && adapters.callback)result->adapter_metadata=std::make_shared<PythonStage>(adapters.callback);
        return result;
    },"map"_a,"owners"_a,"choose"_a,"external"_a.none()=nb::none());
    module.def("apply_operator_map",[](const algebra::MapPtr& map,const algebra::Expr& state,
                   nb::object choose,nb::object external,bool selected){
        LanguageAdapters adapters(choose,external);
        nb::gil_scoped_release release;
        return apply_map(map,state,adapters.resolve,adapters.external,selected);
    },"map"_a,"state"_a,"choose"_a,"external"_a.none(),"selected"_a);
    module.def("solve_operator_map",[](const algebra::MapPtr& map,const algebra::Expr& state,const algebra::Space& space,
                   nb::object choose,nb::object external,bool selected,std::optional<double> rtol,std::optional<double> atol){
        LanguageAdapters adapters(choose,external);
        nb::gil_scoped_release release;
        return solve_map(map,state,space,adapters.resolve,adapters.external,selected,{rtol,atol});
    },"map"_a,"state"_a,"space"_a,"choose"_a,"external"_a.none(),"selected"_a,"rtol"_a=nb::none(),"atol"_a=nb::none());
    module.def("export_map_plan",&export_map,nogil());
}
}
