#include "bindings/plans.hpp"
#include "bindings/foreign.hpp"
#include "algebra/models.hpp"
#include "execution/model_plan.hpp"
#include "structure/lindblad.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <new>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
void bind_plans(nb::module_& module) {
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    nb::class_<EvolutionOptions>(module,"EvolutionOptions")
        .def(nb::init<>())
        .def("__init__",[](EvolutionOptions* self,double start,double duration,double rtol,double atol,double max_step,
                          std::vector<std::pair<double,double>> segments) {
            new(self) EvolutionOptions{start,duration,rtol,atol,max_step,std::move(segments)};
        },"start"_a,"duration"_a,"rtol"_a,"atol"_a,"max_step"_a,"segments"_a)
        .def_rw("start",&EvolutionOptions::start).def_rw("duration",&EvolutionOptions::duration)
        .def_rw("rtol",&EvolutionOptions::rtol).def_rw("atol",&EvolutionOptions::atol)
        .def_rw("max_step",&EvolutionOptions::max_step).def_rw("segments",&EvolutionOptions::segments);
    nb::class_<Kernel>(module,"NativeKernel",nb::dynamic_attr())
        .def_ro("space",&Kernel::space).def_ro("coherent_terms",&Kernel::coherent).def_ro("channels",&Kernel::channels)
        .def_ro("analysis",&Kernel::analysis).def_ro("positions",&Kernel::positions)
        .def_prop_ro("core",[](Kernel& kernel){
            std::shared_ptr<Generator> value;
            {nb::gil_scoped_release release;value=kernel.core();}
            auto result=nb::cast(value);
            ForeignOwners owners;collect_foreign(owners,kernel);
            if(!owners.empty())anchor_foreign(result,owners);
            return result;
        })
        .def_prop_ro("verified_hamiltonian",&Kernel::verified_hamiltonian,nogil())
        .def("restricted",&Kernel::restricted,"positions"_a,"byte_budget"_a=std::numeric_limits<std::size_t>::max(),nogil())
        .def_prop_ro("restricted_cache_info",&Kernel::restricted_cache_info,nogil())
        .def_prop_ro("storage_bytes",[](Kernel& kernel){
            ContextTransaction transaction(*kernel.context.lock(),kernel.coherent,kernel.channels);
            return kernel.storage_bytes();
        },nogil())
        .def_prop_ro("factor_modes",[](Kernel& kernel) {
            nb::list out;std::vector<structure::FactorModes> modes;
            {nb::gil_scoped_release release;modes=kernel.factor_modes();}
            for(const auto& factor:modes) out.append(nb::make_tuple(factor.axes));
            return nb::tuple(out);
        })
        .def_prop_ro("callback_factors",&Kernel::callback_factors,nogil())
        .def_prop_ro("static_drift",&Kernel::static_drift,nogil())
        .def_prop_ro("waiting_frequency",&Kernel::waiting_frequency,nogil())
        .def("waiting",[](Kernel& kernel,double duration,bool mixed){
            std::shared_ptr<NoJumpFlow> value;
            {nb::gil_scoped_release release;value=kernel.waiting(duration,mixed);}
            auto result=nb::cast(value);
            if(value){ForeignOwners owners;collect_foreign(owners,kernel);if(!owners.empty())anchor_foreign(result,owners);}
            return result;
        },"duration"_a,"mixed"_a=false)
        .def("options",&Kernel::options,"requested"_a,"waiting"_a=false,nogil())
        .def("coherent",&Kernel::coherent_state,nogil())
        .def("once",&Kernel::sampled_state,"state"_a,"options"_a,"mixed"_a=false,
             "uniform"_a.none()=nb::none(),"observe"_a.none()=nb::none(),nogil());
    nb::class_<PreparedModel>(module,"NativePreparedModel",nb::dynamic_attr())
        .def_ro("full",&PreparedModel::full)
        .def_prop_ro("storage_bytes",[](PreparedModel& model){
            ContextTransaction transaction(*model.full->context.lock(),model.full->coherent,model.full->channels);
            return model.storage_bytes();
        },nogil())
        .def_prop_ro("components",[](const PreparedModel& model) {
            nb::list out;
            for(const auto& part:model.components) out.append(nb::make_tuple(part.axes,part.kernel,part.channel_ids));
            return nb::tuple(out);
        })
        .def("coherent",&PreparedModel::coherent,nogil())
        .def("once",&PreparedModel::sample,"state"_a,"options"_a,"mixed"_a=false,
             "uniform"_a.none()=nb::none(),"observe"_a.none()=nb::none(),nogil());
    module.def("model_cache_info",&model_cache_info,nogil());
    module.def("dynamics_time_segments",[](const algebra::DynamicsPtr& model,double start,double duration,
        const std::vector<std::pair<double,double>>& segments){
        EvolutionOptions options;options.start=start;options.duration=duration;options.segments=segments;
        return evolution_time_segments(model->coherent,model->collapse,options);
    },nogil());
    module.def("prepare_native",[](std::shared_ptr<Context> context,const algebra::DynamicsPtr& model,const algebra::Space& requested) {
        auto space=requested.is_empty()?model->space:requested;
        if(space.is_empty()) throw std::invalid_argument("native preparation requires a physical system space");
        const auto bound=algebra::bind_dynamics(model,space);
        return prepare_model(context,space,bound->coherent,bound->collapse);
    },"context"_a,"model"_a,"space"_a=algebra::Space{},nogil());
    module.def("evolve_native",[](std::shared_ptr<Context> context,const algebra::Expr& state,
           const algebra::DynamicsPtr& model,const EvolutionOptions& options,bool pure,bool positive,bool sampled,
           UniformCallback uniform,JumpObserver observe) {
        auto space=state->target;
        const auto bound=algebra::bind_dynamics(model,space);
        return evolve(context,state,pure,positive,space,bound->coherent,bound->collapse,options,sampled,std::move(uniform),std::move(observe));
    },"context"_a,"state"_a,"model"_a,"options"_a,"pure"_a,"positive"_a=false,"sampled"_a=false,
       "uniform"_a.none()=nb::none(),"observe"_a.none()=nb::none(),nogil());
}
}
