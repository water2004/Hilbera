#include "bindings/algebra_models.hpp"
#include "structure/map_analysis.hpp"
#include "bindings/algebra_expressions.hpp"
#include "structure/properties.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cstring>
#include <limits>

namespace nb = nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace algebra;
namespace {
std::vector<ChannelSelector> selectors(nb::tuple input) {
    std::vector<ChannelSelector> out;
    for(auto item:input) {
        if(PyBool_Check(item.ptr()))
            throw std::invalid_argument("select a distinct collapse channel with a declared amplitude or its zero-based index");
        if(PyLong_Check(item.ptr())) {
            try { out.emplace_back(nb::cast<std::size_t>(item)); }
            catch(const nb::cast_error&) { out.emplace_back(std::numeric_limits<std::size_t>::max()); }
        } else {
            try { out.emplace_back(as_expression(item)); }
            catch(const nb::cast_error&) { throw std::invalid_argument("select a distinct collapse channel with a declared amplitude or its zero-based index"); }
        }
    }
    return out;
}
nb::tuple selector_views(const std::vector<ChannelSelector>& input) {
    nb::list out;
    for(const auto& item:input) {
        if(auto index=std::get_if<std::size_t>(&item))out.append(*index);
        else out.append(nb::cast(std::get<Expr>(item)));
    }
    return nb::tuple(out);
}
nb::bytes map_coordinates(const MapPtr& map) {
    if(!map->coordinates)return nb::bytes();
    const auto& values=map->coordinates->values;
    return nb::bytes(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(ScalarValue));
}
MapPtr map_new(const std::string& kind,std::vector<MapPtr> children,Space source,Space target,
               std::vector<Expr> amplitudes,InstrumentPtr instrument,std::size_t outcome,
               IntervalPtr interval,nb::object data,ScalarValue coefficient,nb::object selection) {
    std::shared_ptr<const DenseLeaf> coordinates;
    if(!data.is_none()) {
        const auto bytes=nb::cast<nb::bytes>(data);
        const auto rows=target.numeric_dim(),cols=source.numeric_dim();
        const BigInt size=BigInt(rows)*rows*cols*cols;
        const auto count=checked_size(size,"operator map coordinate count");
        if(count>std::numeric_limits<std::size_t>::max()/sizeof(ScalarValue) || bytes.size()!=count*sizeof(ScalarValue))
            throw std::invalid_argument("operator map data does not match its full mathematical domain");
        std::vector<ScalarValue> values(count);
        std::memcpy(values.data(),bytes.c_str(),bytes.size());
        coordinates=std::make_shared<DenseLeaf>(std::move(values));
    }
    auto metadata=stage_metadata(selection);
    nb::gil_scoped_release release;
    return make_map(kind,std::move(children),std::move(source),std::move(target),std::move(amplitudes),
                    std::move(instrument),outcome,std::move(interval),std::move(coordinates),coefficient,std::move(metadata));
}
}
std::shared_ptr<const StageMetadata> stage_metadata(nb::handle object) {
    return object.is_none() ? nullptr : std::make_shared<PythonStage>(object);
}
nb::object stage_object(const std::shared_ptr<const StageMetadata>& metadata) {
    const auto python=std::dynamic_pointer_cast<const PythonStage>(metadata);
    return python ? python->owner->get() : nb::none();
}
DynamicsPtr as_dynamics(nb::handle value) {
    return nb::cast<DynamicsPtr>(nb::hasattr(value,"_native") ? value.attr("_native") : nb::borrow<nb::object>(value));
}
MapPtr as_map(nb::handle value) {
    return nb::cast<MapPtr>(nb::hasattr(value,"_native") ? value.attr("_native") : nb::borrow<nb::object>(value));
}
InstrumentPtr as_instrument(nb::handle value) {
    return nb::cast<InstrumentPtr>(nb::hasattr(value,"_native") ? value.attr("_native") : nb::borrow<nb::object>(value));
}
void bind_algebra_models(nb::module_& module) {
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    nb::class_<Dynamics>(module,"NativeDynamics",nb::is_weak_referenceable(),nb::dynamic_attr())
        .def_prop_ro("space",[](const Dynamics& m){return m.space;})
        .def_prop_ro("coherent",[](const Dynamics& m){return m.coherent;})
        .def_prop_ro("collapse",[](const Dynamics& m){return m.collapse;})
        .def_prop_ro("id",[](const Dynamics& m){return m.id;})
        .def_ro("has_resident",&Dynamics::has_resident)
        .def("on",&bind_dynamics,nogil())
        .def("add",&add_dynamics,nogil())
        .def("hamiltonian",&hamiltonian,nogil())
        .def("inferred_space",&dynamics_space,nogil())
        .def("__hash__",[](const DynamicsPtr& m){auto h=static_cast<std::int64_t>(hash_dynamics(m));return h==-1 ? -2 : h;})
        .def("__eq__",&equal_dynamics,nogil());
    module.def("make_dynamics",&make_dynamics,nogil());
    module.def("dynamics_silent_channels",[](const DynamicsPtr& model,nb::tuple input){
        auto selected=selectors(input);nb::gil_scoped_release release;return silent_channels(model,selected);
    });
    nb::class_<Instrument>(module,"NativeInstrument",nb::is_weak_referenceable(),nb::dynamic_attr())
        .def_prop_ro("source",[](const Instrument& i){return i.source;})
        .def_prop_ro("target",[](const Instrument& i){return i.target;})
        .def_prop_ro("groups",[](const Instrument& i){return i.groups;})
        .def_prop_ro("id",[](const Instrument& i){return i.id;})
        .def_ro("has_resident",&Instrument::has_resident)
        .def("on",&bind_instrument,"source"_a,"target"_a=Space{},nogil());
    module.def("make_instrument",&make_instrument,nogil());
    module.def("kraus_endpoints",&kraus_endpoints,nogil());
    module.def("kraus_source",&kraus_source,nogil());
    nb::class_<EvolutionInterval>(module,"NativeEvolutionInterval",nb::is_weak_referenceable(),nb::dynamic_attr())
        .def_prop_ro("model",[](const EvolutionInterval& i){return i.model;})
        .def_ro("start",&EvolutionInterval::start).def_ro("duration",&EvolutionInterval::duration)
        .def_ro("rtol",&EvolutionInterval::rtol).def_ro("atol",&EvolutionInterval::atol).def_ro("max_step",&EvolutionInterval::max_step)
        .def_ro("segments",&EvolutionInterval::segments)
        .def_prop_ro("no_jump",[](const EvolutionInterval& i){return selector_views(i.no_jump);})
        .def_prop_ro("adapter",[](const EvolutionInterval& i){return stage_object(i.adapter);});
    module.def("make_evolution_interval",[](DynamicsPtr model,double start,double duration,nb::tuple no_jump,
                                             nb::object adapter,std::optional<double> rtol,std::optional<double> atol,
                                             std::optional<double> max_step,std::vector<std::pair<double,double>> segments){
        auto selected=selectors(no_jump);auto metadata=stage_metadata(adapter);nb::gil_scoped_release release;
        return make_interval(std::move(model),start,duration,std::move(selected),rtol,atol,max_step,std::move(segments),std::move(metadata));
    },"model"_a,"start"_a,"duration"_a,"no_jump"_a,"adapter"_a.none(),"rtol"_a,"atol"_a,"max_step"_a,"segments"_a);
    nb::class_<Map>(module,"NativeOperatorMap",nb::is_weak_referenceable(),nb::dynamic_attr())
        .def_ro("kind",&Map::kind).def_ro("children",&Map::children)
        .def_ro("source",&Map::source).def_ro("target",&Map::target)
        .def_ro("amplitudes",&Map::amplitudes).def_ro("instrument",&Map::instrument)
        .def_ro("outcome",&Map::outcome).def_ro("interval",&Map::interval)
        .def_ro("coefficient",&Map::coefficient).def_ro("bound",&Map::bound).def_ro("id",&Map::id)
        .def_ro("local_source",&Map::local_source).def_ro("local_target",&Map::local_target).def_ro("spectator",&Map::spectator)
        .def_ro("input_axes",&Map::input_axes).def_ro("output_axes",&Map::output_axes).def_ro("silent",&Map::silent)
        .def_prop_ro("selection",[](const Map& m){return stage_object(m.selection);})
        .def_prop_ro("coordinates",&map_coordinates)
        .def("input_space",&map_input_space,"requested"_a=Space{},nogil())
        .def("source_for",&map_source_for,nogil())
        .def("bind",&bind_map,"source"_a,"target"_a=Space{},nogil())
        .def("combine",[](const MapPtr& a,const std::string& kind,const MapPtr& b){return combine_map(kind,a,b);},nogil())
        .def("scaled",&scale_map,nogil());
    module.def("make_operator_map",&map_new,"kind"_a,"children"_a,"source"_a,"target"_a,"amplitudes"_a,
               "instrument"_a.none(),"outcome"_a,"interval"_a.none(),"coordinates"_a.none(),"coefficient"_a,"selection"_a.none());
    module.def("map_properties",[](const MapPtr& map) {
        const auto p=structure::map_properties(map);
        const char* names[]={"unknown","declared","validated","proved"};
        nb::dict result;
        result["completely_positive"]=names[unsigned(p.completely_positive)];
        result["trace_preserving"]=names[unsigned(p.trace_preserving)];
        result["trace_nonincreasing"]=names[unsigned(p.trace_nonincreasing)];
        return result;
    });
    module.def("map_tensor_factor",[](const MapPtr& map) {
        auto factor=structure::map_tensor_factor(map);
        return factor ? factor->factored : MapPtr{};
    },nogil());
    module.def("map_sylvester_form",[](const MapPtr& map) {
        auto form=structure::map_sylvester_form(map);
        return form ? std::vector<Expr>{form->left,form->right} : std::vector<Expr>{};
    },nogil());
}
} // namespace hb::bindings
