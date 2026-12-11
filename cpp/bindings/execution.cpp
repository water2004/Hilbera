#include "bindings/execution_leaf.hpp"
#include "bindings/foreign.hpp"
#include "bindings/structure.hpp"
#include "execution/context.hpp"
#include "execution/maps.hpp"
#include "operators/density_ops.hpp"
#include "runtime/runtime_ops.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
nb::object python_execution(const std::shared_ptr<Context>& context) {
    nb::object device=context->runtime->device<0?nb::none():nb::cast(context->runtime->device);
    return nb::module_::import_("hilbera.numerics.execution").attr("_execution")(
        context->backend,device,context->runtime->fp32?"fp32":"fp64");
}
namespace {
Resident as_resident(nb::handle value) {
    if(nb::isinstance<Resident>(value)) return nb::cast<Resident>(value);
    return Resident(nb::cast<Array>(value));
}
nb::object python_storage(const Resident& value) {
    return value.compact()?nb::cast(value):nb::cast(value.values.view(value.rows,value.cols));
}
algebra::CoordinateRelationPtr parse_proof(nb::handle proof) {
    return as_relation(proof);
}
nb::object python_proof(const algebra::CoordinateRelationPtr& proof) {
    return relation_object(proof);
}
}
algebra::Expr parse_resident_leaf(nb::tuple args,const algebra::Space& source,
                                  const algebra::Space& target,bool scoped) {
    if(args.size()<4) throw nb::value_error("invalid resident leaf metadata");
    auto exe=args[0];
    auto context=nb::cast<std::shared_ptr<Context>>(exe.attr("_native"));
    auto data=as_resident(args[1]);
    auto proof=args.size()>4?parse_proof(args[4]):algebra::CoordinateRelationPtr{};
    auto out=context->buffer(data,source,target,nb::cast<bool>(args[2]),false,nb::cast<bool>(args[3]),std::move(proof));
    return scoped?algebra::with_scope(out):out;
}
nb::tuple resident_arguments(const algebra::Expr& expression) {
    auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expression->leaf);
    if(!leaf) throw nb::value_error("invalid resident expression owner");
    return nb::make_tuple(python_execution(leaf->context),python_storage(leaf->data),leaf->normalized,
                          leaf->single_history,python_proof(leaf->proof));
}
void bind_execution(nb::module_& module) {
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    module.def("context_execution",&python_execution);
    module.def("as_relation",[](nb::handle value){return relation_object(as_relation(value));},"value"_a.none());
    module.def("coordinate_support",[](const std::vector<Index>& indices,std::size_t rows) {
        std::vector<algebra::Coordinate> entries;entries.reserve(indices.size());
        if(!rows&&!indices.empty()) throw std::invalid_argument("nonempty coordinates require rows");
        for(auto index:indices) {
            if(index<0) throw std::invalid_argument("coordinate indices must be nonnegative");
            entries.emplace_back(index%rows,index/rows);
        }
        return std::make_shared<const algebra::CoordinateRelation>(std::move(entries));
    },nogil());
    module.def("runtime_identity",[](Runtime& rt,std::size_t dimension) {
        std::lock_guard lock(rt.mutex);return runtime_ops::identity(rt,dimension);
    },nogil());
    nb::class_<Resident>(module,"CoordinateData",nb::is_weak_referenceable())
        .def(nb::init<Array>())
        .def(nb::init<Array,std::vector<Index>,std::size_t,std::size_t>(),"values"_a,"indices"_a,"rows"_a,"cols"_a)
        .def_ro("values",&Resident::values)
        .def_ro("rows",&Resident::rows)
        .def_ro("cols",&Resident::cols)
        .def_prop_ro("size",&Resident::size)
        .def_prop_ro("compact",&Resident::compact)
        .def_prop_ro("indices",[](const Resident& value) {
            return nb::tuple(nb::cast(value.coordinates?value.coordinates->positions:std::vector<Index>{}));
        })
        .def_prop_ro("support",[](const Resident& value){return python_proof(value.support());})
        .def("view",&Resident::view,"rows"_a,"cols"_a,nogil())
        .def("gather",[](const Resident& value,nb::object exe,const std::vector<Index>& indices,
                          std::optional<std::size_t> rows,std::size_t cols) {
            auto runtime=nb::cast<std::shared_ptr<Runtime>>(exe.attr("runtime"));
            nb::gil_scoped_release release;std::lock_guard lock(runtime->mutex);
            return gather(*runtime,value,indices,rows.value_or(indices.size()),cols);
        },"execution"_a,"positions"_a,"rows"_a=nb::none(),"cols"_a=1)
        .def("materialize",[](const Resident& value,nb::object exe) {
            auto runtime=nb::cast<std::shared_ptr<Runtime>>(exe.attr("runtime"));
            nb::gil_scoped_release release;std::lock_guard lock(runtime->mutex);return materialize(*runtime,value);
        });
    nb::class_<Context>(module,"ExecutionContext",nb::is_weak_referenceable())
        .def(nb::new_([](std::shared_ptr<Runtime> runtime,std::string backend) {
            return std::make_shared<Context>(std::move(runtime),std::move(backend));
        }),"runtime"_a,"backend"_a="native")
        .def_ro("runtime",&Context::runtime)
        .def_ro("backend",&Context::backend)
        .def("resident",&Context::resident,nogil())
        .def("dense",&Context::dense,nogil())
        .def("action",&Context::action,"expression"_a,"columns"_a=1,nogil())
        .def("scalar",&Context::scalar,"expression"_a,"time"_a=nb::none(),nogil())
        .def("apply_left",&Context::apply_left,nogil())
        .def("kraus",&Context::kraus,nogil())
        .def("partial_trace",&Context::partial_trace,"value"_a,"space"_a,"kept"_a,"discarded"_a,"pure"_a=false,nogil())
        .def("buffer",&Context::buffer,"data"_a,"source"_a,"target"_a,"normalized"_a=false,
             "positive"_a=false,"single_history"_a=false,"proof"_a=nb::none(),nogil())
        .def("transfer",[](Context& context,const algebra::Expr& expression){return context.transfer(expression);},nogil())
        .def("clear",&Context::clear,nogil())
        .def_prop_ro("materializations",[](const Context& context){
            auto events=context.materializations();nb::dict out;
            for(const auto& event:events)out[nb::make_tuple(event.first.first,event.first.second)]=event.second;
            return out;
        })
        .def_prop_ro("operator_materializations",[](const Context& context){
            auto events=context.operator_materializations();nb::dict out;
            for(const auto& event:events)out[nb::make_tuple(event.first.first,event.first.second)]=event.second;
            return out;
        })
        .def("map_cache_limits",&map_cache_limits,nogil())
        .def_prop_ro("map_cache_info",[](Context& context){
            MapCacheInfo info;{nb::gil_scoped_release release;info=map_cache_info(context);}
            nb::dict out;out["bytes"]=info.bytes;out["entries"]=info.entries;
            out["matrices"]=info.matrices;out["factors"]=info.factors;
            out["byte_limit"]=info.byte_limit;out["entry_limit"]=info.entry_limit;
            out["factorizations"]=info.factorizations;
            out["sylvester_factors"]=info.sylvester_factors;
            out["preconditioners"]=info.preconditioners;out["iterations"]=info.iterations;
            out["preconditioner_calls"]=info.preconditioner_calls;out["iterative_actions"]=info.iterative_actions;
            nb::dict builds;for(const auto& item:info.materializations)builds[nb::str(item.first.c_str())]=item.second;
            out["materializations"]=builds;return out;
        })
        .def_prop_ro("cache_bytes",&Context::cache_bytes,nogil());
    module.def("storage_info",[](const algebra::Expr& expression) {
        StorageInfo info;
        { nb::gil_scoped_release release;info=storage_info(expression); }
        nb::list owners;for(const auto& owner:info.owners) owners.append(python_execution(owner));
        return nb::make_tuple(nb::tuple(owners),info.single_history);
    });
    module.def("model_storage_info",[](const algebra::DynamicsPtr& model){
        StorageInfo result;
        {nb::gil_scoped_release release;
         for(const auto* group:{&model->coherent,&model->collapse})for(const auto& expr:*group){
            auto info=storage_info(expr);result.single_history|=info.single_history;
            for(const auto& owner:info.owners)if(std::find(result.owners.begin(),result.owners.end(),owner)==result.owners.end())result.owners.push_back(owner);
         }}
        nb::list owners;for(const auto& owner:result.owners)owners.append(python_execution(owner));
        return nb::make_tuple(nb::tuple(owners),result.single_history,!model->collapse.empty());
    });
    module.def("state_storage_info",[](const algebra::Expr& expr){
        StateStorageInfo info;{nb::gil_scoped_release release;info=state_storage_info(expr);}
        nb::dict out;out["expression_nodes"]=info.nodes;out["resident_elements"]=info.resident_elements;
        out["resident_bytes"]=info.resident_bytes;out["host_leaf_bytes"]=info.host_bytes;
        out["expression_metadata_bytes"]=info.metadata_bytes;out["coordinate_bytes"]=info.coordinate_bytes;
        return out;
    });
    module.def("resident_retained",[](Runtime& rt,Array values,std::optional<std::vector<Index>> indices,std::size_t rows,std::size_t cols) {
        std::lock_guard lock(rt.mutex);
        return indices?retained(rt,std::move(values),std::move(*indices),rows,cols):Resident(values.view(rows,cols));
    },nogil());
    module.def("resident_scaled",[](Runtime& rt,const Resident& value,Complex coefficient) {
        std::lock_guard lock(rt.mutex);return scaled(rt,value,coefficient);
    },nogil());
    module.def("resident_linear",[](Runtime& rt,const std::vector<Resident>& values,const std::vector<Complex>& coefficients) {
        std::lock_guard lock(rt.mutex);return linear(rt,values,coefficients);
    },nogil());
    module.def("resident_adjoint",[](Runtime& rt,const Resident& value) {
        std::lock_guard lock(rt.mutex);return adjoint(rt,value);
    },nogil());
    module.def("resident_inner",[](Runtime& rt,const Resident& left,const Resident& right) {
        std::lock_guard lock(rt.mutex);return inner(rt,left,right);
    },nogil());
    module.def("resident_trace",[](Runtime& rt,const Resident& value) {
        std::lock_guard lock(rt.mutex);return trace(rt,value);
    },nogil());
    module.def("resident_projector",[](Runtime& rt,const Resident& value) {
        std::lock_guard lock(rt.mutex);return projector(rt,value);
    },nogil());
    module.def("resident_normalized",[](Runtime& rt,const Resident& value,bool pure,double budget) {
        std::lock_guard lock(rt.mutex);return normalized(rt,value,pure,budget);
    },nogil());
    module.def("resident_validate",[](Runtime& rt,const Resident& value,bool pure,bool positivity,double tolerance) {
        std::lock_guard lock(rt.mutex);validate(rt,value,pure,positivity,tolerance);
    },nogil());
    module.def("resident_validate_conditioned",[](Runtime& rt,const Resident& value,double tolerance) {
        std::lock_guard lock(rt.mutex);validate_conditioned(rt,value,tolerance);
    },nogil());
    module.def("resident_imported",[](Runtime& target,Runtime& source,const Resident& value) {
        if(&target==&source) return value;
        RuntimeTransaction lock({&target.mutex,&source.mutex});return imported(target,source,value);
    },nogil());
}
} // namespace hb::bindings
