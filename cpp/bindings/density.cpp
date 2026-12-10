#include "bindings/density.hpp"
#include "bindings/foreign.hpp"
#include "bindings/structure.hpp"
#include "execution/density_plan.hpp"
#include "runtime/runtime_ops.hpp"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
namespace {
Resident resident(nb::handle value){return nb::isinstance<Resident>(value)?nb::cast<Resident>(value):Resident(nb::cast<Array>(value));}
algebra::Space active_space(const algebra::Space&space,const std::vector<std::size_t>&axes){auto parts=algebra::factors(space);std::vector<algebra::Space>active;for(auto axis:axes){if(axis>=parts.size())throw std::invalid_argument("invalid tensor axes");active.push_back(parts[axis]);}return algebra::tensor_product(active);}
}
void bind_density(nb::module_&m){
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    nb::class_<DensityCoordinates>(m,"DensityCoordinates")
      .def(nb::new_([](const algebra::Space&space,const std::optional<std::vector<Index>>&positions){return density_coordinates(space,positions?coordinate_set(*positions):CoordinatePtr{});}),"space"_a,"positions"_a=nb::none(),nogil())
      .def_ro("space",&DensityCoordinates::space)
      .def_ro("dim",&DensityCoordinates::size)
      .def_ro("dimension",&DensityCoordinates::dimension)
      .def_prop_ro("restricted",&DensityCoordinates::restricted)
      .def_prop_ro("storage_bytes",&DensityCoordinates::storage_bytes,nogil())
      .def_prop_ro("positions",[](const DensityCoordinates&d){return d.selection?nb::object(nb::tuple(nb::cast(d.selection->positions))):nb::object(nb::none());})
      .def_prop_ro("all_positions",[](const DensityCoordinates&d){return nb::tuple(nb::cast(d.positions()));})
      .def_prop_ro("position_bytes",[](const DensityCoordinates&d){auto p=d.positions();return nb::bytes(p.data(),p.size()*sizeof(Index));})
      .def_prop_ro("support",[](const DensityCoordinates&d){return relation_object(d.support());})
      .def_prop_ro("block_rows",[](const DensityCoordinates&d){auto blocks=d.blocks();if(!blocks)return nb::object(nb::none());nb::list values;for(const auto&block:*blocks)values.append(nb::tuple(nb::cast(block)));return nb::object(nb::tuple(values));})
      .def("__eq__",[](const DensityCoordinates&a,const DensityCoordinates&b){return a==b;},nb::is_operator(),nogil())
      .def("__hash__",[](const DensityCoordinates&d){return static_cast<std::int64_t>(d.hash);})
      .def("indices",[](const DensityCoordinates&d,const std::shared_ptr<Runtime>&rt,std::size_t columns){std::lock_guard lock(rt->mutex);return d.indices(rt,columns);},"runtime"_a,"columns"_a=1,nogil())
      .def("pack",[](const DensityCoordinates&d,const std::shared_ptr<Runtime>&rt,nb::handle value,bool check){auto data=resident(value);nb::gil_scoped_release release;std::lock_guard lock(rt->mutex);return d.pack(*rt,data,check);},"runtime"_a,"values"_a,"check"_a=true)
      .def("pack_columns",[](const DensityCoordinates&d,const std::shared_ptr<Runtime>&rt,nb::handle value){auto data=resident(value);nb::gil_scoped_release release;std::lock_guard lock(rt->mutex);if(data.compact()){if(!d.restricted())return materialize(*rt,data);auto p=repeat_indices(d.selection->positions,checked_area(d.dimension,d.dimension),data.cols);return gather(*rt,data,p,d.size,data.cols);}return d.pack_columns(*rt,data.values);})
      .def("unpack",[](const DensityCoordinates&d,const std::shared_ptr<Runtime>&rt,const Array&value){std::lock_guard lock(rt->mutex);return d.unpack(*rt,value);},nogil());
    m.def("density_coordinates_from_support",[](const algebra::Space&space,nb::handle input){auto proof=as_relation(input);nb::gil_scoped_release release;if(proof->unknown)return density_coordinates(space);auto d=space.numeric_dim();checked_area(d,d);std::vector<Index>positions;positions.reserve(proof->entries.size());for(const auto&[i,j]:proof->entries)positions.push_back(i+d*j);std::sort(positions.begin(),positions.end());return density_coordinates(space,coordinate_set(std::move(positions)));},"space"_a,"support"_a.none());
    m.def("effective_density_coordinates",[](const algebra::Space&space,const std::vector<algebra::Expr>&h,const std::vector<algebra::Expr>&l,nb::handle input,const std::vector<Index>&silent){auto proof=as_relation(input);nb::gil_scoped_release release;return effective_density_coordinates(space,h,l,proof,silent);},"space"_a,"coherent"_a,"channels"_a,"input"_a.none(),"silent"_a);
    nb::class_<RestrictedDensityBatch>(m,"RestrictedDensityBatch")
      .def(nb::new_([](DensityCoordinatesPtr layout,DensityCoordinatesPtr local,std::vector<Index>slots,std::size_t columns){return std::make_shared<RestrictedDensityBatch>(std::move(layout),std::move(local),std::move(slots),columns);}),nogil())
      .def_static("analyze",&RestrictedDensityBatch::analyze,nogil())
      .def_ro("layout",&RestrictedDensityBatch::layout).def_ro("local",&RestrictedDensityBatch::local)
      .def_ro("slots",&RestrictedDensityBatch::slots).def_ro("columns",&RestrictedDensityBatch::columns)
      .def_ro("size",&RestrictedDensityBatch::size).def_ro("complete",&RestrictedDensityBatch::complete).def_ro("identity",&RestrictedDensityBatch::identity)
      .def_ro("patterns",&RestrictedDensityBatch::patterns)
      .def_prop_ro("storage_bytes",&RestrictedDensityBatch::storage_bytes,nogil())
      .def("group",[](const RestrictedDensityBatch&b,const std::shared_ptr<Runtime>&rt,const Array&a){std::lock_guard lock(rt->mutex);return b.group(rt,a);},nogil())
      .def("restore",[](const RestrictedDensityBatch&b,const std::shared_ptr<Runtime>&rt,const Array&a,std::size_t columns){std::lock_guard lock(rt->mutex);return b.restore(rt,a,columns);},nogil());
    nb::class_<DensityPlan>(m,"DensityPlan",nb::is_weak_referenceable(),nb::dynamic_attr())
      .def_ro("coordinates",&DensityPlan::coordinates)
      .def("apply",&DensityPlan::apply,nogil()).def("matrix",&DensityPlan::matrix,nogil())
      .def_prop_ro("diagnostics",[](const DensityPlan&plan){auto owner=plan.context.lock();std::lock_guard lock(owner->runtime->mutex);return plan.diagnostics();},nogil())
      .def_prop_ro("strategy",[](const DensityPlan&plan){auto owner=plan.context.lock();std::lock_guard lock(owner->runtime->mutex);return plan.strategy();},nogil())
      .def_prop_ro("propagation_dimensions",[](const DensityPlan&plan){auto owner=plan.context.lock();std::lock_guard lock(owner->runtime->mutex);return plan.propagation_dimensions();},nogil())
      .def_prop_ro("storage_bytes",[](const DensityPlan&plan){auto owner=plan.context.lock();std::lock_guard lock(owner->runtime->mutex);return plan.storage_bytes();},nogil());
    m.def("density_cache_info",&density_cache_info,"context"_a,"refresh"_a=true,nogil());
    m.def("prepare_density",[](std::shared_ptr<Kernel>kernel,DensityCoordinatesPtr coordinates,const std::vector<Index>&silent){
        std::shared_ptr<DensityPlan> value;
        {nb::gil_scoped_release release;value=prepare_density(kernel,std::move(coordinates),silent);}
        auto result=nb::cast(value);ForeignOwners owners;collect_foreign(owners,*kernel);
        if(!owners.empty())anchor_foreign(result,owners);return result;
    });
    m.def("prepare_density",[](std::shared_ptr<PreparedModel>model,DensityCoordinatesPtr coordinates,const std::vector<Index>&silent){
        std::shared_ptr<DensityPlan> value;
        {nb::gil_scoped_release release;value=prepare_density(model,std::move(coordinates),silent);}
        auto result=nb::cast(value);ForeignOwners owners;collect_foreign(owners,*model);
        if(!owners.empty())anchor_foreign(result,owners);return result;
    });
    m.def("basis_permuted_indices",&permuted_indices,nogil());
    m.def("basis_inverse_indices",&inverse_indices,nogil());
    m.def("basis_combination_indices",[](const algebra::Space&a,const algebra::Space&b,bool sum){auto result=combination_indices(a,b,sum);return result.empty()?nb::object(nb::none()):nb::object(nb::tuple(nb::cast(result)));});
    m.def("basis_tensor_geometry",[](const algebra::Space&space,const std::vector<std::size_t>&axes){auto active=active_space(space,axes);auto raw=algebra::tensor_indices(active,algebra::tensor_quotient(space,active),space);return nb::make_tuple(raw,active.numeric_dim(),space.numeric_dim()/active.numeric_dim());});
    m.def("basis_column_permutation",[](const std::shared_ptr<Runtime>&rt,const std::vector<Index>&indices,std::size_t count){std::pair<Indices,Indices>result;{nb::gil_scoped_release release;std::lock_guard lock(rt->mutex);result={rt->indices(repeat_indices(indices,indices.size(),count)),rt->indices(repeat_indices(inverse_indices(indices),indices.size(),count))};}return nb::make_tuple(result.first,result.second);});
    m.def("basis_ket_permutation",[](const std::shared_ptr<Runtime>&rt,const algebra::Space&space,const std::vector<std::size_t>&axes){Geometry g;Indices a,b;{nb::gil_scoped_release release;std::lock_guard lock(rt->mutex);g=tensor_geometry(space,active_space(space,axes));a=rt->indices(g.gather);b=rt->indices(g.restore);}return nb::make_tuple(a,b,g.active,g.spectators);});
    m.def("density_permutation",[](const std::shared_ptr<Runtime>&rt,const algebra::Space&space,const std::vector<std::size_t>&axes,std::size_t columns){DensityPermutation g;Indices a,b;{nb::gil_scoped_release release;std::lock_guard lock(rt->mutex);g=density_permutation(space,axes,columns);a=rt->indices(g.gather);b=rt->indices(g.restore);}return nb::make_tuple(a,b,g.active,g.spectators);});
    m.def("grouped_density",[](const std::shared_ptr<Runtime>&rt,const Array&value,const algebra::Space&space,const std::vector<std::size_t>&axes){std::lock_guard lock(rt->mutex);return grouped_density(rt,value,space,axes);},nogil());
    m.def("ungrouped_density",[](const std::shared_ptr<Runtime>&rt,const Array&value,const algebra::Space&space,const std::vector<std::size_t>&axes,std::size_t columns){std::lock_guard lock(rt->mutex);return ungrouped_density(rt,value,space,axes,columns);},nogil());
    m.def("grouped_projector_indices",[](const std::shared_ptr<Runtime>&rt,const algebra::Space&space,const std::vector<std::size_t>&axes){std::lock_guard lock(rt->mutex);return rt->indices(grouped_projector_indices(space,axes));},nogil());
    m.def("density_basis_batch",[](const std::shared_ptr<Runtime>&rt,std::size_t dimension,std::size_t start,std::size_t count){std::lock_guard lock(rt->mutex);if(start>dimension||count>dimension-start)throw std::invalid_argument("invalid basis batch");std::vector<Index>indices;for(std::size_t i=0;i<count;++i)indices.push_back(start+i*(dimension+1));return runtime_ops::placed(*rt,{runtime_ops::full(*rt,count,1,1.)},{rt->indices(indices)},dimension,count);},nogil());
}
} // namespace hb::bindings
