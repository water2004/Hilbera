#pragma once

#include "algebra/models.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

namespace hb::execution {
class Kernel;
class PreparedModel;
class MapPlan;
struct ProductView;
}
namespace hb::structure { class LindbladAnalysis; }

namespace hb::bindings {
// One real Python reference per foreign declaration. Native mathematics keeps
// the C++ holder; GC-visible root wrappers anchor the holder's unique Python
// view. Thus shared DAGs never report the same callback reference repeatedly.
struct ForeignOwner : std::enable_shared_from_this<ForeignOwner> {
    PyObject* object;
    explicit ForeignOwner(nanobind::handle value);
    ~ForeignOwner();
    nanobind::object get() const;
    void clear();
};
using ForeignOwnerPtr = std::shared_ptr<ForeignOwner>;
using ForeignOwners = std::vector<ForeignOwnerPtr>;

struct PythonScalarCallback final : algebra::CallbackLeaf {
    ForeignOwnerPtr owner;
    explicit PythonScalarCallback(ForeignOwnerPtr);
};
struct PythonStage final : algebra::StageMetadata {
    ForeignOwnerPtr owner;
    explicit PythonStage(nanobind::handle value);
    explicit PythonStage(ForeignOwnerPtr value):owner(std::move(value)){}
};

void bind_foreign(nanobind::module_&);
bool has_foreign(const algebra::Expression&);
bool has_foreign(const algebra::Dynamics&);
bool has_foreign(const algebra::Instrument&);
bool has_foreign(const algebra::EvolutionInterval&);
bool has_foreign(const algebra::Map&);
bool has_foreign(const execution::Kernel&);
bool has_foreign(const execution::PreparedModel&);
bool has_foreign(const execution::MapPlan&);
bool has_foreign(const execution::ProductView&);
bool has_foreign(const structure::LindbladAnalysis&);
void collect_foreign(ForeignOwners&,const algebra::Expression&);
void collect_foreign(ForeignOwners&,const algebra::Dynamics&);
void collect_foreign(ForeignOwners&,const algebra::Instrument&);
void collect_foreign(ForeignOwners&,const algebra::EvolutionInterval&);
void collect_foreign(ForeignOwners&,const algebra::Map&);
void collect_foreign(ForeignOwners&,const execution::Kernel&);
void collect_foreign(ForeignOwners&,const execution::PreparedModel&);
void collect_foreign(ForeignOwners&,const execution::MapPlan&);
void collect_foreign(ForeignOwners&,const execution::ProductView&);
void collect_foreign(ForeignOwners&,const structure::LindbladAnalysis&);
void anchor_foreign(nanobind::handle,const ForeignOwners&);

template<class T> bool anchor_foreign(nanobind::handle object,const T& value) noexcept {
    try {
        if(!has_foreign(value))return true;
        auto dictionary=nanobind::inst_dict(object);
        if(dictionary.contains("_foreign_owners")) return true;
        ForeignOwners owners;
        collect_foreign(owners,value);
        if(!owners.empty())anchor_foreign(object,owners);
        return true;
    } catch(nanobind::python_error& error) {
        error.restore();
    } catch(const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError,error.what());
    }
    return false;
}
}

namespace nanobind::detail {
// Delegate ownership conversion to nanobind's ordinary shared_ptr caster for
// the opposite const qualification, then attach language-only GC anchors. All
// participating classes use enable_shared_from_this, so from_python preserves
// their native control block instead of creating a Python-deleter graph.
template<class T,bool Constant> struct foreign_shared_caster {
    static constexpr bool IsClass = true;
    using Pointer = std::shared_ptr<std::conditional_t<Constant,const T,T>>;
    using Other = std::shared_ptr<std::conditional_t<Constant,T,const T>>;
    using Delegate = type_caster<Other>;
    NB_TYPE_CASTER(Pointer, const_name<T>())
    bool from_python(handle source,std::uint32_t flags,cleanup_list* cleanup) noexcept {
        Delegate delegate;
        if(!delegate.from_python(source,flags,cleanup))return false;
        Other other=static_cast<Other&>(delegate);
        if constexpr(Constant)value=std::move(other);
        else value=std::const_pointer_cast<T>(std::move(other));
        return true;
    }
    static handle from_cpp(const Value& value,rv_policy policy,cleanup_list* cleanup) noexcept {
        Other other;
        if constexpr(Constant)other=std::const_pointer_cast<T>(value);
        else other=value;
        auto object=Delegate::from_cpp(other,policy,cleanup);
        if(object.is_valid()&&value&&!hb::bindings::anchor_foreign(object,*value)){
            object.dec_ref();return {};
        }
        return object;
    }
};
template<> struct type_caster<hb::algebra::Expr> : foreign_shared_caster<hb::algebra::Expression,true> {};
template<> struct type_caster<hb::algebra::DynamicsPtr> : foreign_shared_caster<hb::algebra::Dynamics,true> {};
template<> struct type_caster<hb::algebra::InstrumentPtr> : foreign_shared_caster<hb::algebra::Instrument,true> {};
template<> struct type_caster<hb::algebra::IntervalPtr> : foreign_shared_caster<hb::algebra::EvolutionInterval,true> {};
template<> struct type_caster<hb::algebra::MapPtr> : foreign_shared_caster<hb::algebra::Map,true> {};
template<> struct type_caster<std::shared_ptr<const hb::execution::ProductView>> : foreign_shared_caster<hb::execution::ProductView,true> {};
template<> struct type_caster<std::shared_ptr<hb::execution::Kernel>> : foreign_shared_caster<hb::execution::Kernel,false> {};
template<> struct type_caster<std::shared_ptr<hb::execution::PreparedModel>> : foreign_shared_caster<hb::execution::PreparedModel,false> {};
template<> struct type_caster<std::shared_ptr<hb::execution::MapPlan>> : foreign_shared_caster<hb::execution::MapPlan,false> {};
template<> struct type_caster<std::shared_ptr<hb::structure::LindbladAnalysis>> : foreign_shared_caster<hb::structure::LindbladAnalysis,false> {};
}
