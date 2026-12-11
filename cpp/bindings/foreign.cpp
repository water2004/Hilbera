#include "bindings/foreign.hpp"
#include "execution/products.hpp"
#include "execution/model_plan.hpp"
#include "execution/maps.hpp"
#include "structure/lindblad.hpp"
#include <nanobind/stl/complex.h>
#include <algorithm>
#include <unordered_set>

namespace nb=nanobind;
namespace hb::bindings {
ForeignOwner::ForeignOwner(nb::handle value):object(value.ptr()){Py_INCREF(object);}
ForeignOwner::~ForeignOwner(){
    // Use the same teardown-aware release guard as nanobind's std::function
    // and shared_ptr adapters, including native destruction on worker threads.
    if(object)nb::detail::py_deleter{object}(nullptr);
}
nb::object ForeignOwner::get()const{
    if(!object)throw std::runtime_error("foreign callback ownership was cleared by garbage collection");
    return nb::borrow<nb::object>(object);
}
void ForeignOwner::clear(){
    PyObject* previous=object;object=nullptr;Py_XDECREF(previous);
}
PythonScalarCallback::PythonScalarCallback(ForeignOwnerPtr object)
    :CallbackLeaf([object](double time){
        nb::gil_scoped_acquire acquire;
        return nb::cast<algebra::ScalarValue>(object->get()(time));
    }),owner(std::move(object)){}
PythonStage::PythonStage(nb::handle value):owner(std::make_shared<ForeignOwner>(value)){}
namespace {
int traverse_owner(PyObject* self,visitproc visit,void* arg){
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(nb::inst_ptr<ForeignOwner>(self)->object);
    return 0;
}
int clear_owner(PyObject* self){nb::inst_ptr<ForeignOwner>(self)->clear();return 0;}
void append(ForeignOwners& output,const ForeignOwnerPtr& owner){
    if(owner&&std::find(output.begin(),output.end(),owner)==output.end())output.push_back(owner);
}
void metadata(ForeignOwners& output,const std::shared_ptr<const algebra::StageMetadata>& value){
    if(auto python=std::dynamic_pointer_cast<const PythonStage>(value))append(output,python->owner);
}
bool any(const std::vector<algebra::Expr>& expressions){
    return std::any_of(expressions.begin(),expressions.end(),[](const auto& expression){return expression->owns_callback;});
}
void expressions(ForeignOwners& output,const std::vector<algebra::Expr>& values){for(const auto& value:values)if(value->owns_callback)collect_foreign(output,*value);}
template<class Node,class Visit> bool shared_nodes(const Node& root,Visit visit){
    std::unordered_set<const Node*> seen;
    std::vector<const Node*> pending{&root};
    while(!pending.empty()){
        const auto* node=pending.back();pending.pop_back();
        if(!seen.insert(node).second)continue;
        if(visit(*node))return true;
        for(const auto& child:node->children)pending.push_back(child.get());
    }
    return false;
}
}
void bind_foreign(nb::module_& module){
    static const PyType_Slot slots[]={{Py_tp_traverse,reinterpret_cast<void*>(traverse_owner)},
                                     {Py_tp_clear,reinterpret_cast<void*>(clear_owner)},{0,nullptr}};
    nb::class_<ForeignOwner>(module,"_ForeignOwner",nb::is_weak_referenceable(),nb::type_slots(slots));
}
void anchor_foreign(nb::handle value,const ForeignOwners& owners){
    auto dictionary=nb::inst_dict(value);
    nb::list values;
    std::unordered_set<ForeignOwner*> seen;
    if(dictionary.contains("_foreign_owners")){
        for(auto item:nb::borrow<nb::tuple>(dictionary["_foreign_owners"])){
            auto owner=nb::cast<ForeignOwnerPtr>(item);
            if(seen.insert(owner.get()).second)values.append(item);
        }
    }
    for(const auto& owner:owners)if(owner&&seen.insert(owner.get()).second)values.append(nb::cast(owner));
    if(nb::len(values))dictionary["_foreign_owners"]=nb::tuple(values);
}
bool has_foreign(const algebra::Expression& expression){return expression.owns_callback;}
bool has_foreign(const algebra::Dynamics& model){return any(model.coherent)||any(model.collapse);}
bool has_foreign(const algebra::Instrument& instrument){for(const auto& group:instrument.groups)if(any(group))return true;return false;}
bool has_foreign(const algebra::EvolutionInterval& interval){return bool(interval.adapter)||has_foreign(*interval.model);}
bool has_foreign(const algebra::Map& map){
    return shared_nodes(map,[](const auto& node){
        return node.selection||(node.interval&&has_foreign(*node.interval))||
            (node.instrument&&has_foreign(*node.instrument))||any(node.amplitudes);
    });
}
bool has_foreign(const execution::Kernel& kernel){return any(kernel.coherent)||any(kernel.channels);}
bool has_foreign(const execution::PreparedModel& model){return has_foreign(*model.full);}
bool has_foreign(const execution::MapPlan& plan){
    return shared_nodes(plan,[](const auto& node){return has_foreign(*node.map)||node.adapter_metadata;});
}
bool has_foreign(const execution::ProductView& view){for(const auto& row:view.terms)if(row.coefficient->owns_callback||any(row.parts))return true;return false;}
bool has_foreign(const structure::LindbladAnalysis& analysis){return any(analysis.coherent)||any(analysis.channels);}
void collect_foreign(ForeignOwners& output,const algebra::Expression& expression){
    if(!expression.owns_callback)return;
    std::unordered_set<std::uint64_t> seen;
    std::vector<const algebra::Expression*> pending{&expression};
    while(!pending.empty()){
        const auto* node=pending.back();pending.pop_back();
        if(!node->owns_callback||!seen.insert(node->id).second)continue;
        if(auto callback=std::dynamic_pointer_cast<const PythonScalarCallback>(node->leaf))append(output,callback->owner);
        for(const auto& child:node->children)if(child->owns_callback)pending.push_back(child.get());
    }
}
void collect_foreign(ForeignOwners& output,const algebra::Dynamics& model){expressions(output,model.coherent);expressions(output,model.collapse);}
void collect_foreign(ForeignOwners& output,const algebra::Instrument& instrument){for(const auto& group:instrument.groups)expressions(output,group);}
void collect_foreign(ForeignOwners& output,const algebra::EvolutionInterval& interval){metadata(output,interval.adapter);collect_foreign(output,*interval.model);}
void collect_foreign(ForeignOwners& output,const algebra::Map& map){
    shared_nodes(map,[&](const auto& node){
        metadata(output,node.selection);
        if(node.interval)collect_foreign(output,*node.interval);
        if(node.instrument)collect_foreign(output,*node.instrument);
        expressions(output,node.amplitudes);
        return false;
    });
}
void collect_foreign(ForeignOwners& output,const execution::Kernel& kernel){expressions(output,kernel.coherent);expressions(output,kernel.channels);}
void collect_foreign(ForeignOwners& output,const execution::PreparedModel& model){collect_foreign(output,*model.full);}
void collect_foreign(ForeignOwners& output,const execution::MapPlan& plan){
    shared_nodes(plan,[&](const auto& node){
        collect_foreign(output,*node.map);metadata(output,node.adapter_metadata);return false;
    });
}
void collect_foreign(ForeignOwners& output,const execution::ProductView& view){for(const auto& row:view.terms){collect_foreign(output,*row.coefficient);expressions(output,row.parts);}}
void collect_foreign(ForeignOwners& output,const structure::LindbladAnalysis& analysis){expressions(output,analysis.coherent);expressions(output,analysis.channels);}
}
