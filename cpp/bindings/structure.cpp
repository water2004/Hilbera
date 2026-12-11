#include "bindings/structure.hpp"
#include "bindings/algebra_expressions.hpp"
#include "structure/lindblad.hpp"
#include "execution/context.hpp"
#include "execution/density_plan.hpp"
#include "propagation/linear_flow.hpp"
#include <nanobind/make_iterator.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <cstring>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace algebra;
using namespace structure;
using Index=structure::Index;
namespace {
ExactInteger integer(nb::handle value){return ExactInteger(nb::cast<std::string>(nb::str(value)));}
nb::object integer_object(const ExactInteger&value){return nb::module_::import_("builtins").attr("int")(value.convert_to<std::string>());}
Rational rational(nb::handle value){if(nb::isinstance<Rational>(value))return nb::cast<Rational>(value);if(nb::hasattr(value,"numerator")&&nb::hasattr(value,"denominator"))return {integer(value.attr("numerator")),integer(value.attr("denominator"))};return Rational::binary(nb::cast<double>(value));}
ExactComplex number(nb::handle value){if(nb::isinstance<ExactComplex>(value))return nb::cast<ExactComplex>(value);if(nb::isinstance<Rational>(value)||nb::hasattr(value,"numerator")&&nb::hasattr(value,"denominator"))return ExactComplex(rational(value));return ExactComplex(nb::cast<std::complex<double>>(value));}
std::int64_t rational_hash(const Rational&r){
    const ExactInteger p=(ExactInteger(1)<<61)-1;ExactInteger denominator=r.denominator()%p;ExactInteger h;
    if(denominator==0)h=314159;else{ExactInteger exponent=p-2,base=denominator,inverse=1;while(exponent!=0){if((exponent&1)!=0)inverse=inverse*base%p;exponent>>=1;if(exponent!=0)base=base*base%p;}h=((r.numerator()<0?-r.numerator():r.numerator())%p)*inverse%p;}
    std::int64_t result=h.convert_to<std::int64_t>();if(r.numerator()<0)result=-result;return result==-1?-2:result;
}
nb::object exact_object(const ExactComplex&z){return nb::cast(z);}
nb::object rational_arithmetic(const Rational& value,nb::handle other,char operation,bool reverse=false){
    if(nb::isinstance<nb::float_>(other)||PyComplex_Check(other.ptr())){
        auto a=std::complex<double>(value.real64()),b=nb::cast<std::complex<double>>(other);
        if(reverse)std::swap(a,b);
        auto result=operation=='+'?a+b:operation=='-'?a-b:operation=='*'?a*b:a/b;
        return PyComplex_Check(other.ptr())?nb::cast(result):nb::cast(result.real());
    }
    auto a=value,b=rational(other);if(reverse)std::swap(a,b);
    return nb::cast(operation=='+'?a+b:operation=='-'?a-b:operation=='*'?a*b:a/b);
}
std::vector<Expr> expressions(nb::handle values){std::vector<Expr> result;for(auto item:nb::borrow<nb::iterable>(values))result.push_back(as_expression(item));return result;}
ScalarValueResolver scalar_resolver(nb::object callback){if(callback.is_none())return {};return [callback=std::move(callback)](const Expr&e){nb::gil_scoped_acquire acquire;return nb::cast<std::complex<double>>(callback(nb::cast(e)));};}
struct SparseValue{SparseEntries entries;explicit SparseValue(SparseEntries values={}):entries(std::move(values)){}};
struct ExactSparseValue{ExactEntries entries;explicit ExactSparseValue(ExactEntries values={}):entries(std::move(values)){}};
SparseEntries sparse_value(nb::handle value){if(nb::isinstance<SparseValue>(value))return nb::cast<const SparseValue&>(value).entries;SparseEntries result;for(auto item:nb::borrow<nb::iterable>(value.attr("items")())){auto pair=nb::cast<nb::tuple>(item);result.emplace(nb::cast<Coordinate>(pair[0]),nb::cast<std::complex<double>>(pair[1]));}return result;}
ExactEntries exact_value(nb::handle value){if(nb::isinstance<ExactSparseValue>(value))return nb::cast<const ExactSparseValue&>(value).entries;ExactEntries result;for(auto item:nb::borrow<nb::iterable>(value.attr("items")())){auto pair=nb::cast<nb::tuple>(item);result.emplace(nb::cast<Coordinate>(pair[0]),number(pair[1]));}return result;}
SparseModes sparse_modes_value(nb::handle value){SparseModes result;for(auto item:nb::borrow<nb::iterable>(value.attr("items")())){auto pair=nb::cast<nb::tuple>(item);result.emplace(rational(pair[0]),sparse_value(pair[1]));}return result;}
nb::dict sparse_modes_object(const SparseModes&values){nb::dict result;for(const auto&[w,entries]:values)result[nb::cast(w)]=nb::cast(SparseValue(entries));return result;}
nb::dict exact_modes_object(const ExactSparseModes&values){nb::dict result;for(const auto&[w,entries]:values)result[nb::cast(w)]=nb::cast(ExactSparseValue(entries));return result;}
nb::tuple terms_object(const OperatorTerms&terms){nb::list result;for(const auto&term:terms)result.append(nb::make_tuple(term.coefficient,term.action));return nb::tuple(result);}
nb::object factors_object(const std::optional<std::vector<FactorModes>>&factors){if(!factors)return nb::none();nb::list result;for(const auto&factor:*factors)result.append(nb::make_tuple(nb::cast(factor.axes),sparse_modes_object(factor.modes)));return nb::tuple(result);}
nb::object local_object(const std::optional<LocalTerms>&terms){if(!terms)return nb::none();return nb::make_tuple(terms->axes,terms->space,terms->coherent,terms->channels);}
std::shared_ptr<LindbladAnalysis> analysis_from_groups(const Space&space,nb::handle groups){std::vector<Expr>h,l;Index index=0;for(auto group:nb::borrow<nb::iterable>(groups)){std::vector<Expr>terms;for(auto item:nb::borrow<nb::iterable>(group)){auto term=nb::cast<nb::tuple>(item);auto c=as_expression(term[0]),op=as_expression(term[1]);terms.push_back(make_expression("scale",{c,op},op->source,op->target));}if(index++==0)h=std::move(terms);else{Expr amplitude;for(const auto&term:terms)amplitude=amplitude?make_expression("add",{amplitude,term},space,space):term;l.push_back(amplitude?amplitude:zero_expression(space));}}return std::make_shared<LindbladAnalysis>(space,std::move(h),std::move(l));}
}
CoordinateRelationPtr as_relation(nb::handle value){if(value.is_none())return unknown_relation();if(nb::isinstance<CoordinateRelation>(value))return nb::cast<RelationPtr>(value);std::vector<Coordinate> entries;for(auto item:nb::borrow<nb::iterable>(value))entries.push_back(nb::cast<Coordinate>(item));return finite_relation(std::move(entries));}
nb::object relation_object(const CoordinateRelationPtr&value){if(!value||value->unknown)return nb::none();return nb::cast(value);}

void bind_structure(nb::module_&m){
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    m.def("tensor_analysis_cache_info",[] {
        const auto info=tensor_analysis_cache_info();nb::dict result;
        result["bytes"]=info.bytes;result["entries"]=info.entries;
        result["byte_limit"]=info.byte_limit;result["entry_limit"]=info.entry_limit;
        result["hits"]=info.hits;result["misses"]=info.misses;return result;
    });
    nb::class_<Rational>(m,"ExactRational")
      .def(nb::new_([](nb::object value,nb::object denominator){return denominator.is_none()?rational(value):Rational(integer(value),integer(denominator));}),"value"_a=0,"denominator"_a.none()=nb::none())
      .def_prop_ro("numerator",[](const Rational&r){return integer_object(r.numerator());})
      .def_prop_ro("denominator",[](const Rational&r){return integer_object(r.denominator());})
      .def("__float__",&Rational::real64).def("__complex__",[](const Rational&r){return std::complex<double>(r.real64());}).def("__int__",[](const Rational&r){return integer_object(r.numerator()/r.denominator());})
      .def("__bool__",[](const Rational&r){return bool(r);}).def("__hash__",&rational_hash)
      .def("__repr__",[](const Rational&r){return "ExactRational("+r.str()+")";})
      .def("__eq__",[](const Rational&r,nb::handle b){try{return r==rational(b);}catch(const std::exception&){return false;}},nb::is_operator())
      .def("__lt__",[](const Rational&r,nb::handle b){return r<rational(b);},nb::is_operator())
      .def("__le__",[](const Rational&r,nb::handle b){return r<=rational(b);},nb::is_operator())
      .def("__gt__",[](const Rational&r,nb::handle b){return r>rational(b);},nb::is_operator())
      .def("__ge__",[](const Rational&r,nb::handle b){return r>=rational(b);},nb::is_operator())
      .def("__neg__",[](const Rational&r){return -r;}).def("__abs__",[](const Rational&r){return r<Rational(0)?-r:r;})
      .def("__add__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'+',false);},nb::is_operator())
      .def("__radd__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'+',true);},nb::is_operator())
      .def("__sub__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'-',false);},nb::is_operator())
      .def("__rsub__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'-',true);},nb::is_operator())
      .def("__mul__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'*',false);},nb::is_operator())
      .def("__rmul__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'*',true);},nb::is_operator())
      .def("__truediv__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'/',false);},nb::is_operator())
      .def("__rtruediv__",[](const Rational&r,nb::handle b){return rational_arithmetic(r,b,'/',true);},nb::is_operator());
    nb::class_<ExactComplex>(m,"ExactComplex")
      .def(nb::new_([](nb::object real,nb::object imag){return ExactComplex(rational(real),rational(imag));}),"real"_a=0,"imag"_a=0)
      .def_ro("real",&ExactComplex::real).def_ro("imag",&ExactComplex::imag)
      .def("__complex__",&ExactComplex::numeric).def("__bool__",[](const ExactComplex&z){return bool(z);})
      .def("__hash__",[](const ExactComplex&z){std::uint64_t h=std::uint64_t(rational_hash(z.real))+1000003u*std::uint64_t(rational_hash(z.imag));auto value=static_cast<std::int64_t>(h);return value==-1?-2:value;})
      .def("__eq__",[](const ExactComplex&z,nb::handle b){try{return z==number(b);}catch(const std::exception&){return false;}},nb::is_operator())
      .def("__neg__",[](const ExactComplex&z){return -z;}).def("conjugate",&ExactComplex::conjugate)
      .def("__add__",[](const ExactComplex&z,nb::handle b){return z+number(b);},nb::is_operator()).def("__radd__",[](const ExactComplex&z,nb::handle b){return number(b)+z;},nb::is_operator())
      .def("__sub__",[](const ExactComplex&z,nb::handle b){return z-number(b);},nb::is_operator()).def("__rsub__",[](const ExactComplex&z,nb::handle b){return number(b)-z;},nb::is_operator())
      .def("__mul__",[](const ExactComplex&z,nb::handle b){return z*number(b);},nb::is_operator()).def("__rmul__",[](const ExactComplex&z,nb::handle b){return number(b)*z;},nb::is_operator())
      .def("__truediv__",[](const ExactComplex&z,nb::handle b){return z/number(b);},nb::is_operator()).def("__rtruediv__",[](const ExactComplex&z,nb::handle b){return number(b)/z;},nb::is_operator())
      .def("__pow__",[](const ExactComplex&z,nb::handle b){auto exponent=number(b);if(exponent.imag||!exponent.real.integer()||exponent.real<Rational(-4096)||exponent.real>Rational(4096))throw UnsupportedScalar("nonrational or excessive proof exponent");ProofBudget budget;try{return z.power(exponent.real.numerator().convert_to<long>(),budget);}catch(const Unproved&e){throw UnsupportedScalar(e.what());}},nb::is_operator());
    m.def("exact_number",[](nb::handle value){return number(value);});
    m.def("exact_constant",[](const Expr&e){try{return exact_constant(e);}catch(const Unproved&error){throw UnsupportedScalar(error.what());}},nogil());
    m.def("expression_modes",[](const Expr&e,nb::object resolve,bool exact){
        nb::dict result;
        if(exact){std::optional<ExactModes> values;{nb::gil_scoped_release release;values=exact_scalar_modes(e);}if(!values)return nb::object(nb::none());for(const auto&[w,z]:*values)result[nb::cast(w)]=nb::cast(z);}
        else{ModesResolver resolver;if(!resolve.is_none())resolver=[resolve](const Expr&node)->std::optional<NumericModes>{nb::gil_scoped_acquire acquire;nb::object modes=resolve(nb::cast(node));if(modes.is_none())return {};NumericModes out;for(auto item:nb::borrow<nb::iterable>(modes.attr("items")())){auto pair=nb::cast<nb::tuple>(item);out.emplace(rational(pair[0]),nb::cast<std::complex<double>>(pair[1]));}return out;};std::optional<NumericModes> values;{nb::gil_scoped_release release;values=scalar_modes(e,resolver);}if(!values)return nb::object(nb::none());for(const auto&[w,z]:*values)result[nb::cast(w)]=nb::cast(z);}
        return nb::object(result);
    },"expression"_a,"resolve"_a.none()=nb::none(),"exact"_a=false);
    m.def("fundamental_period",[](nb::handle values){std::vector<Rational> frequencies;for(auto value:nb::borrow<nb::iterable>(values))frequencies.push_back(rational(value));nb::gil_scoped_release release;return fundamental_period(frequencies);});
    nb::class_<CoordinateRelation>(m,"CoordinateRelation")
      .def(nb::new_([](nb::handle entries){return as_relation(entries);}),"entries"_a)
      .def_prop_ro("unknown",[](const CoordinateRelation&r){return r.unknown;})
      .def("__len__",[](const CoordinateRelation&r){return r.entries.size();})
      .def("__bool__",[](const CoordinateRelation&r){return r.unknown||!r.entries.empty();})
      .def("__hash__",[](const CoordinateRelation&r){return static_cast<std::int64_t>(r.hash());})
      .def("__iter__",[](const CoordinateRelation&r){return nb::make_iterator(nb::type<CoordinateRelation>(),"coordinate_iterator",r.entries.begin(),r.entries.end());},nb::keep_alive<0,1>())
      .def("__contains__",[](const CoordinateRelation&r,Coordinate ij){return r.unknown||std::binary_search(r.entries.begin(),r.entries.end(),ij);})
      .def("__eq__",[](const CoordinateRelation&r,nb::handle other){try{return r==*as_relation(other);}catch(const std::exception&){return false;}},nb::is_operator())
      .def("__or__",[](const RelationPtr&r,nb::handle other){return relation_object(union_relation(r,as_relation(other)));},nb::is_operator())
      .def("__ror__",[](const RelationPtr&r,nb::handle other){return relation_object(union_relation(as_relation(other),r));},nb::is_operator())
      .def("__and__",[](const RelationPtr&r,nb::handle other){return relation_object(intersect_relation(r,as_relation(other)));},nb::is_operator())
      .def("isdisjoint",[](const RelationPtr&r,nb::handle other){auto intersection=intersect_relation(r,as_relation(other));return !intersection->unknown&&intersection->entries.empty();});
    m.def("expression_support",[](const Expr&e,Index limit){RelationPtr value;{nb::gil_scoped_release release;value=expression_support(e,limit);}return relation_object(value);},"expression"_a,"limit"_a=coordinate_capacity);
    m.def("union_support",[](nb::handle a,nb::handle b){return relation_object(union_relation(as_relation(a),as_relation(b)));},"left"_a.none(),"right"_a.none());
    m.def("adjoint_support",[](nb::handle p){return relation_object(adjoint_relation(as_relation(p)));},"support"_a.none());
    m.def("compose_support",[](nb::handle a,nb::handle b,Index rows,Index middle,Index columns,Index limit){auto left=as_relation(a),right=as_relation(b);RelationPtr result;{nb::gil_scoped_release release;result=compose_relation(left,right,rows,middle,columns,limit);}return relation_object(result);},"left"_a.none(),"right"_a.none(),"rows"_a,"middle"_a,"columns"_a,"limit"_a=coordinate_capacity);
    m.def("projector_support",[](nb::handle p,Index dimension){auto proof=as_relation(p);RelationPtr result;{nb::gil_scoped_release release;result=projector_relation(proof,dimension);}return relation_object(result);},"support"_a.none(),"dimension"_a);
    m.def("kraus_support",[](const std::vector<Expr>&amplitudes,nb::handle p){auto proof=as_relation(p);RelationPtr result;{nb::gil_scoped_release release;result=kraus_relation(amplitudes,proof);}return relation_object(result);},"amplitudes"_a,"support"_a.none());
    m.def("traced_support",[](const Expr&e,const Space&kept,const Space&discarded,bool pure){RelationPtr result;{nb::gil_scoped_release release;result=traced_relation(e,kept,discarded,pure);}return relation_object(result);});
    nb::class_<GeneratorRelations>(m,"GeneratorRelations")
      .def_ro("drift",&GeneratorRelations::drift).def_ro("channels",&GeneratorRelations::channels).def_ro("entries",&GeneratorRelations::entries);
    m.def("generator_relations",&generator_relations,nogil());
    m.def("density_closure",[](const GeneratorRelationsPtr&r,nb::handle p,Index dimension,const std::vector<Index>&silent){auto initial=as_relation(p);RelationPtr result;{nb::gil_scoped_release release;result=density_closure(r,initial,dimension,silent);}return relation_object(result);},"relations"_a.none(),"support"_a.none(),"dimension"_a,"silent"_a);
    m.def("amplitude_closure",[](Index dimension,nb::handle p,const std::vector<Adjacency>&relations){auto initial=as_relation(p);RelationPtr result;{nb::gil_scoped_release release;result=amplitude_closure(dimension,initial,relations);}return relation_object(result);},"dimension"_a,"support"_a.none(),"relations"_a);
    m.def("model_amplitude_closure",[](const GeneratorRelationsPtr&r,Index dimension,nb::handle p){auto initial=as_relation(p);RelationPtr result;{nb::gil_scoped_release release;result=amplitude_closure(r,dimension,initial);}return relation_object(result);},"relations"_a.none(),"dimension"_a,"support"_a.none());
    m.def("support_components",&support_components,nogil());
    m.def("support_positions",[](nb::handle p,Index dimension){auto proof=as_relation(p);if(proof->unknown)throw std::invalid_argument("full support has no finite positions");std::vector<Index> positions;positions.reserve(proof->entries.size());for(const auto&[i,j]:proof->entries){if(j&&dimension>(std::numeric_limits<Index>::max()-i)/j)throw std::overflow_error("coordinate position exceeds addressable range");positions.push_back(i+dimension*j);}std::sort(positions.begin(),positions.end());return positions;});
    nb::class_<SparseValue>(m,"SparseCoordinates")
      .def(nb::new_([](nb::object value){return SparseValue(value.is_none()?SparseEntries{}:sparse_value(value));}),"entries"_a.none()=nb::none())
      .def("__len__",[](const SparseValue&v){return v.entries.size();}).def("__bool__",[](const SparseValue&v){return !v.entries.empty();})
      .def("__iter__",[](const SparseValue&v){return nb::make_key_iterator(nb::type<SparseValue>(),"sparse_keys",v.entries.begin(),v.entries.end());},nb::keep_alive<0,1>())
      .def("items",[](const SparseValue&v){return nb::make_iterator(nb::type<SparseValue>(),"sparse_items",v.entries.begin(),v.entries.end());},nb::keep_alive<0,1>())
      .def("values",[](const SparseValue&v){return nb::make_value_iterator(nb::type<SparseValue>(),"sparse_values",v.entries.begin(),v.entries.end());},nb::keep_alive<0,1>())
      .def("__getitem__",[](const SparseValue&v,Coordinate key){auto it=v.entries.find(key);if(it==v.entries.end())throw nb::key_error();return it->second;})
      .def("__setitem__",[](SparseValue&v,Coordinate key,std::complex<double> z){v.entries[key]=z;})
      .def("__contains__",[](const SparseValue&v,Coordinate key){return v.entries.count(key)!=0;})
      .def("get",[](const SparseValue&v,Coordinate key,std::complex<double> fallback){auto it=v.entries.find(key);return it==v.entries.end()?fallback:it->second;},"key"_a,"default"_a=std::complex<double>{})
      .def("copy",[](const SparseValue&v){return v;})
      .def("__eq__",[](const SparseValue&v,nb::handle other){try{return v.entries==sparse_value(other);}catch(const std::exception&){return false;}},nb::is_operator());
    nb::class_<ExactSparseValue>(m,"ExactSparseCoordinates")
      .def(nb::new_([](nb::object value){return ExactSparseValue(value.is_none()?ExactEntries{}:exact_value(value));}),"entries"_a.none()=nb::none())
      .def("__len__",[](const ExactSparseValue&v){return v.entries.size();}).def("__bool__",[](const ExactSparseValue&v){return !v.entries.empty();})
      .def("__iter__",[](const ExactSparseValue&v){return nb::make_key_iterator(nb::type<ExactSparseValue>(),"exact_sparse_keys",v.entries.begin(),v.entries.end());},nb::keep_alive<0,1>())
      .def("items",[](const ExactSparseValue&v){return nb::make_iterator(nb::type<ExactSparseValue>(),"exact_sparse_items",v.entries.begin(),v.entries.end());},nb::keep_alive<0,1>())
      .def("values",[](const ExactSparseValue&v){return nb::make_value_iterator(nb::type<ExactSparseValue>(),"exact_sparse_values",v.entries.begin(),v.entries.end());},nb::keep_alive<0,1>())
      .def("__getitem__",[](const ExactSparseValue&v,Coordinate key){auto it=v.entries.find(key);if(it==v.entries.end())throw nb::key_error();return it->second;})
      .def("__setitem__",[](ExactSparseValue&v,Coordinate key,nb::handle z){v.entries[key]=number(z);})
      .def("__contains__",[](const ExactSparseValue&v,Coordinate key){return v.entries.count(key)!=0;})
      .def("get",[](const ExactSparseValue&v,Coordinate key,nb::handle fallback){auto it=v.entries.find(key);return it==v.entries.end()?number(fallback):it->second;},"key"_a,"default"_a=0)
      .def("copy",[](const ExactSparseValue&v){return v;})
      .def("__eq__",[](const ExactSparseValue&v,nb::handle other){try{return v.entries==exact_value(other);}catch(const std::exception&){return false;}},nb::is_operator());
    m.def("sparse_coordinates",[](const Expr&e,nb::object scalar,Index limit,bool exact){
        if(exact){ProofBudget budget;budget.entries=limit;std::optional<ExactEntries>result;{nb::gil_scoped_release release;result=exact_coordinates(e,budget);}return result?nb::cast(ExactSparseValue(std::move(*result))):nb::object(nb::none());}
        auto resolver=scalar_resolver(std::move(scalar));std::optional<SparseEntries>result;{nb::gil_scoped_release release;result=sparse_coordinates(e,resolver,limit);}return result?nb::cast(SparseValue(std::move(*result))):nb::object(nb::none());
    },"expression"_a,"scalar"_a.none()=nb::none(),"limit"_a=coordinate_capacity,"exact"_a=false);
    m.def("sparse_adjoint",[](nb::handle values){return nb::isinstance<ExactSparseValue>(values)?nb::cast(ExactSparseValue(exact_adjoint(exact_value(values)))):nb::cast(SparseValue(sparse_adjoint(sparse_value(values))));});
    m.def("sparse_multiply",[](nb::handle a,nb::handle b,Index limit){if(nb::isinstance<ExactSparseValue>(a)||nb::isinstance<ExactSparseValue>(b)){auto left=exact_value(a),right=exact_value(b);ProofBudget budget;budget.entries=limit;ExactEntries result;{nb::gil_scoped_release release;result=exact_multiply(left,right,budget);}return nb::cast(ExactSparseValue(std::move(result)));}auto left=sparse_value(a),right=sparse_value(b);SparseEntries result;{nb::gil_scoped_release release;result=sparse_multiply(left,right,limit);}return nb::cast(SparseValue(std::move(result)));});
    m.def("sparse_accumulate",[](nb::handle target,nb::handle source,nb::handle weight){
        if(nb::isinstance<ExactSparseValue>(target)){auto&entries=nb::cast<ExactSparseValue&>(target).entries;auto from=exact_value(source);auto z=number(weight);ProofBudget budget;nb::gil_scoped_release release;exact_accumulate(entries,from,z,budget);}
        else if(nb::isinstance<SparseValue>(target)){auto&entries=nb::cast<SparseValue&>(target).entries;auto from=sparse_value(source);auto z=nb::cast<std::complex<double>>(weight);nb::gil_scoped_release release;sparse_accumulate(entries,from,z);}
        else if(nb::isinstance<ExactSparseValue>(source)||nb::isinstance<ExactComplex>(weight)){auto entries=exact_value(target),from=exact_value(source);auto z=number(weight);ProofBudget budget;{nb::gil_scoped_release release;exact_accumulate(entries,from,z,budget);}target.attr("clear")();for(const auto&[ij,value]:entries)target[nb::cast(ij)]=nb::cast(value);}
        else{auto entries=sparse_value(target),from=sparse_value(source);auto z=nb::cast<std::complex<double>>(weight);{nb::gil_scoped_release release;sparse_accumulate(entries,from,z);}target.attr("clear")();for(const auto&[ij,value]:entries)target[nb::cast(ij)]=nb::cast(value);}
    });
    m.def("prepare_density_feed",[](const std::shared_ptr<Runtime>&runtime,Index size,nb::handle values){auto modes=sparse_modes_value(values);nb::gil_scoped_release release;return execution::density_feed(runtime,size,modes);});
    m.def("prepare_sparse_action",[](const std::shared_ptr<execution::Context>&context,Index rows,Index columns,nb::handle values,bool drift){auto entries=sparse_value(values);nb::gil_scoped_release release;std::lock_guard lock(context->runtime->mutex);return execution::sparse_action(*context->runtime,rows,columns,entries,drift);},"context"_a,"rows"_a,"columns"_a,"values"_a,"drift"_a=false);
    m.def("sparse_csr",[](Index rows,nb::handle values){auto entries=sparse_value(values);CSR result;{nb::gil_scoped_release release;result=csr_entries(rows,entries);}return nb::make_tuple(result.offsets,result.columns,result.values);});
    m.def("coordinate_bytes",[](const std::vector<std::complex<double>>&values){return nb::bytes(values.data(),values.size()*sizeof(std::complex<double>));});
    m.def("operator_fourier",[](const Expr&e,nb::object scalar){auto resolve=scalar_resolver(std::move(scalar));std::optional<std::map<Rational,Expr>>result;{nb::gil_scoped_release release;result=operator_fourier(e,resolve);}return nb::cast(result);},"expression"_a,"scalar"_a.none()=nb::none());
    m.def("operator_terms",[](const Expr&e,bool separate_summands,bool separate_time){OperatorTerms terms;{nb::gil_scoped_release release;terms=operator_terms(e,separate_summands,separate_time);}return terms_object(terms);},"expression"_a,"separate_summands"_a=false,"separate_time"_a=true);
    m.def("linear_summands",&linear_summands,nogil());
    m.def("tensor_action",[](const Expr&e){TensorAction action;{nb::gil_scoped_release release;action=tensor_action(e);}return nb::make_tuple(action.axes,action.expression);});
    m.def("local_terms",[](const Space&space,const std::vector<Expr>&h,const std::vector<Expr>&l){std::optional<LocalTerms>result;{nb::gil_scoped_release release;result=local_terms(space,h,l);}return local_object(result);});
    m.def("independent_terms",[](const Space&space,const std::vector<Expr>&h,const std::vector<Expr>&l){std::vector<IndependentTerms>terms;{nb::gil_scoped_release release;terms=independent_terms(space,h,l);}nb::list result;for(const auto&t:terms)result.append(nb::make_tuple(t.axes,t.space,t.coherent,t.channels,t.channel_ids));return nb::tuple(result);});
    nb::class_<LindbladAnalysis>(m,"LindbladAnalysis",nb::dynamic_attr())
      .def(nb::new_([](Space space,std::vector<Expr>h,std::vector<Expr>l){return std::make_shared<LindbladAnalysis>(std::move(space),std::move(h),std::move(l));}),"space"_a,"coherent"_a,"channels"_a,nogil())
      .def_prop_ro("groups",[](const LindbladAnalysis&a){nb::list groups;for(const auto&g:a.groups)groups.append(terms_object(g));return nb::tuple(groups);})
      .def_ro("timed",&LindbladAnalysis::timed)
      .def_prop_ro("diagnostics",&LindbladAnalysis::diagnostics,nogil())
      .def("modes",[](const LindbladAnalysis&a,nb::object scalar){auto resolver=scalar_resolver(std::move(scalar));std::optional<std::vector<NumericOperatorModes>>modes;{nb::gil_scoped_release release;modes=a.modes(resolver);}if(!modes)return nb::object(nb::none());nb::list result;for(const auto&group:*modes){nb::dict values;for(const auto&[w,terms]:group){nb::list entries;for(const auto&[z,e]:terms)entries.append(nb::make_tuple(z,e));values[nb::cast(w)]=entries;}result.append(values);}return nb::object(nb::tuple(result));},"scalar"_a.none()=nb::none())
      .def("drift_operators",[](const LindbladAnalysis&a,nb::object scalar){auto resolve=scalar_resolver(std::move(scalar));std::optional<std::map<Rational,Expr>>result;{nb::gil_scoped_release release;result=a.drift_operators(resolve);}return nb::cast(result);},"scalar"_a.none()=nb::none())
      .def("constant_sparse_drift",[](const LindbladAnalysis&a,nb::object scalar){auto resolve=scalar_resolver(std::move(scalar));std::optional<SparseEntries>result;{nb::gil_scoped_release release;result=a.constant_sparse_drift(resolve);}return result?nb::cast(SparseValue(std::move(*result))):nb::object(nb::none());},"scalar"_a.none()=nb::none())
      .def("exact_drift_terms",[](const LindbladAnalysis&a){std::optional<ExactOperatorModes>terms;{nb::gil_scoped_release release;terms=a.exact_drift_terms();}if(!terms)return nb::object(nb::none());nb::dict result;for(const auto&[w,g]:*terms){nb::list group;for(const auto&[z,e]:g)group.append(nb::make_tuple(z,e));result[nb::cast(w)]=group;}return nb::object(result);})
      .def("exact_drift_modes",[](const LindbladAnalysis&a){std::optional<ExactSparseModes>result;{nb::gil_scoped_release release;result=a.exact_drift_modes();}return result?nb::object(exact_modes_object(*result)):nb::object(nb::none());})
      .def("factor_modes",[](const LindbladAnalysis&a){std::optional<std::vector<FactorModes>>result;{nb::gil_scoped_release release;result=a.factor_modes();}return factors_object(result);})
      .def("sparse_modes",[](const LindbladAnalysis&a,nb::object scalar){auto resolver=scalar_resolver(std::move(scalar));std::optional<std::vector<SparseModes>>result;{nb::gil_scoped_release release;result=a.sparse_modes(resolver);}if(!result)return nb::object(nb::none());nb::list groups;for(const auto&g:*result)groups.append(sparse_modes_object(g));return nb::object(nb::tuple(groups));},"scalar"_a.none()=nb::none())
      .def("max_frequency",[](const LindbladAnalysis&a,nb::object scalar){auto resolver=scalar_resolver(std::move(scalar));nb::gil_scoped_release release;return a.max_frequency(resolver);},"scalar"_a.none()=nb::none())
      .def("verified_hamiltonian",[](const LindbladAnalysis&a,double epsilon,nb::object scalar){auto resolver=scalar_resolver(std::move(scalar));nb::gil_scoped_release release;return a.verified_hamiltonian(epsilon,resolver);},"epsilon"_a,"scalar"_a.none()=nb::none())
      .def("exact_hermitian_hamiltonian",&LindbladAnalysis::exact_hermitian_hamiltonian,nogil());
    m.def("factorized_drift",[](const Space&space,nb::handle groups){auto analysis=analysis_from_groups(space,groups);if(analysis->timed)return nb::object(nb::none());std::optional<std::vector<FactorModes>>result;{nb::gil_scoped_release release;result=analysis->factor_modes();}if(!result)return nb::object(nb::none());nb::list out;for(const auto&part:*result){if(part.modes.size()>1||part.modes.size()==1&&bool(part.modes.begin()->first))return nb::object(nb::none());out.append(nb::make_tuple(part.axes,SparseValue(part.modes.empty()?SparseEntries{}:part.modes.begin()->second)));}return nb::object(nb::tuple(out));});
    m.def("factorized_modes",[](const Space&space,nb::handle modes,const std::vector<Expr>&coherent){if(modes.is_none())return nb::object(nb::none());ExactSparseModes values;for(auto item:nb::borrow<nb::iterable>(modes.attr("items")())){auto pair=nb::cast<nb::tuple>(item);values.emplace(rational(pair[0]),exact_value(pair[1]));}std::optional<std::vector<FactorModes>>result;{nb::gil_scoped_release release;result=factorized_modes(space,values,coherent);}return factors_object(result);},"space"_a,"modes"_a.none(),"coherent"_a);
    m.def("density_generator_modes",[](nb::handle groups,Index dimension,const std::optional<std::vector<Index>>&positions,const std::vector<Index>&silent){std::vector<SparseModes>values;for(auto group:nb::borrow<nb::iterable>(groups))values.push_back(sparse_modes_value(group));std::optional<SparseModes>result;{nb::gil_scoped_release release;result=density_generator_modes(values,dimension,positions,silent);}return result?nb::object(sparse_modes_object(*result)):nb::object(nb::none());},"groups"_a,"dimension"_a,"positions"_a.none(),"silent"_a);
    m.def("triangular_jordan_edge",[](nb::handle entries){auto values=sparse_value(entries);nb::gil_scoped_release release;return triangular_jordan_edge(values);});
    m.def("feed_forward_support",[](nb::handle base,nb::handle harmonics){auto b=sparse_value(base);std::vector<SparseEntries>h;for(auto item:nb::borrow<nb::iterable>(harmonics))h.push_back(sparse_value(item));std::optional<std::pair<std::vector<Index>,std::vector<Index>>>result;{nb::gil_scoped_release release;result=feed_forward_support(b,h);}return nb::cast(result);});
    nb::exception<Unproved>(m,"UnprovedStructure");
}
} // namespace hb::bindings
