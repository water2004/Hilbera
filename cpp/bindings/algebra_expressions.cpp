#include "bindings/algebra_expressions.hpp"
#include "bindings/algebra_integer.hpp"
#include "bindings/execution_leaf.hpp"
#include "algebra/placement.hpp"
#include "structure/properties.hpp"
#include "algebra/time.hpp"

#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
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
bool density_role(const Expr& expr) {
    return expr->endomorphism() && !expr->scalar() &&
        (expr->facts.density || structure::expression_properties(expr).density);
}
BigInt integer_from(nb::handle value) {
    return nb::cast<BigInt>(value);
}
nb::object integer_to(const BigInt& value) {
    return nb::cast(value);
}
nb::tuple tuple_of(const std::vector<Expr>& values) {
    nb::list result;
    for (const auto& value:values) result.append(nb::cast(value));
    return nb::tuple(result);
}
nb::tuple indices_tuple(const std::vector<std::size_t>& values) {
    nb::list result;
    for (auto value:values) result.append(value);
    return nb::tuple(result);
}
Expr callback_expression(nb::handle callback) {
    auto owner=std::make_shared<ForeignOwner>(callback);
    return make_expression("time",{},Space::unit(),Space::unit(),false,{},0,{},std::make_shared<PythonScalarCallback>(std::move(owner)));
}
nb::object callback_object(const Expr& expr) {
    if(auto python=std::dynamic_pointer_cast<const PythonScalarCallback>(expr->leaf))return python->owner->get();
    auto callback=std::dynamic_pointer_cast<const CallbackLeaf>(expr->leaf);
    if(!callback)throw UnsupportedScalar("callback has no callable adapter");
    return nb::cpp_function([callback](double time){return callback->function(time);});
}
ScalarResolver scalar_resolver(nb::object resolver) {
    if(resolver.is_none())return {};
    auto owner=std::make_shared<ForeignOwner>(resolver);
    return [owner](const Expr& expr){
        nb::gil_scoped_acquire acquire;
        nb::object value=owner->get()(nb::cast(expr));
        if(nb::isinstance<Expression>(value) || nb::hasattr(value,"_native"))return as_expression(value);
        if(PyCallable_Check(value.ptr()))return callback_expression(value);
        return literal(nb::cast<ScalarValue>(value));
    };
}
Expr scalar_argument(nb::handle value) {
    return nb::isinstance<Expression>(value) ? nb::cast<Expr>(value) : literal(nb::cast<ScalarValue>(value));
}
Rational rational_from(nb::handle value) {
    if(nb::hasattr(value,"numerator") && nb::hasattr(value,"denominator"))
        return {integer_from(value.attr("numerator")),integer_from(value.attr("denominator"))};
    return Rational::binary(nb::cast<double>(value));
}
Expr expression_new(const std::string& operation,nb::tuple args,Space source,Space target,bool scoped) {
    if(operation=="buffer")return parse_resident_leaf(args,source,target,scoped);
    if(operation=="piecewise"){
        auto intervals=nb::cast<std::vector<std::pair<double,double>>>(args[0]);
        std::vector<Expr> values;
        for(std::size_t i=2;i<args.size();++i)values.push_back(as_expression(args[i]));
        auto otherwise=as_expression(args[1]);
        nb::gil_scoped_release release;
        auto result=piecewise_expression(std::move(intervals),std::move(values),std::move(otherwise));
        return scoped?with_scope(result):result;
    }
    std::vector<Expr> children;
    ScalarValue value{};
    BigInt integer=0;
    std::vector<std::size_t> indices;
    std::shared_ptr<const LeafData> leaf;
    Rational frequency;
    if(operation=="scalar"||operation=="numeric_scalar")value=nb::cast<ScalarValue>(args[0]);
    else if(operation=="time") {
        if(args.size()) {
            if(!PyCallable_Check(args[0].ptr()))throw std::invalid_argument("time_coefficient requires a callable");
            auto owner=std::make_shared<ForeignOwner>(args[0]);
            leaf=std::make_shared<PythonScalarCallback>(std::move(owner));
        }
    } else if(operation=="harmonic") {
        frequency=rational_from(args[0]);
        value=frequency.real64();
    } else if(operation=="basis")integer=integer_from(args[1]);
    else if(operation=="include")integer=integer_from(args[2]);
    else if(operation=="indices") {
        // Canonical inclusions carry endpoints. Only an explicitly supplied
        // coordinate sequence needs storage; the old lazy injection is a view.
        if(nb::isinstance<nb::tuple>(args[2]) || nb::isinstance<nb::list>(args[2]))
            indices=nb::cast<std::vector<std::size_t>>(args[2]);
    } else if(operation=="power") {children={as_expression(args[0])};integer=integer_from(args[1]);}
    else if(operation=="lift") {children={as_expression(args[0])};indices=nb::cast<std::vector<std::size_t>>(args[1]);}
    else if(operation=="array") {
        auto data=nb::cast<nb::bytes>(args[0]);
        const auto rows=target.numeric_dim(),cols=source.numeric_dim();
        if(cols && rows>std::numeric_limits<std::size_t>::max()/cols)throw std::overflow_error("array shape exceeds addressable memory");
        const auto count=rows*cols;
        if(count>std::numeric_limits<std::size_t>::max()/sizeof(ScalarValue) || data.size()!=count*sizeof(ScalarValue))
            throw std::invalid_argument("immutable array data does not match its mathematical endpoints");
        std::vector<ScalarValue> values(count);
        std::memcpy(values.data(),data.c_str(),data.size());
        leaf=std::make_shared<DenseLeaf>(std::move(values));
    } else if(operation=="csr") {
        auto values=nb::cast<std::vector<ScalarValue>>(args[0]);
        auto columns=nb::cast<std::vector<std::size_t>>(args[1]);
        auto offsets=nb::cast<std::vector<std::size_t>>(args[2]);
        if(values.size()!=columns.size() || offsets.size()!=target.numeric_dim()+1 || offsets.empty() || offsets.front()!=0 || offsets.back()!=values.size())
            throw std::invalid_argument("CSR data does not match its mathematical endpoints");
        leaf=std::make_shared<SparseLeaf>(std::move(values),std::move(columns),std::move(offsets));
    } else {
        for(auto arg:args)if(nb::isinstance<Expression>(arg) || nb::hasattr(arg,"_native"))children.push_back(as_expression(arg));
    }
    nb::gil_scoped_release release;
    return make_expression(operation,std::move(children),std::move(source),std::move(target),scoped,value,
                           std::move(integer),std::move(indices),std::move(leaf),std::move(frequency));
}
nb::tuple expression_args(const Expr& expr) {
    const auto& op=expr->operation;
    if(op=="buffer")return resident_arguments(expr);
    if(op=="scalar"||op=="numeric_scalar")return nb::make_tuple(expr->value);
    if(op=="time")return expr->leaf ? nb::make_tuple(callback_object(expr)) : nb::tuple();
    if(op=="piecewise"){
        const auto leaf=std::dynamic_pointer_cast<const PiecewiseIntervals>(expr->leaf);
        nb::list args;args.append(nb::cast(leaf->intervals));
        for(const auto& child:expr->children)args.append(nb::cast(child));
        return nb::tuple(args);
    }
    if(op=="harmonic") {
        const auto fraction=nb::module_::import_("fractions").attr("Fraction");
        return nb::make_tuple(fraction(integer_to(expr->frequency.numerator()),integer_to(expr->frequency.denominator())));
    }
    if(op=="basis")return nb::make_tuple(integer_to(expr->target.dim()),integer_to(expr->integer));
    if(op=="identity")return nb::make_tuple(integer_to(expr->source.dim()));
    if(op=="include")return nb::make_tuple(integer_to(expr->target.dim()),integer_to(expr->source.dim()),integer_to(expr->integer));
    if(op=="indices") {
        auto positions=expr->indices;
        if(positions.empty()) {nb::gil_scoped_release release;positions=inclusion_indices(expr->source,expr->target);}
        return nb::make_tuple(integer_to(expr->target.dim()),integer_to(expr->source.dim()),indices_tuple(positions));
    }
    if(op=="power")return nb::make_tuple(nb::cast(expr->children.at(0)),integer_to(expr->integer));
    if(op=="lift")return nb::make_tuple(nb::cast(expr->children.at(0)),indices_tuple(expr->indices));
    if(op=="array") {
        const auto leaf=std::dynamic_pointer_cast<const DenseLeaf>(expr->leaf);
        return nb::make_tuple(nb::bytes(leaf->values.data(),leaf->values.size()*sizeof(ScalarValue)));
    }
    if(op=="csr") {
        const auto leaf=std::dynamic_pointer_cast<const SparseLeaf>(expr->leaf);
        nb::list values;for(const auto& value:leaf->values)values.append(value);
        return nb::make_tuple(nb::tuple(values),indices_tuple(leaf->columns),indices_tuple(leaf->offsets),nb::make_tuple(integer_to(expr->target.dim()),integer_to(expr->source.dim())));
    }
    return tuple_of(expr->children);
}
}
Expr as_expression(nb::handle value) {
    return nb::cast<Expr>(nb::isinstance<Expression>(value) ? value : value.attr("_native"));
}
void bind_algebra_expressions(nb::module_& module) {
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    bind_foreign(module);
    nb::exception<Absent>(module,"AbsentPlacement",module.attr("SpaceError"));
    nb::exception<ContextRequired>(module,"ContextRequired",module.attr("SpaceError"));
    nb::exception<UnsupportedScalar>(module,"UnsupportedScalarExpression",PyExc_ValueError);
    nb::exception<ScalarDivisionByZero>(module,"ScalarDivisionByZero",PyExc_ZeroDivisionError);
    nb::class_<Operand>(module,"AmplitudeOperand")
        .def_prop_ro("symbol",[](const Operand& value){return value.symbol->identity;})
        .def_ro("occurrence",&Operand::occurrence)
        .def("__eq__",[](const Operand& a,const Operand& b){return a==b;},nb::is_operator())
        .def("__hash__",[](const Operand& value){
            auto hash=std::hash<std::string>{}(value.symbol->identity);
            for(const auto& space:value.occurrence)hash^=space.hash()+0x9e3779b9+(hash<<6)+(hash>>2);
            return hash;
        });
    nb::class_<Expression>(module,"NativeExpression",nb::is_weak_referenceable(),nb::dynamic_attr())
        .def_ro("operation",&Expression::operation)
        .def_ro("source",&Expression::source)
        .def_ro("target",&Expression::target)
        .def_ro("scoped",&Expression::scoped)
        .def_ro("id",&Expression::id)
        .def_ro("timed",&Expression::timed)
        .def_ro("has_callback",&Expression::has_callback)
        .def_ro("owns_callback",&Expression::owns_callback)
        .def_ro("has_resident",&Expression::has_resident)
        .def_prop_ro("density",&density_role)
        .def_prop_ro("_wrapper_kind",[](const Expr& expr){
            // One language dispatch query, using the same Native facts as the
            // public inspection properties. This does not change linear_kind.
            const auto kind=expr->linear_kind();
            return kind==0 && density_role(expr) ? 4u : kind;
        })
        .def_prop_ro("positive_established",[](const Expr& expr){return established(expr->facts.positive) || established(expr->facts.positive_definite) || established(expr->facts.projection) || established(structure::expression_properties(expr).positive);})
        .def_ro("has_piecewise",&Expression::has_piecewise)
        .def_ro("operand",&Expression::operand)
        .def_prop_ro("linear_kind",&Expression::linear_kind)
        .def_prop_ro("open",&Expression::open)
        .def_prop_ro("endomorphism",&Expression::endomorphism)
        .def_prop_ro("args",&expression_args)
        .def("with_scope",&with_scope,nogil())
        .def("with_operand",&with_operand,nogil())
        .def("__hash__",[](const Expression& expression){return expression.id;})
        .def("__eq__",[](const Expression& a,const Expression& b){return a.id==b.id;},nb::is_operator());
    module.def("make_expression",&expression_new,"operation"_a,"args"_a,"source"_a,"target"_a,"scoped"_a=false);
    module.def("restore_expression_operand",[](const Expr& expr,const std::string& symbol,std::vector<Space> occurrence){
        return with_operand(expr,std::make_shared<Operand>(Operand{std::make_shared<OperandSymbol>(OperandSymbol{symbol}),std::move(occurrence)}));
    },nogil());
    module.def("expression_binary",[](const std::string& operation,const Expr& left,const Expr& right){
        return structure::resolve_state_expression(binary_expression(operation,left,right));
    },nogil());
    module.def("expression_scale",[](const Expr& expression,nb::handle coefficient,bool divide) {
        auto factor=scalar_argument(coefficient);
        nb::gil_scoped_release release;
        return scale_expression(expression,factor,divide);
    },"expression"_a,"coefficient"_a,"divide"_a=false);
    module.def("expression_dagger",&dagger_expression,nogil());
    module.def("expression_basis",&basis_expressions,nogil());
    module.def("expression_primitive_basis",[](std::size_t dimension) {
        auto space=Space::primitive(dimension);
        return std::make_pair(space,basis_expressions(space));
    },nogil());
    module.def("expression_scalar",[](const std::string& operation,nb::handle left,nb::object right) {
        auto first=scalar_argument(left);
        auto second=right.is_none() ? Expr{} : scalar_argument(right);
        nb::gil_scoped_release release;
        if(!first->scalar() || (second && !second->scalar()))throw AlgebraError("scalar arithmetic requires scalar expressions");
        std::vector<Expr> children{std::move(first)};
        if(second)children.push_back(std::move(second));
        return make_expression(operation,std::move(children),Space::unit(),Space::unit());
    },"operation"_a,"left"_a,"right"_a.none()=nb::none());
    module.def("expression_tensor",&tensor_expression,nogil());
    module.def("expression_joint",&structure::joint_states,nogil());
    module.def("expression_density",&structure::declare_density,nogil());
    module.def("expression_facts",[](const Expr& expr){const auto& p=expr->facts;return std::vector<unsigned>{unsigned(p.density),
        unsigned(p.hermitian),unsigned(p.positive),unsigned(p.positive_definite),unsigned(p.isometry),unsigned(p.unitary),unsigned(p.projection),unsigned(p.normalized)};});
    module.def("restore_expression_facts",[](const Expr& expr,const std::vector<unsigned>& values){
        if(values.size()!=8 || values[0]>1 || std::any_of(values.begin()+1,values.end(),[](unsigned x){return x>3;}))
            throw std::invalid_argument("invalid mathematical property evidence");
        MathematicalProperties p;p.density=bool(values[0]);
        p.hermitian=PropertyEvidence(values[1]);p.positive=PropertyEvidence(values[2]);p.positive_definite=PropertyEvidence(values[3]);
        p.isometry=PropertyEvidence(values[4]);p.unitary=PropertyEvidence(values[5]);p.projection=PropertyEvidence(values[6]);p.normalized=PropertyEvidence(values[7]);
        return with_properties(expr,p);
    });
    module.def("expression_properties",[](const Expr& expr) {
        const auto p=structure::expression_properties(expr);
        const char* names[]={"unknown","declared","validated","proved"};
        nb::dict result;
        result["hermitian"]=names[unsigned(p.hermitian)];result["positive"]=names[unsigned(p.positive)];
        result["positive_definite"]=names[unsigned(p.positive_definite)];result["isometry"]=names[unsigned(p.isometry)];
        result["unitary"]=names[unsigned(p.unitary)];result["projection"]=names[unsigned(p.projection)];
        result["normalized"]=names[unsigned(p.normalized)];return result;
    });
    module.def("expression_piecewise",[](std::vector<std::pair<double,double>> intervals,nb::tuple values,nb::handle otherwise){
        std::vector<Expr> children;for(auto value:values)children.push_back(scalar_argument(value));
        auto fallback=scalar_argument(otherwise);nb::gil_scoped_release release;
        return piecewise_expression(std::move(intervals),std::move(children),std::move(fallback));
    });
    module.def("expression_time_branch",&time_branch,nogil());
    module.def("expression_time_breakpoints",&time_breakpoints,nogil());
    module.def("expression_adjoint",&adjoint_expression,nogil());
    module.def("expression_power",[](const Expr& expr,nb::handle exponent){auto n=integer_from(exponent);nb::gil_scoped_release release;return power_expression(expr,n);});
    module.def("expression_freeze",[](const Expr& expr,double time,nb::object resolve){auto resolver=scalar_resolver(resolve);nb::gil_scoped_release release;return freeze_expression(expr,time,resolver);},"expr"_a,"time"_a,"resolve"_a.none()=nb::none());
    module.def("expression_evaluate",[](const Expr& expr,std::optional<double> time,nb::object resolve){auto resolver=scalar_resolver(resolve);nb::gil_scoped_release release;return evaluate_scalar(expr,time,resolver);},"expr"_a,"time"_a=nb::none(),"resolve"_a.none()=nb::none());
    module.def("expression_is_real",&scalar_is_real,nogil());
    module.def("expression_programs",[](const std::vector<Expr>& expressions,nb::object resolve){
        auto resolver=scalar_resolver(resolve);
        ScalarProgram program;
        {nb::gil_scoped_release release;program=scalar_programs(expressions,resolver);}
        nb::list instructions,roots;
        for(const auto& ins:program.instructions) instructions.append(nb::make_tuple(ins.operation,indices_tuple(ins.operands),ins.callback ? callback_object(ins.callback) : nb::cast(ins.value)));
        for(auto root:program.roots)roots.append(root);
        return nb::make_tuple(instructions,nb::tuple(roots));
    },"expressions"_a,"resolve"_a.none()=nb::none());
    module.def("expression_resolve",&resolve_ambient,nogil());
    module.def("expression_place",&place,"expression"_a,"source"_a,"target"_a=Space{},nogil());
    module.def("expression_place_square",&place_square,nogil());
    module.def("expression_place_group",&place_group,"expressions"_a,"source"_a,"target"_a=Space{},nogil());
    module.def("expression_common_space",&common_space,nogil());
    module.def("expression_tensor_lift",&tensor_lift,nogil());
    module.def("expression_bound_binary",&bound_binary,nogil());
    module.def("expression_contextual_binary",&contextual_binary,nogil());
    module.def("expression_square_only",&square_only,nogil());
    module.def("expression_named_binding",&named_binding,nogil());
    module.def("expression_place_amplitude",&place_amplitude,nogil());
    nb::class_<Section>(module,"NativeSection")
        .def(nb::init<Space,Space>())
        .def_ro("local",&Section::local)
        .def_ro("spectator",&Section::spectator)
        .def_prop_ro("space",&Section::space)
        .def("__eq__",[](const Section& a,const Section& b){return a==b;},nb::is_operator())
        .def("__hash__",[](const Section& a){return a.local.hash() ^ (a.spectator.hash()<<1);});
    module.def("selected_section",&selected_section,nogil());
    module.def("section_layout",[](const Space& space,const Section& section){const auto layout=section_layout(space,section);return nb::make_tuple(layout.support,indices_tuple(layout.axes),layout.spectator);});
    module.def("map_sections",&map_sections,nogil());
    module.def("map_occurrence",[](const Space& ls,const Space& lt,const Space& source,const Space& target){
        MapOccurrence occurrence;
        {nb::gil_scoped_release release;occurrence=map_occurrence(ls,lt,source,target);}
        return nb::make_tuple(occurrence.target,occurrence.source,occurrence.destination);
    },"local_source"_a,"local_target"_a,"source"_a,"target"_a=Space{});
}
} // namespace hb::bindings
