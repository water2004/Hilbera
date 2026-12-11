#include "bindings/products.hpp"
#include "bindings/algebra_expressions.hpp"
#include "bindings/algebra_integer.hpp"
#include "algebra/models.hpp"
#include "execution/products.hpp"
#include "execution/contractions.hpp"
#include "execution/operations.hpp"
#include "execution/model_plan.hpp"
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/string.h>

namespace nb=nanobind;
using namespace nb::literals;
namespace hb::bindings {
using namespace execution;
using namespace algebra;
namespace {
nb::tuple product_rows(const ProductView& view){
    nb::list rows;
    for(const auto& row:view.terms){nb::list parts;for(const auto& part:row.parts)parts.append(nb::cast(part));rows.append(nb::make_tuple(row.coefficient,nb::tuple(parts)));}
    return nb::tuple(rows);
}
}
void bind_products(nb::module_& module){
    using nogil=nb::call_guard<nb::gil_scoped_release>;
    nb::class_<ProductView>(module,"NativeProductView",nb::dynamic_attr())
        .def_ro("source",&ProductView::source)
        .def_ro("target",&ProductView::target)
        .def_ro("groups",&ProductView::groups)
        .def_prop_ro("terms",&product_rows)
        .def_prop_ro("elements",&ProductView::elements,nogil())
        .def_prop_ro("full_elements",&ProductView::full_elements,nogil())
        .def_prop_ro("gram_work",&ProductView::gram_work,nogil())
        .def("profitable",&ProductView::profitable,"gram"_a=true,"dispatch"_a=false,nogil())
        .def("expression",&product_expression,nogil());
    module.def("make_product_view",[](const Space& source,const Space& target,const ProductPartition& groups,nb::tuple terms){
        std::vector<ProductTerm> rows;
        for(auto row:terms){auto pair=nb::cast<nb::tuple>(row);std::vector<Expr> parts;for(auto part:pair[1])parts.push_back(as_expression(part));rows.push_back({as_expression(pair[0]),std::move(parts)});}
        return ProductPtr(std::make_shared<ProductView>(ProductView{source,target,groups,std::move(rows)}));
    });
    module.def("product_terms",&product_terms,"expression"_a,"partition"_a=ProductPartition{},nogil());
    module.def("product_align",&align_products,nogil());
    module.def("product_coefficient",&product_coefficient,nogil());
    module.def("product_resident",&resident_products,nogil());
    module.def("product_inner",&inner_products,"context"_a,"left"_a,"right"_a,"same"_a=false,nogil());
    module.def("product_trace",&trace_products,nogil());
    module.def("product_factor_inner",&factor_inner,nogil());
    // Internal diagnostics inspect the same production preparation; they do
    // not choose a representation or inject mathematical rank evidence.
    module.def("outer_contraction_info",[](Context& context,const Expr& expression){
        std::shared_ptr<const OuterContraction> prepared;
        {nb::gil_scoped_release release;ContextTransaction transaction(context,expression);
         checked_outer_inner(context,expression,expression,true);prepared=context.outer_contraction(expression);}
        nb::dict out;out["prepared"]=bool(prepared);
        if(prepared){out["qr"]=bool(prepared->core.storage);out["bytes"]=prepared->bytes();
            out["relative_norm_error"]=prepared->relative_norm_error;out["log_norm"]=prepared->log_norm;}
        return out;
    });
    module.def("frobenius_log_norm",[](Context& context,const Expr& expression,int direction){
        if(direction< -1||direction>1)throw std::invalid_argument("norm allowance direction must be -1, 0 or 1");
        return log_frobenius_norm(context,expression,8u<<20,direction<0?NormBound::lower:
            direction>0?NormBound::upper:NormBound::estimate);
    },"context"_a,"expression"_a,"direction"_a=0,nogil());
    module.def("product_factor_trace",&factor_trace,nogil());
    module.def("product_factor_scalar",&factor_scalar,nogil());
    module.def("product_factor_action",&factor_action,nogil());
    module.def("product_factor_kraus",&factor_kraus,"context"_a,"state"_a,"amplitudes"_a,"keep_pure"_a=false,nogil());
    module.def("product_normalized",&factor_normalized,nogil());
    module.def("product_partial_trace",&factor_partial_trace,nogil());
    module.def("product_imported",&imported_products,nogil());
    module.def("product_scaled",&scaled_products,nogil());
    module.def("product_linear",&linear_products,nogil());
    module.def("product_linear_values",&combine_products,nogil());
    module.def("product_validate",&validate_products,"context"_a,"view"_a,"original"_a,"pure"_a,"positive"_a=false,nogil());
    module.def("product_evolve",[](std::shared_ptr<Context> context,const Expr& state,bool pure,bool positive,const DynamicsPtr& model,
        const std::vector<std::pair<double,double>>& segments,
        double rtol,double atol,double max_step,bool sampled,const std::vector<Index>& silent,UniformCallback uniform,JumpObserver observe,bool normalize){
        EvolutionOptions options;
        options.segments=segments;options.rtol=rtol;options.atol=atol;options.max_step=max_step;
        if(sampled&&segments.size()>1)options.trajectory=std::make_shared<TrajectoryContinuation>();
        if(!segments.empty()){options.start=segments.front().first;options.duration=segments.back().first+segments.back().second-options.start;}
        const auto space=model->space.is_empty()?state->target:model->space;
        const auto bound=bind_dynamics(model,space);
        return try_product_evolution(context,state,pure,positive,space,bound->coherent,bound->collapse,options,sampled,silent,std::move(uniform),std::move(observe),normalize);
    },"context"_a,"state"_a,"pure"_a,"positive"_a,"model"_a,"segments"_a,
       "rtol"_a,"atol"_a,"max_step"_a,"sampled"_a=false,"silent"_a=std::vector<Index>{},
       "uniform"_a.none()=nb::none(),"observe"_a.none()=nb::none(),"normalize"_a=true,nogil());
}
}
