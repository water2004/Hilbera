#include "execution/operations.hpp"
#include "execution/products.hpp"
#include "execution/contractions.hpp"
#include "structure/relations.hpp"
#include "structure/properties.hpp"
#include "operators/measurement.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

namespace hb::execution {
using namespace algebra;

struct OperationCache {
    // Kinds distinguish full state validation from the narrower obligation
    // that each declared input of a joint density is physical.
    struct Validation { std::weak_ptr<const Expression> expression; std::uint64_t id; unsigned kind; };
    struct InstrumentPlan {
        std::weak_ptr<const Instrument> instrument;
        Space source;
        std::weak_ptr<const Instrument> placed;
        bool single_history;
    };
    std::deque<Validation> validated;
    std::deque<InstrumentPlan> instruments;
};

namespace {
OperationCache& cache(Context& context) {
    if(!context.operations)context.operations=std::make_shared<OperationCache>();
    return *context.operations;
}
bool changed_precision(const Context& context,const Expr& expression) {
    for(const auto& owner:storage_info(expression).owners)
        if(owner->runtime->fp32!=context.runtime->fp32)return true;
    return false;
}
void remember_validation(Context& context,const Expr& expression,unsigned kind) {
    if(expression->has_callback || expression->timed)return;
    auto& entries=cache(context).validated;
    entries.erase(std::remove_if(entries.begin(),entries.end(),[](const auto& item) {
        return item.expression.expired();
    }),entries.end());
    entries.push_back({expression,expression->id,kind});
    while(entries.size()>128)entries.pop_front();
}
bool remembered_validation(Context& context,const Expr& expression,unsigned kind) {
    if(expression->has_callback || expression->timed)return false;
    for(const auto& item:cache(context).validated)
        if(item.kind==kind && item.id==expression->id && item.expression.lock()==expression)return true;
    return false;
}
double sum_weights(const std::vector<double>& values) {
    // Accumulate only host scalar reductions; resident arrays stay on Runtime.
    long double result=0;
    for(const auto value:values)result+=value;
    return static_cast<double>(result);
}
bool valid_weight(Complex value,double tolerance,bool pure) {
    return std::isfinite(std::abs(value)) && std::abs(value.imag())<=tolerance &&
           value.real()>=(pure ? 0. : -tolerance);
}
std::vector<Expr> instrument_dependencies(const InstrumentPtr& instrument,const Expr& state = {}) {
    std::vector<Expr> result;
    if(state)result.push_back(state);
    for(const auto& group:instrument->groups)result.insert(result.end(),group.begin(),group.end());
    return result;
}

struct PreparedInstrument { InstrumentPtr placed; bool single_history; };
PreparedInstrument prepare_instrument(Context& context,const InstrumentPtr& instrument,const Space& source) {
    auto& entries=cache(context).instruments;
    entries.erase(std::remove_if(entries.begin(),entries.end(),[](const auto& item) {
        return item.instrument.expired() || item.placed.expired();
    }),entries.end());
    for(const auto& entry:entries)
        if(entry.source==source && entry.instrument.lock()==instrument)
            if(auto placed=entry.placed.lock())return {placed,entry.single_history};

    auto placed=bind_instrument(instrument,source);
    auto selected=placed;
    // Completeness can be verified in the actual local domain only when the
    // complete common spectator exhausts both ambient endpoint spaces.
    if(!instrument->source.is_empty() && instrument->source!=source) {
        try {
            const auto occurrence=map_occurrence(instrument->source,instrument->target,source,placed->target);
            const auto input=section_layout(source,occurrence.source);
            const auto output=section_layout(placed->target,occurrence.destination);
            if(input.support==source && output.support==placed->target)selected=instrument;
        } catch(const AlgebraError&) {}
    }
    const auto info=instrument_storage_info(instrument);
    const auto tolerance=operation_tolerance(context,selected->source,info.single_history);
    std::vector<std::vector<OperatorAction>> groups;
    bool dynamic=false;
    for(const auto& group:selected->groups) {
        std::vector<OperatorAction> actions;
        for(const auto& term:group) {
            dynamic=dynamic || term->has_callback || term->timed;
            actions.push_back(context.action(term));
        }
        groups.push_back(std::move(actions));
    }
    // This existing verifier works in bounded column batches, including sparse
    // actions, and never materializes a superoperator or inspects device data.
    Measurement verified(context.runtime,std::move(groups),tolerance);
    if(!dynamic) {
        entries.push_back({instrument,source,placed,info.single_history});
        while(entries.size()>32)entries.pop_front();
    }
    return {std::move(placed),info.single_history};
}

struct Branch {
    double probability=0;
    std::vector<Expr> outputs;
};
struct Branches {
    InstrumentPtr instrument;
    std::vector<Branch> branches;
    bool pure,single_history;
    double tolerance;
};
Branches probabilities(Context& context,const Expr& state,const InstrumentPtr& instrument,
                        bool pure,bool positive) {
    validate_expression(context,state,pure,positive);
    const auto prepared=prepare_instrument(context,instrument,state->target);
    const bool single=prepared.single_history || storage_info(state).single_history;
    const double tolerance=operation_tolerance(context,state->target,single);
    Branches result{prepared.placed,{},pure,single,tolerance};
    std::optional<Resident> input;
    auto resident_input=[&]() -> const Resident& {
        if(!input)input=context.resident(state);
        return *input;
    };
    for(const auto& group:prepared.placed->groups) {
        Branch branch;
        if(pure) {
            std::vector<double> weights;
            for(const auto& amplitude:group) {
                auto output=factor_action(context,amplitude,state);
                Complex weight;
                if(output) {
                    auto factored=factor_inner(context,output,output);
                    if(factored)weight=*factored;
                    else {
                        const auto values=context.resident(output);
                        weight=inner(*context.runtime,values,values);
                    }
                } else {
                    const auto values=context.apply_left(amplitude,resident_input());
                    weight=inner(*context.runtime,values,values);
                    const auto acted=make_expression("compose",{amplitude,state},state->source,amplitude->target);
                    output=context.buffer(values,Space::unit(),prepared.placed->target,false,false,single,
                        values.compact() ? CoordinateRelationPtr{} : structure::expression_support(acted));
                }
                if(!valid_weight(weight,tolerance,true))throw std::invalid_argument("invalid measurement probability");
                weights.push_back(weight.real());
                branch.outputs.push_back(std::move(output));
            }
            branch.probability=sum_weights(weights);
        } else {
            auto output=factor_kraus(context,state,group);
            Complex weight;
            if(output) {
                auto factored=factor_trace(context,output);
                weight=factored ? *factored : trace(*context.runtime,context.resident(output));
            } else {
                const auto values=context.kraus(group,resident_input());
                weight=trace(*context.runtime,values);
                output=context.buffer(values,prepared.placed->target,prepared.placed->target,false,false,single,
                    values.compact() ? CoordinateRelationPtr{} : structure::kraus_relation(group,structure::expression_support(state)));
            }
            if(!valid_weight(weight,tolerance,false))throw std::invalid_argument("invalid measurement probability");
            branch.probability=std::max(0.,weight.real());
            branch.outputs.push_back(std::move(output));
        }
        result.branches.push_back(std::move(branch));
    }
    std::vector<double> weights;
    for(const auto& branch:result.branches)weights.push_back(branch.probability);
    if(std::abs(sum_weights(weights)-1)>tolerance)
        throw std::invalid_argument("measurement probabilities do not sum to one");
    return result;
}

Expr normalized_branch(Context& context,const Expr& expression,double probability,
                       bool pure,bool normalized,bool single) {
    if(auto result=factor_normalized(context,expression,probability,pure))return result;
    auto values=context.resident(expression);
    const double denominator=pure ? std::sqrt(probability) : probability;
    const double maximum=context.runtime->fp32 ? std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
    // Divide in two representable stages before constructing a coarse density.
    // Its unnormalized projector may otherwise underflow even though its Born
    // probability and normalized conditional state are both representable.
    if(denominator<1/maximum) {
        const double step=1/std::sqrt(denominator);
        values=scaled(*context.runtime,scaled(*context.runtime,values,step),step);
    } else values=scaled(*context.runtime,values,1/denominator);
    return context.buffer(values,expression->source,expression->target,normalized,!pure,single,
                           values.compact() ? CoordinateRelationPtr{} : structure::expression_support(expression));
}

OperationValue condition(Context& context,const Branches& prepared,const Branch& branch) {
    if(!branch.probability)return {};
    const auto target=prepared.instrument->target;
    if(target.is_unit())return {literal(1.),false,true,true};
    std::vector<Expr> outputs;
    const auto factored=factor_normalized_branches(context,branch.outputs,branch.probability,prepared.pure);
    for(std::size_t i=0;i<branch.outputs.size();++i)
        outputs.push_back(factored[i] ? factored[i] : normalized_branch(context,branch.outputs[i],branch.probability,prepared.pure,
                                            !prepared.pure || branch.outputs.size()==1,prepared.single_history));
    if(prepared.pure && outputs.size()==1) {
        remember_validation(context,outputs[0],true);
        return {outputs[0],true,false,true};
    }
    if(prepared.pure) {
        Expr projected;
        for(const auto& output:outputs) {
            const auto term=make_expression("compose",{output,adjoint_expression(output)},target,target);
            projected=projected ? make_expression("add",{projected,term},target,target) : term;
        }
        if(auto view=product_terms(projected);view && view->groups.size()>1 &&
                (view->terms.size()==1 || view->profitable(false)))
            projected=resident_products(context,*view);
        else if(auto outer=structure::outer_products(projected);outer&&outer->profitable())
            projected=resident_outer(context,*outer);
        else projected=context.buffer(context.resident(projected),target,target,true,true,prepared.single_history,
                                      structure::expression_support(projected));
        remember_validation(context,projected,false);
        return {projected,false,true,true};
    }
    auto result=outputs[0];
    const double tolerance=operation_tolerance(context,target,prepared.single_history);
    bool valid=false;
    if(auto view=product_terms(result);view && (view->terms.size()==1 || view->profitable(false)))
        valid=validate_products(context,*view,result,false,false);
    if(!valid&&established(structure::expression_properties(result).positive))
        if(auto checked=checked_outer_trace(context,result)) {
            valid=checked->reliable&&std::abs(checked->value-Complex{1})+checked->error<=tolerance;
            if(!valid&&result->target.dim()*result->source.dim()*(context.runtime->fp32?8:16)>8u*1024*1024)
                throw std::length_error("outer-product trace is numerically unresolved within the materialization budget");
        }
    if(!valid) {
        try {
            const auto values=context.resident(result);
            if(values.compact())validate_conditioned(*context.runtime,values,tolerance);
            else validate_conditional_density(*context.runtime,values.values,tolerance);
        }
        catch(const std::invalid_argument& error) {
            if(std::string(error.what()).find("positive semidefinite")!=std::string::npos)
                throw std::invalid_argument("conditional density must be positive semidefinite");
            throw;
        }
    }
    remember_validation(context,result,false);
    return {std::move(result),false,true,true};
}
} // namespace

double operation_tolerance(const Context& context,const Space& space,bool single) {
    const double epsilon=std::ldexp(1.,context.runtime->fp32 || single ? -23 : -52);
    return std::max(1e-8,16*epsilon*std::max(1.,integer_bits(space.dim())/4.));
}
bool validated_buffer(const Context& context,const Expr& expression) {
    const auto leaf=std::dynamic_pointer_cast<const ResidentLeaf>(expression->leaf);
    return leaf && leaf->normalized && leaf->context->runtime->fp32==context.runtime->fp32;
}
bool known_valid_state(Context& context,const Expr& expression,bool pure) {
    std::lock_guard lock(context.runtime->mutex);
    return validated_buffer(context,expression) || remembered_validation(context,expression,pure);
}
void remember_valid_state(Context& context,const Expr& expression,bool pure) {
    std::lock_guard lock(context.runtime->mutex);
    remember_validation(context,expression,pure);
}
bool known_valid_density_factors(Context& context,const Expr& expression) {
    std::lock_guard lock(context.runtime->mutex);
    return remembered_validation(context,expression,2);
}
void remember_valid_density_factors(Context& context,const Expr& expression) {
    std::lock_guard lock(context.runtime->mutex);
    remember_validation(context,expression,2);
}
void validate_expression(Context& context,const Expr& original,bool pure,bool positive) {
    const auto expression=resolve_ambient(original);
    if(pure ? !expression->source.is_unit() : expression->source!=expression->target)
        throw std::invalid_argument(pure ? "expected a ket state" : "expected a square density state");
    ContextTransaction lock(context,expression);
    if(validated_buffer(context,expression) || remembered_validation(context,expression,pure))return;
    if(!pure)validate_density_factors(context,expression);
    if(auto view=product_terms(expression);view && (view->terms.size()==1 || view->profitable(pure))) {
        if(validate_products(context,*view,expression,pure,positive)) {
            remember_validation(context,expression,pure);return;
        }
    }
    if(!pure) {
        const auto properties=structure::expression_properties(expression);
        const bool proven_positive=properties.positive==PropertyEvidence::proved ||
            (established(properties.positive)&&!changed_precision(context,expression));
        if(proven_positive)if(auto checked=checked_outer_trace(context,expression)) {
            const auto tolerance=operation_tolerance(context,expression->target,storage_info(expression).single_history);
            if(checked->reliable&&std::abs(checked->value-Complex{1})+checked->error<=tolerance){
                remember_validation(context,expression,false);return;
            }
            if(expression->target.dim()*expression->source.dim()*(context.runtime->fp32?8:16)>8u*1024*1024)
                throw std::length_error("outer-product trace is numerically unresolved within the materialization budget");
        }
    }
    const auto values=context.resident(expression);
    const auto single=storage_info(expression).single_history;
    validate(*context.runtime,values,pure,!pure && (!positive || changed_precision(context,expression)),
             operation_tolerance(context,expression->target,single));
    remember_validation(context,expression,pure);
}
Resident state_resident(Context& context,const Expr& expression,bool pure,bool positive) {
    validate_expression(context,expression,pure,positive);
    return context.resident(expression);
}
DensityDiagnostics density_diagnostics(Context& context,const Expr& expression) {
    const auto resolved=resolve_ambient(expression);
    if(resolved->source!=resolved->target)throw AlgebraError("density diagnostics requires an endomorphism");
    ContextTransaction lock(context,resolved);
    auto& runtime=*context.runtime;
    const auto value=context.dense(resolved),dual=runtime_ops::transform(runtime,value,true,true);
    const auto defect=runtime_ops::combination(runtime,{value,dual},{1.,-1.});
    const auto hermitian=runtime_ops::combination(runtime,{value,dual},{.5,.5});
    return {runtime.trace(value),runtime.max_abs(defect),runtime.lowest_eigenvalue(hermitian)};
}
Complex trace_expression(Context& context,const Expr& expression,const Space& space) {
    const auto resolved=space.is_empty() ? resolve_ambient(expression) : place_square(expression,space);
    if(resolved->source!=resolved->target)throw AlgebraError("trace requires an endomorphism");
    ContextTransaction lock(context,resolved);
    if(auto value=factor_trace(context,resolved))return *value;
    return trace(*context.runtime,context.resident(resolved));
}
Complex expectation_expression(Context& context,const Expr& state,const Expr& operation,bool pure,bool positive) {
    const auto resolved=resolve_ambient(state),placed=place_square(operation,resolved->target);
    ContextTransaction lock(context,std::vector<Expr>{resolved,placed});
    validate_expression(context,resolved,pure,positive);
    if(auto acted=factor_action(context,placed,resolved)) {
        auto value=pure ? factor_inner(context,resolved,acted) : factor_trace(context,acted);
        if(value)return *value;
    }
    const auto value=context.resident(resolved),acted=context.apply_left(placed,value);
    return pure ? inner(*context.runtime,value,acted) : trace(*context.runtime,acted);
}
OperationValue partial_trace_expression(Context& context,const Expr& original,const Space& discarded,
                                       bool pure,bool density,bool positive) {
    const auto expression=resolve_ambient(original);
    if(!pure && expression->source!=expression->target)
        throw AlgebraError("partial_trace requires a square operator on the joint space");
    const auto space=expression->target,kept=tensor_quotient(space,discarded);
    if(kept.is_empty())throw AlgebraError("discarded space must be a complete common tensor factor of the input");
    ContextTransaction lock(context,expression);
    if(density)validate_density_factors(context,expression);
    const bool normalized=validated_buffer(context,expression);
    positive=pure || (density && (normalized || (positive && !changed_precision(context,expression))));
    if(auto result=factor_partial_trace(context,expression,discarded,pure)) {
        if(pure || density) {
            MathematicalProperties properties;properties.density=true;
            properties.positive=properties.hermitian=positive ? PropertyEvidence::validated : PropertyEvidence::declared;
            if(!changed_precision(context,expression)) {
                const auto original=structure::expression_properties(expression);
                properties.positive=std::max(properties.positive,pure ? PropertyEvidence::proved : original.positive);
                properties.hermitian=properties.positive;properties.normalized=original.normalized;
            }
            result=with_properties(result,properties);
        }
        return {result,false,positive,normalized};
    }
    const auto value=context.resident(expression);
    const auto reduced=context.partial_trace(value,space,kept,discarded,pure);
    const auto result=context.buffer(reduced,kept,kept,normalized,positive,storage_info(expression).single_history,
        reduced.compact() ? CoordinateRelationPtr{} : structure::traced_relation(expression,kept,discarded,pure));
    return {result,false,positive,normalized};
}
StorageInfo instrument_storage_info(const InstrumentPtr& instrument) {
    return storage_info(instrument_dependencies(instrument));
}
std::vector<MeasurementOutcome> measurement_outcomes(Context& context,const Expr& state,
    const InstrumentPtr& instrument,bool pure,bool positive) {
    ContextTransaction lock(context,instrument_dependencies(instrument,state));
    const auto prepared=probabilities(context,resolve_ambient(state),instrument,pure,positive);
    std::vector<MeasurementOutcome> result;
    for(const auto& branch:prepared.branches)result.push_back({branch.probability,condition(context,prepared,branch)});
    return result;
}
std::pair<std::size_t,OperationValue> measure(Context& context,const Expr& state,
    const InstrumentPtr& instrument,bool pure,bool positive,UniformCallback uniform) {
    ContextTransaction lock(context,instrument_dependencies(instrument,state));
    const auto prepared=probabilities(context,resolve_ambient(state),instrument,pure,positive);
    std::vector<double> weights;
    for(const auto& branch:prepared.branches)weights.push_back(branch.probability);
    const auto index=sample_outcome(*context.runtime,weights,uniform ? uniform() : -1,prepared.tolerance);
    return {index,condition(context,prepared,prepared.branches.at(index))};
}

} // namespace hb::execution
