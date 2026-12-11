#include "execution/model_plan.hpp"
#include "execution/density_plan.hpp"
#include "execution/products.hpp"
#include "execution/operations.hpp"
#include "structure/relations.hpp"
#include "runtime/runtime_ops.hpp"
#include "algebra/time.hpp"

#include <algorithm>
#include <cmath>

namespace hb::execution {
using algebra::Expr;
using algebra::Space;
namespace {
struct AccountTrajectorySelection {
    std::shared_ptr<ProductTrajectory> owner;
    std::shared_ptr<Kernel> kernel;
    ~AccountTrajectorySelection(){if(owner)owner->account_kernel(kernel.get());}
};
std::vector<std::pair<double,double>> intervals(const EvolutionOptions& options) {
    if(!options.segments.empty()) return options.segments;
    return options.duration?std::vector<std::pair<double,double>>{{options.start,options.duration}}:
                            std::vector<std::pair<double,double>>{};
}
Options solver(const EvolutionOptions& options,double start,double duration) {
    return {start,duration,options.rtol,options.atol,options.max_step,options.trajectory};
}
bool piecewise(const std::vector<Expr>& h,const std::vector<Expr>& l){
    for(const auto* group:{&h,&l})for(const auto& expr:*group)if(expr->has_piecewise)return true;
    return false;
}
std::vector<std::pair<double,double>> time_intervals(const EvolutionOptions& options,
    const std::vector<Expr>& h,const std::vector<Expr>& l){
    auto roots=h;roots.insert(roots.end(),l.begin(),l.end());
    auto points=algebra::time_breakpoints(roots,options.start,options.duration);
    for(const auto& stage:intervals(options))if(stage.first>options.start&&stage.first-options.start<options.duration)
        points.push_back(stage.first);
    std::sort(points.begin(),points.end());points.erase(std::unique(points.begin(),points.end()),points.end());
    std::vector<std::pair<double,double>> result;auto left=options.start;
    for(auto right:points){result.emplace_back(left,right-left);left=right;}
    if(options.duration)result.emplace_back(left,options.duration-(left-options.start));
    return result;
}
std::vector<Expr> time_branch(const std::vector<Expr>& roots,double start){
    std::vector<Expr> result;result.reserve(roots.size());
    for(const auto& root:roots)result.push_back(algebra::time_branch(root,start));
    return result;
}
double normalization_budget(Context& context,const Space& space,bool single,std::size_t size,const EvolutionOptions& options) {
    const auto epsilon=std::ldexp(1.,single||context.runtime->fp32?-23:-52);
    auto basic=std::max(1e-8,16*epsilon*std::max(1.,algebra::integer_bits(space.dim())/4.));
    return std::min(.05,std::max(basic,32*(options.rtol+std::sqrt(double(size))*options.atol)));
}
std::vector<Index> amplitude_positions(const algebra::CoordinateRelationPtr& relation) {
    std::vector<Index> positions;
    if(relation&&!relation->unknown) for(const auto& ij:relation->entries) {
        if(ij.second) throw std::invalid_argument("ket support has more than one column");
        positions.push_back(ij.first);
    }
    // CoordinateRelation entries are already unique and lexicographically
    // ordered; a ket has only column zero, so their row order is canonical.
    return positions;
}
std::size_t compact_budget(PreparedModel& model) {
    if(model.compact_storage_budget)return *model.compact_storage_budget;
    const auto item=model.full->context->runtime->fp32?8u:16u;
    if(model.components.empty())return *(model.compact_storage_budget=std::numeric_limits<std::size_t>::max());
    long double bytes=model.full->space.numeric_dim()*item;
    for(const auto& component:model.components) {
        for(const auto& group:component.kernel->analysis->groups) for(const auto& term:group) {
            auto entries=structure::sparse_coordinates(term.action,[&](const Expr& expr){return model.full->context->scalar(expr);});
            const auto dimension=component.kernel->space.numeric_dim();
            auto full=static_cast<long double>(dimension)*dimension*item;
            bytes+=entries?std::min(full,2.L*entries->size()*(item+8)+16.L*(dimension+1)):full;
        }
        bytes+=16.L*model.full->space.numeric_dim();
    }
    model.compact_storage_budget=bytes>=std::numeric_limits<std::size_t>::max()?std::numeric_limits<std::size_t>::max():std::size_t(bytes);
    return *model.compact_storage_budget;
}
}
std::pair<std::vector<std::pair<double,double>>,bool> evolution_time_segments(
    const std::vector<Expr>& h,const std::vector<Expr>& l,const EvolutionOptions& options){
    const auto segmented=piecewise(h,l);
    return {segmented?time_intervals(options,h,l):intervals(options),segmented};
}
Expr evolve(std::shared_ptr<Context> context,const Expr& state,bool pure,bool positive,const Space& space,
            const std::vector<Expr>& h,const std::vector<Expr>& l,const EvolutionOptions& options,
            bool sampled,UniformCallback uniform,JumpObserver observe) {
    const bool segmented=piecewise(h,l);
    if(sampled&&!l.empty()&&!options.trajectory&&(segmented||options.segments.size()>1)){
        auto continuing=options;continuing.trajectory=std::make_shared<TrajectoryContinuation>();
        return evolve(context,state,pure,positive,space,h,l,continuing,sampled,std::move(uniform),std::move(observe));
    }
    ContextTransaction transaction(*context,h,l,state);
    if(segmented&&options.duration){
        auto current=state;
        for(const auto& [start,duration]:time_intervals(options,h,l)){
            auto local=options;local.start=start;local.duration=duration;local.segments={{start,duration}};
            current=evolve(context,current,pure,positive,space,time_branch(h,start),time_branch(l,start),
                           local,sampled,uniform,observe);
            if(!sampled&&!l.empty())pure=false;
            positive=!pure;
        }
        return current;
    }
    auto model=prepare_model(context,space,h,l);
    const auto& bound_h=model->full->coherent;const auto& bound_l=model->full->channels;
    // Local Fourier waiting treats the joint ket as multiple columns of the
    // driven factor. Restricting the joint coordinates loses that propagator.
    const bool local_timed=sampled&&!bound_l.empty()&&model->components.size()==1
        &&model->components[0].channel_ids.size()==bound_l.size()
        &&model->components[0].kernel->analysis->timed
        &&NoJumpFlow::fits(model->components[0].kernel->space.numeric_dim(),1);
    // A local waiting algorithm does not require a joint state buffer. Give
    // the exact state representation the same local Kernel first; the guard
    // below still protects that algorithm for genuinely joint inputs.
    if(auto result=try_product_evolution(context,state,pure,positive,space,bound_h,bound_l,options,sampled,{},uniform,observe,true,model)) return result;
    auto stages=intervals(options);auto proof=structure::expression_support(state);
    const bool single=storage_info(state).single_history;
    validate_expression(*context,state,pure,positive);
    auto data=context->resident(state);
    auto& rt=*context->runtime;
    std::lock_guard lock(rt.mutex);
    const bool sample=sampled&&!bound_l.empty();
    const bool density=!pure||(!sampled&&!bound_l.empty());
    if(density&&pure) {data=projector(rt,data);proof=structure::projector_relation(proof,space.numeric_dim());pure=false;}
    auto normalize=[&](Resident value) {
        if(value.rows!=data.rows||value.cols!=data.cols) throw std::runtime_error("backend returned an invalid state shape");
        return normalized(rt,value,pure,normalization_budget(*context,space,single,value.size(),options));
    };
    if(stages.empty()) return context->buffer(data,pure?Space::unit():space,space,true,!pure,single,proof);
    if(pure) {
        // A proved drift may act by local propagators on a non-product ket.
        // Keep its tensor axes when there is no reduced plan reusing that flow.
        const bool factored_wait=sample&&!local_timed&&model->components.empty()&&!model->full->factor_modes().empty();
        std::vector<Index> positions;
        std::shared_ptr<Kernel> compact;
        if(!local_timed&&(!sample||!rt.fp32)){
            auto relations=structure::generator_relations(bound_h,bound_l);
            proof=structure::amplitude_closure(relations,space.numeric_dim(),proof);
            positions=amplitude_positions(proof);
            if(!positions.empty()&&positions.size()<space.numeric_dim())
                compact=model->full->restricted(positions,compact_budget(*model));
            if(factored_wait&&compact&&!compact->waiting(stages.front().second))compact.reset();
        }
        // The transaction and Runtime lock outlive this guard, including an
        // exception. A reused local waiting flow can grow its retained
        // endpoints even when the current state is no longer a product sum.
        AccountTrajectorySelection account{model->full->product_trajectory,compact?compact:model->full};
        if(compact) {
            auto values=gather(rt,data,positions,positions.size());
            for(const auto& stage:stages) {
                auto opts=solver(options,stage.first,stage.second);
                values=sample?compact->sampled_state(values,opts,false,uniform,observe):compact->coherent_state(values,opts);
                data=normalize(retained(rt,values,positions,space.numeric_dim(),1));
                values=gather(rt,data,positions,positions.size());
            }
        } else {
            for(const auto& stage:stages) {
                auto opts=solver(options,stage.first,stage.second);auto values=materialize(rt,data);
                data=normalize(Resident(sample?model->sample(values,opts,false,uniform,observe):model->coherent(values,opts)));
            }
            proof={};
        }
    } else if(sample) {
        for(const auto& stage:stages) data=normalize(Resident(model->sample(materialize(rt,data),solver(options,stage.first,stage.second),true,uniform,observe)));
        proof={};
    } else {
        proof=structure::hermitian_relation(proof);
        auto coordinates=effective_density_coordinates(space,bound_h,bound_l,proof);
        auto plan=prepare_density(model,coordinates);
        for(const auto& stage:stages) {
            auto values=coordinates->pack(rt,data,false);
            auto result=plan->apply(values,solver(options,stage.first,stage.second));
            data=normalize(retained(rt,result,coordinates->selection,space.numeric_dim(),space.numeric_dim(),
                                    !plan->retains_coordinates()));
        }
        proof=coordinates->support();
    }
    return context->buffer(data,pure?Space::unit():space,space,true,!pure,single,proof);
}
Expr evolve_linear(std::shared_ptr<Context> context,const Expr& state,const Space& space,
            const std::vector<Expr>& h,const std::vector<Expr>& l,const EvolutionOptions& options,const std::vector<Index>& silent) {
    const auto stages=intervals(options);
    if(stages.empty()) return context->transfer(state);
    ContextTransaction transaction(*context,h,l,state);
    if(piecewise(h,l)){
        auto current=state;
        for(const auto& [start,duration]:time_intervals(options,h,l)){
            auto local=options;local.start=start;local.duration=duration;local.segments={{start,duration}};
            current=evolve_linear(context,current,space,time_branch(h,start),time_branch(l,start),local,silent);
        }
        return current;
    }
    auto model=prepare_model(context,space,h,l);
    if(auto result=try_product_evolution(context,state,false,false,space,model->full->coherent,model->full->channels,options,false,silent,{},{},false,model)) return result;
    auto proof=structure::expression_support(state);
    auto coordinates=effective_density_coordinates(space,model->full->coherent,model->full->channels,proof,silent);
    auto plan=prepare_density(model,coordinates,silent);
    auto data=context->resident(state);auto& rt=*context->runtime;std::lock_guard lock(rt.mutex);
    auto values=coordinates->pack(rt,data,false);
    for(const auto& stage:stages) values=plan->apply(values,solver(options,stage.first,stage.second));
    data=retained(rt,values,coordinates->selection,space.numeric_dim(),space.numeric_dim(),
                  !plan->retains_coordinates());
    return context->buffer(data,space,space,false,false,storage_info(state).single_history,coordinates->support());
}
Array evolve_columns(std::shared_ptr<Context> context,const Array& columns,const Space& space,
    const std::vector<Expr>& h,const std::vector<Expr>& l,const EvolutionOptions& options,const std::vector<Index>& silent){
    ContextTransaction transaction(*context,h,l);
    auto values=columns;
    const bool segmented=piecewise(h,l);
    if(!segmented){
        auto model=prepare_model(context,space,h,l);
        auto plan=prepare_density(model,density_coordinates(space),silent);
        for(const auto& [start,duration]:intervals(options)){
            const auto local=solver(options,start,duration);
            values=values.storage?plan->apply(values,local):plan->matrix(local);
        }
        return values;
    }
    for(const auto& [start,duration]:time_intervals(options,h,l)){
        auto model=prepare_model(context,space,time_branch(h,start),time_branch(l,start));
        auto plan=prepare_density(model,density_coordinates(space),silent);
        const auto local=solver(options,start,duration);
        values=values.storage?plan->apply(values,local):plan->matrix(local);
    }
    return values;
}
} // namespace hb::execution
