#include "execution/model_plan.hpp"
#include "algebra/placement.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <unordered_map>

namespace hb::execution {
using algebra::Expr;
using algebra::Space;
using structure::SparseEntries;
using structure::SparseModes;
namespace {
constexpr double tau=6.283185307179586476925286766559;
std::vector<structure::Index> unsigned_indices(const std::vector<Index>& values) {
    return {values.begin(),values.end()};
}
std::vector<std::pair<double,Array>> upload_modes(Context& context,const SparseModes& modes,std::size_t n) {
    std::vector<std::pair<double,Array>> result;
    for(const auto& mode:modes) {
        std::vector<Complex> entries(checked_area(n,n));
        for(const auto& e:mode.second) entries[e.first.first+n*e.first.second]=e.second;
        result.emplace_back(mode.first.real64(),context.runtime->upload(n,n,entries.data()));
    }
    return result;
}
double mode_period(const SparseModes& modes) {
    std::vector<algebra::Rational> frequencies;for(const auto& p:modes) frequencies.push_back(p.first);
    return structure::fundamental_period(frequencies);
}
SparseEntries select_entries(const SparseEntries& entries,const std::vector<Index>& positions,bool invariant) {
    std::unordered_map<structure::Index,structure::Index> lookup;
    for(std::size_t i=0;i<positions.size();++i) lookup.emplace(positions[i],i);
    SparseEntries output;
    for(const auto& entry:entries) {
        auto column=lookup.find(entry.first.second);if(column==lookup.end()) continue;
        auto row=lookup.find(entry.first.first);
        if(row==lookup.end()) {
            if(invariant&&entry.second!=Complex{}) throw std::invalid_argument("selected amplitude coordinates are not invariant");
        } else output[{row->second,column->second}]=entry.second;
    }
    return output;
}
}
Kernel::Kernel(std::shared_ptr<Context> context,Space space,std::vector<Expr> coherent,
               std::vector<Expr> channels,std::optional<std::vector<Index>> positions,
               std::shared_ptr<structure::LindbladAnalysis> analysis)
    :context(std::move(context)),space(std::move(space)),coherent(std::move(coherent)),channels(std::move(channels)),
     analysis(analysis?std::move(analysis):std::make_shared<structure::LindbladAnalysis>(this->space,this->coherent,this->channels)),
     positions(std::move(positions)) {}
bool Kernel::verified_hamiltonian() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    if(!verified_) verified_=analysis->verified_hamiltonian(runtime_ops::storage_epsilon(*context->runtime),[&](const Expr& e){return context->scalar(e);});
    return *verified_;
}
std::shared_ptr<Generator> Kernel::core(bool prepare_drift) {
    ContextTransaction lock(*context.lock(),coherent,channels);
    if(core_) return core_;
    std::vector<Expr> coefficients;
    for(const auto& group:analysis->groups) for(const auto& term:group) coefficients.push_back(term.coefficient);
    auto count=coefficients.size();
    for(std::size_t i=0;i<count;++i) coefficients.push_back(algebra::adjoint_expression(coefficients[i]));
    auto code=compile_scalars(*context.lock(),coefficients);
    std::vector<std::vector<OperatorTerm>> groups;
    std::size_t index=0;
    for(const auto& group:analysis->groups) {
        std::vector<OperatorTerm> terms;
        for(const auto& term:group) {
            auto prepared=positions?restricted_actions_.at(term.action->id):context->action(term.action);
            terms.emplace_back(std::move(prepared),code.roots[index],code.roots[index+count]);++index;
        }
        groups.push_back(std::move(terms));
    }
    // A proved zero Hamiltonian still has the model's full numerical shape.
    // The low-level generator infers its dimension from prepared actions.
    if(groups.empty())groups.emplace_back();
    if(groups.front().empty()) {
        auto zero=static_cast<Index>(code.instructions.size());
        code.instructions.push_back({Op::constant,0,0,0.,0.});
        auto n=positions?positions->size():space.numeric_dim();
        groups.front().emplace_back(OperatorAction::zero(n,n),zero,zero);
    }
    // A supplied exact local waiting flow already performs the full drift.
    // Its fallback generator only needs Hamiltonian and ordered amplitudes;
    // preparing a second joint loss action would be unused work.
    auto drift=prepare_drift?static_drift():std::optional<OperatorAction>{};
    auto candidate=std::make_shared<Generator>(context->runtime,std::move(code.instructions),std::move(groups),
                         std::move(code.callbacks),verified_hamiltonian(),std::move(drift));
    core_=candidate;return candidate;
}
std::shared_ptr<Kernel> Kernel::restricted(const std::vector<Index>& selected,std::size_t byte_budget) {
    if(selected.empty()||selected.size()>=space.numeric_dim()) return {};
    ContextTransaction lock(*context.lock(),coherent,channels);
    auto result=std::make_shared<Kernel>(context,space,coherent,channels,selected,analysis);
    const auto verified=verified_hamiltonian();
    std::unordered_map<Index,std::size_t> lookup;
    for(std::size_t i=0;i<selected.size();++i) {
        if(selected[i]<0||std::size_t(selected[i])>=space.numeric_dim()||!lookup.emplace(selected[i],i).second)
            throw std::invalid_argument("invalid restricted amplitude coordinates");
    }
    std::size_t bytes=selected.size()*((context->runtime->fp32?8:16)+8);
    for(std::size_t k=0;k<analysis->groups.size();++k) for(const auto& term:analysis->groups[k]) {
        if(result->restricted_actions_.count(term.action->id)) continue;
        auto entries=structure::sparse_coordinates(term.action,[&](const Expr& e){return context->scalar(e);});
        if(!entries) return {};
        if(!verified&&k==0) for(const auto& e:*entries)
            if(e.second!=Complex{} && (!lookup.count(e.first.first)||!lookup.count(e.first.second))) return {};
        // Verify the boolean relation before using rounded numerical entries.
        auto relation=structure::expression_support(term.action);
        if(!relation||relation->unknown) return {};
        for(const auto& e:relation->entries) if(lookup.count(e.second)&&!lookup.count(e.first)) return {};
        auto reduced=select_entries(*entries,selected,true);
        bytes+=2*reduced.size()*((context->runtime->fp32?8:16)+8)+16*(selected.size()+1);
        if(bytes>=byte_budget) return {};
        result->restricted_actions_.emplace(term.action->id,sparse_action(*context->runtime,selected.size(),selected.size(),reduced));
    }
    result->verified_=verified;return result;
}
const std::vector<structure::FactorModes>& Kernel::factor_modes() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    if(factors_ready_) return factors_;
    factors_ready_=true;
    if(positions || context->runtime->fp32 || algebra::factors(space).size()<2) return factors_;
    auto proved=analysis->factor_modes();
    if(!proved) return factors_;
    for(const auto& factor:*proved) if(!NoJumpFlow::fits(factor.space.numeric_dim(),factor.modes.size())) return factors_;
    factors_=std::move(*proved);return factors_;
}
std::vector<std::pair<std::vector<std::size_t>,std::shared_ptr<Kernel>>> Kernel::callback_factors() {
    std::vector<std::pair<std::vector<std::size_t>,std::shared_ptr<Kernel>>> result;
    if(positions||context->runtime->fp32||!analysis->timed||!factor_modes().empty()) return result;
    auto parts=structure::independent_terms(space,coherent,channels);
    for(const auto& part:parts) {
        auto kernel=prepare_kernel(context,part.space,part.coherent,part.channels);
        if(!kernel->verified_hamiltonian()) return {};
        result.emplace_back(part.axes,std::move(kernel));
    }
    return result;
}
std::optional<OperatorAction> Kernel::static_drift() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    if(drift_ready_) return drift_;
    drift_ready_=true;
    const auto& factors=factor_modes();
    if(!factors.empty()) {
        bool constant=true;
        for(const auto& factor:factors) for(const auto& mode:factor.modes) constant&=mode.first==algebra::Rational{};
        if(constant) {
            for(const auto& factor:factors) {
                auto geometry=tensor_geometry(space,factor.space);
                auto entries=factor.modes.find(algebra::Rational{});
                auto local=sparse_action(*context->runtime,geometry.active,geometry.active,
                                        entries==factor.modes.end()?SparseEntries{}:entries->second,true);
                auto lifted=OperatorAction(std::move(local),geometry.spectators,
                      context->runtime->indices(geometry.gather),context->runtime->indices(geometry.restore));
                drift_=drift_?OperatorAction::add(*drift_,lifted):lifted;
            }
            return drift_;
        }
    }
    // A strict Fourier proof decides whether the drift is constant. Numeric
    // mode cancellation cannot erase a real frequency or underflowed loss.
    auto exact=analysis->exact_drift_terms();
    if(!exact) return {};
    for(const auto& mode:*exact) if(mode.first!=algebra::Rational{}) return {};
    auto modes=analysis->sparse_modes([&](const Expr& e){return context->scalar(e);});
    if(!modes || modes->empty()) return {};
    SparseEntries entries;
    auto found=(*modes)[0].find(algebra::Rational{});
    if(found!=(*modes)[0].end()) entries=found->second;
    auto n=space.numeric_dim();
    if(positions) {entries=select_entries(entries,*positions,true);n=positions->size();}
    drift_=sparse_action(*context->runtime,n,n,entries,true);return drift_;
}
double Kernel::waiting_frequency() {
    // The guard is mathematical. It must neither build a numerical drift nor
    // use a rounded sparse cancellation to certify a constant one.
    auto exact=analysis->exact_drift_terms();
    if(exact) {double bound=0.;for(const auto& mode:*exact) bound=std::max(bound,std::abs(mode.first.real64()));return bound;}
    return analysis->max_frequency([&](const Expr& e){return context->scalar(e);});
}
std::shared_ptr<NoJumpFlow> Kernel::waiting(double duration,bool mixed) {
    ContextTransaction lock(*context.lock(),coherent,channels);
    auto drift=static_drift();
    if(drift && drift->diagonal_rates()) return {};
    if(positions) return {};
    if(wait_ready_) return wait_;
    auto& rt=*context->runtime;
    std::vector<NoJumpFlow::LocalFlow> flows;
    for(const auto& factor:factor_modes()) {
        auto geometry=tensor_geometry(space,factor.space);
        auto local=std::make_shared<NoJumpFlow>(context->runtime,upload_modes(*context.lock(),factor.modes,geometry.active),mode_period(factor.modes));
        flows.emplace_back(local,rt.indices(geometry.gather),rt.indices(geometry.restore));
    }
    if(flows.empty()) for(const auto& factor:callback_factors()) {
        auto geometry=tensor_geometry(space,factor.second->space);
        auto local=std::make_shared<NoJumpFlow>(context->runtime,geometry.active,factor.second->core());
        flows.emplace_back(local,rt.indices(geometry.gather),rt.indices(geometry.restore));
    }
    if(!flows.empty()) {
        wait_=std::make_shared<NoJumpFlow>(context->runtime,space.numeric_dim(),std::move(flows));wait_ready_=true;return wait_;
    }
    const auto n=space.numeric_dim();
    if(!NoJumpFlow::fits(n,1)||(!analysis->timed&&rt.fp32)) return {};
    auto modes=analysis->sparse_modes([&](const Expr& e){return context->scalar(e);});
    if(!modes||modes->empty()||!NoJumpFlow::fits(n,(*modes)[0].size())) return {};
    if(analysis->timed) {
        std::size_t rhs_terms=(*modes)[1].size(),products=0;
        for(std::size_t i=2;i<modes->size();++i) {rhs_terms+=2*(*modes)[i].size();products+=(*modes)[i].size()*(*modes)[i].size();}
        auto steps=std::max(1.,duration*analysis->max_frequency()/(tau/8));
        if(6*steps*(mixed?n:1)*std::max(std::size_t{1},rhs_terms)<n*products) return {};
    }
    wait_=std::make_shared<NoJumpFlow>(context->runtime,upload_modes(*context.lock(),(*modes)[0],n),mode_period((*modes)[0]));
    wait_ready_=true;return wait_;
}
Options Kernel::options(const Options& requested,bool waiting) {
    auto out=requested;
    if(context->runtime->fp32 && out.rtol<8*runtime_ops::storage_epsilon(*context->runtime))
        throw std::invalid_argument("rtol below the fp32 resolution; choose fp64 for this tolerance");
    if(analysis->timed&&out.duration && !(std::nextafter(out.start,out.start+out.duration)<std::nextafter(out.start+out.duration,out.start)))
        throw std::invalid_argument("no representable interior time for time-dependent evolution; change the time origin");
    auto frequency=waiting?waiting_frequency():analysis->max_frequency([&](const Expr& e){return context->scalar(e);});
    if(frequency>0) out.max_step=std::min(out.max_step,(tau/8)/frequency);
    return out;
}
Array Kernel::coherent_state(const Array& state,const Options& requested) {return core()->coherent(state,options(requested));}
Array Kernel::sampled_state(const Array& state,const Options& requested,bool mixed,UniformCallback uniform,JumpObserver observe) {
    auto flow=waiting(requested.duration,mixed);
    auto opts=flow?requested:options(requested,true);
    return core()->once(state,opts,mixed,std::move(uniform),flow.get(),std::move(observe));
}
PreparedModel::PreparedModel(std::shared_ptr<Context> context,const Space& space,const std::vector<Expr>& h,const std::vector<Expr>& l) {
    std::vector<Expr> coherent,channels;
    for(const auto& x:h) coherent.push_back(algebra::place_square(x,space));
    for(const auto& x:l) channels.push_back(algebra::place_amplitude(x,space));
    full=std::make_shared<Kernel>(context,space,coherent,channels);
    auto parts=structure::independent_terms(space,coherent,channels);
    bool valid=true;
    for(const auto& part:parts) {
        auto kernel=std::make_shared<Kernel>(context,part.space,part.coherent,part.channels);
        try {valid&=kernel->verified_hamiltonian();} catch(const std::invalid_argument&) {valid=false;}
        components.push_back({part.axes,std::move(kernel),part.channel_ids});
    }
    if(!valid) components.clear();
    if(components.empty()) {
        auto local=structure::local_terms(space,coherent,channels);
        if(local) {
            std::vector<std::size_t> ids(channels.size());std::iota(ids.begin(),ids.end(),0);
            components.push_back({local->axes,std::make_shared<Kernel>(context,local->space,local->coherent,local->channels),std::move(ids)});
        }
    }
}
Array PreparedModel::coherent(const Array& state,const Options& options) {
    if(components.empty()) return full->coherent_state(state,options);
    auto& rt=*full->context->runtime;std::lock_guard lock(rt.mutex);auto value=state;
    for(const auto& component:components) {
        auto geometry=tensor_geometry(full->space,component.kernel->space);
        auto input=runtime_ops::gather(rt,value,rt.indices(geometry.gather),geometry.active,geometry.spectators);
        auto end=component.kernel->coherent_state(input,options);
        value=runtime_ops::gather(rt,end,rt.indices(geometry.restore),state.rows,state.cols);
    }
    return value;
}
Array PreparedModel::sample(const Array& value,const Options& options,bool mixed,UniformCallback uniform,JumpObserver observe) {
    // An independently factored generator never permits independent sampling.
    if(mixed||components.size()!=1||components[0].channel_ids.size()!=full->channels.size())
        return full->sampled_state(value,options,mixed,std::move(uniform),std::move(observe));
    const auto& kernel=components[0].kernel;
    auto& rt=*full->context->runtime;std::lock_guard lock(rt.mutex);
    auto geometry=tensor_geometry(full->space,kernel->space);
    auto input=runtime_ops::gather(rt,value,rt.indices(geometry.gather),geometry.active,geometry.spectators);
    auto result=kernel->sampled_state(input,options,false,std::move(uniform),std::move(observe));
    return runtime_ops::gather(rt,result,rt.indices(geometry.restore),value.rows,value.cols);
}
struct PlanCache {
    struct Entry {Space space;std::vector<std::uint64_t> h,l,bound_h,bound_l;std::shared_ptr<PreparedModel> prepared;};
    std::deque<Entry> models;
};
std::shared_ptr<PreparedModel> prepare_model(std::shared_ptr<Context> context,const Space& space,const std::vector<Expr>& h,const std::vector<Expr>& l) {
    ContextTransaction lock(*context,h,l);
    // A model built from a resident value can own this very Context. Opaque
    // callbacks can capture it too. Never retain either in its own cache.
    for(const auto* terms:{&h,&l}) for(const auto& term:*terms)
        if(term->owns_callback||!storage_info(term).owners.empty())
            return std::make_shared<PreparedModel>(context,space,h,l);
    if(!context->plans) context->plans=std::make_shared<PlanCache>();
    std::vector<std::uint64_t> hi,li;
    for(const auto& x:h) hi.push_back(x->id);for(const auto& x:l) li.push_back(x->id);
    auto& entries=context->plans->models;
    for(auto i=entries.begin();i!=entries.end();++i) if(i->space==space && ((i->h==hi && i->l==li)||(i->bound_h==hi && i->bound_l==li))) {
        auto result=i->prepared;auto entry=std::move(*i);entries.erase(i);entries.push_back(std::move(entry));return result;
    }
    auto result=std::make_shared<PreparedModel>(context,space,h,l);
    std::vector<std::uint64_t> bound_h,bound_l;
    for(const auto& x:result->full->coherent)bound_h.push_back(x->id);
    for(const auto& x:result->full->channels)bound_l.push_back(x->id);
    entries.push_back({space,std::move(hi),std::move(li),std::move(bound_h),std::move(bound_l),result});
    if(entries.size()>32) entries.pop_front();
    return result;
}
std::shared_ptr<Kernel> prepare_kernel(std::shared_ptr<Context> context,const Space& space,const std::vector<Expr>& h,const std::vector<Expr>& l,
                                     const std::optional<std::vector<Index>>& positions) {
    auto model=prepare_model(std::move(context),space,h,l);
    return positions?model->full->restricted(*positions):model->full;
}
} // namespace hb::execution
