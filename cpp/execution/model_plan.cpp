#include "execution/model_plan.hpp"
#include "execution/products.hpp"
#include "algebra/placement.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace hb::execution {
using algebra::Expr;
using algebra::Space;
using structure::SparseEntries;
using structure::SparseModes;

StorageSubscription StorageObservers::add(std::function<void(std::size_t)> callback,std::size_t bytes) {
    changed(bytes);
    if(!notifying_)observers_.erase(std::remove_if(observers_.begin(),observers_.end(),[](const auto& observer){return observer.expired();}),observers_.end());
    auto result=std::make_shared<const std::function<void(std::size_t)>>(std::move(callback));
    observers_.push_back(result);return result;
}
void StorageObservers::changed(std::size_t bytes) noexcept {
    if(bytes==observed_)return;
    observed_=bytes;
    if(notifying_){pending_=true;return;}
    notifying_=true;
    do {
        pending_=false;const auto current=observed_;
        auto count=observers_.size();
        for(std::size_t i=0;i<count;){
            auto callback=observers_[i].lock();
            if(!callback){observers_.erase(observers_.begin()+i);--count;continue;}
            ++i;(*callback)(current);
        }
    }while(pending_);
    notifying_=false;
}
namespace {
constexpr double tau=6.283185307179586476925286766559;
struct AccountAnalysis {
    Kernel& kernel;
    std::size_t before=kernel.analysis->storage_bytes();
    ~AccountAnalysis(){if(before!=kernel.analysis->storage_bytes())kernel.storage_changed();}
};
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
     positions(std::move(positions)) {
    prepared_bytes_=sizeof(*this)+(this->coherent.capacity()+this->channels.capacity())*sizeof(Expr)
        +(this->positions?this->positions->capacity()*sizeof(Index):0);
}
bool Kernel::verified_hamiltonian() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    AccountAnalysis account{*this};
    if(!verified_){verified_=analysis->verified_hamiltonian(runtime_ops::storage_epsilon(*context->runtime),[&](const Expr& e){return context->scalar(e);});storage_changed();}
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
    std::unordered_set<std::uint64_t> prepared_actions;
    std::size_t action_bytes=0;
    std::size_t index=0;
    for(const auto& group:analysis->groups) {
        std::vector<OperatorTerm> terms;
        for(const auto& term:group) {
            auto prepared=positions?restricted_actions_.at(term.action->id):context->action(term.action);
            if(!positions&&prepared_actions.insert(term.action->id).second)
                action_bytes+=prepared.storage_bytes(context->runtime->fp32);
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
    // Only the implicit endpoint solver needs an exact all-time certificate.
    // Restricted kernels share the proof of the full H, never just the RHS.
    std::function<bool()> certify_dissipation;
    if(!channels.empty()&&analysis->timed&&context->runtime->device<0) {
        certify_dissipation=[source=analysis,owner=weak_from_this()] {
            if(auto kernel=owner.lock()) {
                AccountAnalysis account{*kernel};
                return source->exact_hermitian_hamiltonian();
            }
            return source->exact_hermitian_hamiltonian();
        };
    }
    auto candidate=std::make_shared<Generator>(context->runtime,std::move(code.instructions),std::move(groups),
                         std::move(code.callbacks),verified_hamiltonian(),std::move(drift),
                         std::move(certify_dissipation));
    core_=candidate;
    action_bytes_=action_bytes;
    generator_bytes_=core_->storage_bytes();
    observe_core();storage_changed();
    return candidate;
}
std::size_t Kernel::storage_bytes()const noexcept {
    return prepared_bytes_+action_bytes_+factor_bytes_+drift_bytes_
        +analysis->storage_bytes()
        +(core_&&!core_observed_?core_->storage_bytes():generator_bytes_)+restricted_bytes_
        +restricted_.capacity()*sizeof(RestrictedEntry)+(wait_?wait_->storage_bytes():0)
        +(product_trajectory?product_trajectory->storage_bytes():0)
        +waiting_kernel_bytes_+waiting_kernels_.capacity()*sizeof(WaitingKernel);
}
StorageSubscription Kernel::observe_storage(std::function<void(std::size_t)> observer) {
    auto result=storage_observers_.add(std::move(observer),storage_bytes());
    observe_core();observe_waiting();return result;
}
void Kernel::observe_core() {
    if(!core_||core_observed_||(storage_observers_.empty()&&restricted_owner_.expired()))return;
    generator_bytes_=core_->storage_bytes();core_observed_=true;
    auto weak=weak_from_this();
    core_->observe_storage([weak](std::size_t bytes) noexcept {
        if(auto kernel=weak.lock()){kernel->generator_bytes_=bytes;kernel->storage_changed();}
    });
}
void Kernel::observe_waiting() {
    if(!wait_)return;
    auto weak=weak_from_this();
    wait_->observe_storage([weak](std::size_t) noexcept {if(auto kernel=weak.lock())kernel->storage_changed();});
}
void Kernel::retain_waiting_kernel(const std::shared_ptr<Kernel>& kernel) {
    if(kernel.get()==this)return;
    for(const auto& item:waiting_kernels_)if(item.kernel==kernel)return;
    auto weak=weak_from_this();const auto* pointer=kernel.get();
    auto subscription=kernel->observe_storage([weak,pointer](std::size_t bytes)noexcept{
        if(auto owner=weak.lock())for(auto& item:owner->waiting_kernels_)if(item.kernel.get()==pointer){
            if(item.bytes==bytes)return;
            owner->waiting_kernel_bytes_-=item.bytes;item.bytes=bytes;owner->waiting_kernel_bytes_+=bytes;
            owner->storage_changed();return;
        }
    });
    const auto bytes=kernel->storage_bytes();
    waiting_kernels_.push_back({kernel,bytes,std::move(subscription)});waiting_kernel_bytes_+=bytes;
}
void Kernel::trim_restricted() noexcept {
    constexpr std::size_t limit=16u<<20;
    while(!restricted_.empty()&&(restricted_.size()>8||restricted_bytes_>limit)){
        auto& entry=restricted_.front();restricted_bytes_-=entry.bytes;
        entry.kernel->restricted_owner_.reset();restricted_.erase(restricted_.begin());
    }
}
void Kernel::storage_changed() noexcept {
    const auto cost=storage_bytes();
    if(auto owner=restricted_owner_.lock()){
        for(auto& entry:owner->restricted_)if(entry.kernel.get()==this){
            if(entry.bytes==cost)break;
            owner->restricted_bytes_-=entry.bytes;entry.bytes=cost;owner->restricted_bytes_+=cost;
            owner->trim_restricted();owner->storage_changed();break;
        }
    }
    storage_observers_.changed(cost);
}
std::pair<std::size_t,std::size_t> Kernel::restricted_cache_info(){
    ContextTransaction lock(*context.lock(),coherent,channels);
    return {restricted_.size(),restricted_bytes_};
}
std::shared_ptr<Kernel> Kernel::restricted(const std::vector<Index>& selected,std::size_t byte_budget) {
    if(selected.empty()||selected.size()>=space.numeric_dim()) return {};
    ContextTransaction lock(*context.lock(),coherent,channels);
    // Reuse the proved relation and uploaded local actions for new numerical
    // amplitudes on the same coordinates. The requested representation budget
    // is still enforced on every use.
    for(const auto& entry:restricted_)if(*entry.kernel->positions==selected)
        return entry.required_bytes<byte_budget?entry.kernel:std::shared_ptr<Kernel>{};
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
    result->verified_=verified;
    result->prepared_bytes_=sizeof(Kernel)+selected.size()*sizeof(Index)
        +(result->coherent.capacity()+result->channels.capacity())*sizeof(Expr)
        +result->restricted_actions_.bucket_count()*sizeof(void*);
    for(const auto& [id,action]:result->restricted_actions_)
        result->prepared_bytes_+=sizeof(id)+sizeof(action)+2*sizeof(void*)+action.storage_bytes(context->runtime->fp32);
    constexpr std::size_t limit=16u<<20;
    const auto cost=result->storage_bytes();
    if(cost<=limit){
        result->restricted_owner_=shared_from_this();
        restricted_.push_back({result,bytes,cost});restricted_bytes_+=cost;trim_restricted();storage_changed();
    }
    return result;
}
const std::vector<structure::FactorModes>& Kernel::factor_modes() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    if(factors_ready_) return factors_;
    AccountAnalysis account{*this};
    factors_ready_=true;
    if(positions || context->runtime->fp32 || algebra::factors(space).size()<2) return factors_;
    auto proved=analysis->factor_modes();
    if(!proved) return factors_;
    for(const auto& factor:*proved) if(!NoJumpFlow::fits(factor.space.numeric_dim(),factor.modes.size())) return factors_;
    factors_=std::move(*proved);
    factor_bytes_=factors_.capacity()*sizeof(structure::FactorModes);
    for(const auto& factor:factors_){
        factor_bytes_+=factor.axes.capacity()*sizeof(Index);
        for(const auto& [frequency,entries]:factor.modes)
            factor_bytes_+=sizeof(frequency)+sizeof(entries)+64+(frequency.bit_size()+7)/8
                +entries.size()*(sizeof(algebra::Coordinate)+sizeof(Complex)+48);
    }
    storage_changed();return factors_;
}
std::optional<std::vector<structure::SparseModes>> Kernel::sparse_modes() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    AccountAnalysis account{*this};
    return analysis->sparse_modes([&](const Expr& expression){return context->scalar(expression);});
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
    AccountAnalysis account{*this};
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
            drift_bytes_=drift_?drift_->storage_bytes(context->runtime->fp32):0;storage_changed();return drift_;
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
    drift_=sparse_action(*context->runtime,n,n,entries,true);
    drift_bytes_=drift_->storage_bytes(context->runtime->fp32);storage_changed();return drift_;
}
double Kernel::waiting_frequency() {
    ContextTransaction lock(*context.lock(),coherent,channels);
    AccountAnalysis account{*this};
    // The guard is mathematical. It must neither build a numerical drift nor
    // use a rounded sparse cancellation to certify a constant one.
    auto exact=analysis->exact_drift_terms();
    if(exact) {double bound=0.;for(const auto& mode:*exact) bound=std::max(bound,std::abs(mode.first.real64()));return bound;}
    return analysis->max_frequency([&](const Expr& e){return context->scalar(e);});
}
void Kernel::retain_waiting(std::shared_ptr<NoJumpFlow> flow) {
    ContextTransaction lock(*context.lock(),coherent,channels);
    const auto dimension=positions?positions->size():space.numeric_dim();
    if(!flow||!flow->matches(*context->runtime,dimension))
        throw std::invalid_argument("prepared waiting flow has incompatible coordinates or Runtime");
    // The structured selection owns and budgets this flow. Do not extend an
    // evicted selection's arrays through a second independently bounded pool.
    if(!wait_ready_)provided_waiting_=std::move(flow);
}
std::shared_ptr<NoJumpFlow> Kernel::waiting(double duration,bool mixed) {
    ContextTransaction lock(*context.lock(),coherent,channels);
    if(wait_ready_) return wait_;
    AccountAnalysis account{*this};
    if(auto prepared=provided_waiting_.lock())return prepared;
    const auto n=positions?positions->size():space.numeric_dim();
    auto& rt=*context->runtime;
    const auto remember=[&](std::shared_ptr<NoJumpFlow> flow){
        wait_=std::move(flow);wait_ready_=true;observe_waiting();storage_changed();return wait_;
    };
    if(positions){
        // A proved invariant amplitude selection is equally valid for the
        // complete coherent Fourier drift. Reuse the same harmonic/periodic
        // propagator without first expanding it back to the ambient space.
        // Stochastic restrictions keep their existing selection policy.
        if(!channels.empty()||!analysis->timed||!verified_hamiltonian())return {};
        auto modes=analysis->sparse_modes([&](const Expr& e){return context->scalar(e);});
        if(!modes||modes->empty()||!NoJumpFlow::fits(n,(*modes)[0].size()))return remember({});
        SparseModes selected;
        for(const auto& [frequency,entries]:(*modes)[0])selected.emplace(frequency,select_entries(entries,*positions,true));
        auto flow=std::make_shared<NoJumpFlow>(context->runtime,upload_modes(*context.lock(),selected,n),mode_period(selected));
        return remember(flow->useful()?std::move(flow):std::shared_ptr<NoJumpFlow>{});
    }
    if(analysis->timed&&NoJumpFlow::fits(n,1)) {
        // A small finite-mode drift can be assembled without proving sparse
        // coordinates for every collapse mode or searching for tensor factors.
        const auto resolve=[&](const Expr& e){return context->scalar(e);};
        if(auto modes=analysis->modes(resolve)) {
            std::size_t rhs_terms=(*modes)[0].size(),products=0;
            for(std::size_t i=1;i<modes->size();++i){
                rhs_terms+=2*(*modes)[i].size();products+=(*modes)[i].size()*(*modes)[i].size();
            }
            const auto steps=std::max(1.,duration*analysis->max_frequency(resolve)/(tau/8));
            if(6*steps*(mixed?n:1)*std::max(std::size_t{1},rhs_terms)>=n*products){
                if(auto drift=analysis->drift_operators(resolve);drift&&NoJumpFlow::fits(n,drift->size())){
                    std::vector<std::pair<double,Array>> arrays;
                    std::vector<algebra::Rational> frequencies;
                    for(const auto& [frequency,expression]:*drift){
                        auto values=context->dense(expression);
                        if(rt.max_abs(values)==0)continue;
                        arrays.emplace_back(frequency.real64(),std::move(values));
                        frequencies.push_back(frequency);
                    }
                    if(!arrays.empty()){
                        auto flow=std::make_shared<NoJumpFlow>(context->runtime,std::move(arrays),structure::fundamental_period(frequencies));
                        if(flow->useful())return remember(std::move(flow));
                    }
                }
            }
        }
    }
    auto drift=static_drift();
    if(drift && drift->diagonal_rates()) return {};
    std::vector<NoJumpFlow::LocalFlow> flows;
    std::vector<std::shared_ptr<Kernel>> local_owners;
    for(const auto& factor:factor_modes()) {
        auto geometry=tensor_geometry(space,factor.space);
        auto local=std::make_shared<NoJumpFlow>(context->runtime,upload_modes(*context.lock(),factor.modes,geometry.active),mode_period(factor.modes));
        flows.emplace_back(local,rt.indices(geometry.gather),rt.indices(geometry.restore));
    }
    if(flows.empty()) for(const auto& factor:callback_factors()) {
        auto geometry=tensor_geometry(space,factor.second->space);
        auto local=std::make_shared<NoJumpFlow>(context->runtime,geometry.active,factor.second->core());
        local_owners.push_back(factor.second);
        flows.emplace_back(local,rt.indices(geometry.gather),rt.indices(geometry.restore));
    }
    if(!flows.empty()) {
        auto candidate=std::make_shared<NoJumpFlow>(context->runtime,space.numeric_dim(),std::move(flows));
        const auto previous=waiting_kernels_.size(),previous_bytes=waiting_kernel_bytes_;
        try {for(const auto& owner:local_owners)retain_waiting_kernel(owner);}
        catch(...){waiting_kernels_.erase(waiting_kernels_.begin()+previous,waiting_kernels_.end());waiting_kernel_bytes_=previous_bytes;storage_changed();throw;}
        return remember(std::move(candidate));
    }
    if(!NoJumpFlow::fits(n,1)||(!analysis->timed&&rt.fp32)) return {};
    auto modes=analysis->sparse_modes([&](const Expr& e){return context->scalar(e);});
    if(!modes||modes->empty()||!NoJumpFlow::fits(n,(*modes)[0].size())) return {};
    if(analysis->timed) {
        std::size_t rhs_terms=(*modes)[1].size(),products=0;
        for(std::size_t i=2;i<modes->size();++i) {rhs_terms+=2*(*modes)[i].size();products+=(*modes)[i].size()*(*modes)[i].size();}
        auto steps=std::max(1.,duration*analysis->max_frequency()/(tau/8));
        if(6*steps*(mixed?n:1)*std::max(std::size_t{1},rhs_terms)<n*products) return {};
    }
    return remember(std::make_shared<NoJumpFlow>(context->runtime,upload_modes(*context.lock(),(*modes)[0],n),mode_period((*modes)[0])));
}
void Kernel::check_options(const Options& requested) const {
    if(context->runtime->fp32 && requested.rtol<8*runtime_ops::storage_epsilon(*context->runtime))
        throw std::invalid_argument("rtol below the fp32 resolution; choose fp64 for this tolerance");
    if(analysis->timed&&requested.duration && !(std::nextafter(requested.start,requested.start+requested.duration)<std::nextafter(requested.start+requested.duration,requested.start)))
        throw std::invalid_argument("no representable interior time for time-dependent evolution; change the time origin");
}
Options Kernel::options(const Options& requested,bool waiting) {
    check_options(requested);
    auto out=requested;
    auto frequency=waiting?waiting_frequency():analysis->max_frequency([&](const Expr& e){return context->scalar(e);});
    if(frequency>0) out.max_step=std::min(out.max_step,(tau/8)/frequency);
    return out;
}
Array Kernel::coherent_state(const Array& state,const Options& requested) {
    // With no collapse channels the no-jump amplitude flow is exactly the
    // coherent propagator. Its linear action preserves input weights and can
    // reuse finite harmonics and proven periods for arbitrary ket columns.
    if(channels.empty()&&analysis->timed&&requested.duration>0&&verified_hamiltonian()){
        check_options(requested);
        if(auto flow=waiting(requested.duration);flow&&flow->useful()){
            std::lock_guard lock(context->runtime->mutex);
            runtime_ops::check_finite(*context->runtime,state);
            return flow->propagate(state,requested);
        }
    }
    return core()->coherent(state,options(requested));
}
Array Kernel::sampled_state(const Array& state,const Options& requested,bool mixed,UniformCallback uniform,JumpObserver observe) {
    auto flow=waiting(requested.duration,mixed);
    if(flow)check_options(requested);
    auto opts=flow?requested:options(requested,true);
    return core(!flow||!flow->useful())->once(state,opts,mixed,std::move(uniform),flow.get(),std::move(observe));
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
    component_bytes_=components.capacity()*sizeof(ModelComponent);
    for(const auto& component:components)
        component_bytes_+=(component.axes.capacity()+component.channel_ids.capacity())*sizeof(std::size_t);
}
std::size_t PreparedModel::metadata_bytes()const noexcept {
    return sizeof(*this)+component_bytes_+geometry_bytes_
        +geometry_.capacity()*sizeof(std::optional<ComponentGeometry>)
        +kernel_storage_.capacity()*sizeof(KernelStorage);
}
std::size_t PreparedModel::storage_bytes()const noexcept {
    if(!kernel_storage_.empty())return metadata_bytes()+kernel_bytes_;
    std::size_t result=metadata_bytes()+full->storage_bytes();
    for(const auto& component:components)if(component.kernel!=full)result+=component.kernel->storage_bytes();
    return result;
}
void PreparedModel::observe_kernels() {
    if(!kernel_storage_.empty())return;
    std::vector<std::shared_ptr<Kernel>> kernels{full};
    for(const auto& component:components)
        if(std::find(kernels.begin(),kernels.end(),component.kernel)==kernels.end())kernels.push_back(component.kernel);
    kernel_storage_.reserve(kernels.size());
    auto weak=weak_from_this();
    for(const auto& kernel:kernels){
        const auto* pointer=kernel.get();
        auto subscription=kernel->observe_storage([weak,pointer](std::size_t bytes) noexcept {
            if(auto model=weak.lock())model->kernel_changed(pointer,bytes);
        });
        const auto bytes=kernel->storage_bytes();
        kernel_storage_.push_back({kernel.get(),bytes,std::move(subscription)});kernel_bytes_+=bytes;
    }
}
StorageSubscription PreparedModel::observe_storage(std::function<void(std::size_t)> observer) {
    observe_kernels();return storage_observers_.add(std::move(observer),storage_bytes());
}
void PreparedModel::kernel_changed(const Kernel* kernel,std::size_t bytes)noexcept {
    for(auto& entry:kernel_storage_)if(entry.kernel==kernel){
        if(entry.bytes==bytes)return;
        kernel_bytes_-=entry.bytes;entry.bytes=bytes;kernel_bytes_+=bytes;
        storage_observers_.changed(storage_bytes());return;
    }
}
Array PreparedModel::coherent(const Array& state,const Options& options) {
    if(components.empty()) return full->coherent_state(state,options);
    auto owner=full->context.lock();ContextTransaction lock(*owner,full->coherent,full->channels);
    auto& rt=*owner->runtime;auto value=state;
    for(std::size_t i=0;i<components.size();++i) {
        const auto& component=components[i];const auto& plan=geometry(i);
        auto input=runtime_ops::gather(rt,value,plan.gather,plan.active,plan.spectators);
        auto end=component.kernel->coherent_state(input,options);
        value=runtime_ops::gather(rt,end,plan.restore,state.rows,state.cols);
    }
    return value;
}
Array PreparedModel::sample(const Array& value,const Options& options,bool mixed,UniformCallback uniform,JumpObserver observe) {
    // An independently factored generator never permits independent sampling.
    if(mixed||components.size()!=1||components[0].channel_ids.size()!=full->channels.size())
        return full->sampled_state(value,options,mixed,std::move(uniform),std::move(observe));
    const auto& kernel=components[0].kernel;
    auto owner=full->context.lock();ContextTransaction lock(*owner,full->coherent,full->channels);
    auto& rt=*owner->runtime;
    const auto& plan=geometry(0);
    auto input=runtime_ops::gather(rt,value,plan.gather,plan.active,plan.spectators);
    auto result=kernel->sampled_state(input,options,false,std::move(uniform),std::move(observe));
    return runtime_ops::gather(rt,result,plan.restore,value.rows,value.cols);
}
PreparedModel::ComponentGeometry PreparedModel::geometry(std::size_t component) {
    if(geometry_.empty())geometry_.resize(components.size());
    auto& plan=geometry_.at(component);
    if(plan)return *plan;
    auto host=tensor_geometry(full->space,components[component].kernel->space);
    auto& runtime=*full->context->runtime;
    ComponentGeometry result{host.active,host.spectators,runtime.indices(host.gather),runtime.indices(host.restore)};
    const auto bytes=(result.gather.size+result.restore.size)*sizeof(Index);
    if(bytes<= (16u<<20)-geometry_bytes_){plan=result;geometry_bytes_+=bytes;storage_observers_.changed(storage_bytes());}
    return result;
}
struct PlanCache : std::enable_shared_from_this<PlanCache> {
    struct Entry {
        Space space;std::vector<std::uint64_t> h,l,bound_h,bound_l;
        std::shared_ptr<PreparedModel> prepared;
        std::size_t bytes=0,metadata_bytes=0;
        StorageSubscription subscription;
    };
    std::deque<Entry> models;
    std::size_t bytes=0;
    void trim()noexcept {
        while(!models.empty()&&(models.size()>32||bytes>256u*1024*1024)){
            bytes-=models.front().bytes;models.pop_front();
        }
    }
    void update(const PreparedModel* model,std::size_t cost)noexcept {
        for(auto& entry:models)if(entry.prepared.get()==model){
            const auto total=cost+entry.metadata_bytes;
            if(total==entry.bytes)return;
            bytes-=entry.bytes;entry.bytes=total;bytes+=total;trim();return;
        }
    }
    void put(Entry entry){
        const auto* pointer=entry.prepared.get();auto weak=weak_from_this();
        entry.subscription=entry.prepared->observe_storage([weak,pointer](std::size_t cost)noexcept{
            if(auto cache=weak.lock())cache->update(pointer,cost);
        });
        entry.metadata_bytes=sizeof(Entry)+(entry.h.capacity()+entry.l.capacity()+entry.bound_h.capacity()+entry.bound_l.capacity())*sizeof(std::uint64_t);
        entry.bytes=entry.metadata_bytes+entry.prepared->storage_bytes();
        const auto cost=entry.bytes;models.push_back(std::move(entry));bytes+=cost;trim();
    }
};
std::pair<std::size_t,std::size_t> model_cache_info(const std::shared_ptr<Context>& context){
    std::lock_guard lock(context->runtime->mutex);
    return context->plans?std::make_pair(context->plans->models.size(),context->plans->bytes):std::make_pair(std::size_t{0},std::size_t{0});
}
std::shared_ptr<PreparedModel> prepare_model(std::shared_ptr<Context> context,const Space& space,const std::vector<Expr>& h,const std::vector<Expr>& l) {
    ContextTransaction lock(*context,h,l);
    // A model built from a resident value can own this very Context. Opaque
    // callbacks can capture it too. Never retain either in its own cache.
    for(const auto* terms:{&h,&l}) for(const auto& term:*terms)
        if(term->owns_callback||term->has_resident)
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
    context->plans->put({space,std::move(hi),std::move(li),std::move(bound_h),std::move(bound_l),result});
    return result;
}
std::shared_ptr<Kernel> prepare_kernel(std::shared_ptr<Context> context,const Space& space,const std::vector<Expr>& h,const std::vector<Expr>& l,
                                     const std::optional<std::vector<Index>>& positions) {
    auto model=prepare_model(std::move(context),space,h,l);
    return positions?model->full->restricted(*positions):model->full;
}
} // namespace hb::execution
