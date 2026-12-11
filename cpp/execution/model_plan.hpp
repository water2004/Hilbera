#pragma once

#include "execution/context.hpp"
#include "structure/lindblad.hpp"
#include "dynamics/generator.hpp"
#include "dynamics/no_jump.hpp"
#include "propagation/integration.hpp"

namespace hb::execution {
class ProductTrajectory;

// Budget owners keep the subscription; prepared numerical objects retain only
// weak callbacks. All updates occur inside their existing Runtime transaction.
using StorageSubscription=std::shared_ptr<const std::function<void(std::size_t)>>;
class StorageObservers {
    std::vector<std::weak_ptr<const std::function<void(std::size_t)>>> observers_;
    std::size_t observed_=0;
    bool notifying_=false,pending_=false;
public:
    StorageSubscription add(std::function<void(std::size_t)> callback,std::size_t bytes);
    void changed(std::size_t bytes) noexcept;
    bool empty()const noexcept{return observers_.empty();}
};

struct EvolutionOptions {
    double start=0, duration=0, rtol=1e-9, atol=1e-11;
    double max_step=std::numeric_limits<double>::infinity();
    std::vector<std::pair<double,double>> segments;
    std::shared_ptr<TrajectoryContinuation> trajectory;
};

// Numerical realization of the unchanged mathematical model. The full core
// is lazy: factor and coordinate proofs run before unused arrays are built.
class Kernel : public std::enable_shared_from_this<Kernel> {
public:
    const ContextRef context;
    std::shared_ptr<ProductTrajectory> product_trajectory;
    const algebra::Space space;
    const std::vector<algebra::Expr> coherent, channels;
    const std::shared_ptr<structure::LindbladAnalysis> analysis;
    const std::optional<std::vector<Index>> positions;
    Kernel(std::shared_ptr<Context> context, algebra::Space space,
           std::vector<algebra::Expr> coherent, std::vector<algebra::Expr> channels,
           std::optional<std::vector<Index>> positions = {},
           std::shared_ptr<structure::LindbladAnalysis> analysis = {});
    std::shared_ptr<Generator> core(bool prepare_drift=true);
    bool verified_hamiltonian();
    std::shared_ptr<Kernel> restricted(const std::vector<Index>& positions,
                                       std::size_t byte_budget=std::numeric_limits<std::size_t>::max());
    std::size_t storage_bytes()const noexcept;
    StorageSubscription observe_storage(std::function<void(std::size_t)> observer);
    void storage_changed() noexcept;
    std::pair<std::size_t,std::size_t> restricted_cache_info();
    const std::vector<structure::FactorModes>& factor_modes();
    std::optional<std::vector<structure::SparseModes>> sparse_modes();
    std::vector<std::pair<std::vector<std::size_t>,std::shared_ptr<Kernel>>> callback_factors();
    std::shared_ptr<NoJumpFlow> waiting(double duration,bool mixed=false);
    // A structured executor may already have proved and prepared the drift in
    // this kernel's exact canonical coordinates. Reuse it after a state changes
    // representation without rebuilding a joint loss action.
    void retain_waiting(std::shared_ptr<NoJumpFlow> flow);
    std::optional<OperatorAction> static_drift();
    double waiting_frequency();
    void check_options(const Options& requested) const;
    Options options(const Options& requested,bool waiting=false);
    Array coherent_state(const Array& value,const Options& options);
    Array sampled_state(const Array& value,const Options& options,bool mixed=false,
                        UniformCallback uniform={},JumpObserver observe={});
private:
    std::shared_ptr<Generator> core_;
    std::optional<bool> verified_;
    bool factors_ready_=false,drift_ready_=false,wait_ready_=false;
    std::vector<structure::FactorModes> factors_;
    std::optional<OperatorAction> drift_;
    std::shared_ptr<NoJumpFlow> wait_;
    struct WaitingKernel {std::shared_ptr<Kernel> kernel;std::size_t bytes;StorageSubscription subscription;};
    std::vector<WaitingKernel> waiting_kernels_;
    std::size_t waiting_kernel_bytes_=0;
    std::weak_ptr<NoJumpFlow> provided_waiting_;
    std::unordered_map<std::uint64_t,OperatorAction> restricted_actions_;
    struct RestrictedEntry { std::shared_ptr<Kernel> kernel;std::size_t required_bytes,bytes; };
    std::vector<RestrictedEntry> restricted_;
    std::size_t restricted_bytes_=0;
    std::size_t prepared_bytes_=0,action_bytes_=0,factor_bytes_=0,drift_bytes_=0,generator_bytes_=0;
    std::weak_ptr<Kernel> restricted_owner_;
    StorageObservers storage_observers_;
    bool core_observed_=false;
    void observe_core();
    void observe_waiting();
    void retain_waiting_kernel(const std::shared_ptr<Kernel>& kernel);
    void trim_restricted() noexcept;
};

struct ModelComponent {
    std::vector<std::size_t> axes;
    std::shared_ptr<Kernel> kernel;
    std::vector<std::size_t> channel_ids;
};
class PreparedModel : public std::enable_shared_from_this<PreparedModel> {
public:
    std::shared_ptr<Kernel> full;
    std::vector<ModelComponent> components;
    std::optional<std::size_t> compact_storage_budget;
    PreparedModel(std::shared_ptr<Context> context,const algebra::Space& space,
                  const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels);
    Array coherent(const Array& value,const Options& options);
    Array sample(const Array& value,const Options& options,bool mixed,UniformCallback uniform={},JumpObserver observe={});
    std::size_t storage_bytes()const noexcept;
    std::size_t metadata_bytes()const noexcept;
    StorageSubscription observe_storage(std::function<void(std::size_t)> observer);
private:
    struct ComponentGeometry {
        std::size_t active=0,spectators=0;
        Indices gather,restore;
    };
    // Endpoint geometry is independent of the changing state. Device indices
    // belong to this model's Context and are prepared only if used.
    std::vector<std::optional<ComponentGeometry>> geometry_;
    std::size_t geometry_bytes_=0;
    struct KernelStorage { Kernel* kernel;std::size_t bytes;StorageSubscription subscription; };
    std::vector<KernelStorage> kernel_storage_;
    std::size_t component_bytes_=0,kernel_bytes_=0;
    StorageObservers storage_observers_;
    void observe_kernels();
    void kernel_changed(const Kernel* kernel,std::size_t bytes)noexcept;
    ComponentGeometry geometry(std::size_t component);
};

std::shared_ptr<PreparedModel> prepare_model(std::shared_ptr<Context> context,const algebra::Space& space,
                  const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels);
std::shared_ptr<Kernel> prepare_kernel(std::shared_ptr<Context> context,const algebra::Space& space,
                  const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels,
                  const std::optional<std::vector<Index>>& positions = {});
std::pair<std::size_t,std::size_t> model_cache_info(const std::shared_ptr<Context>& context);
std::pair<std::vector<std::pair<double,double>>,bool> evolution_time_segments(
                    const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels,
                    const EvolutionOptions& options);

algebra::Expr evolve(std::shared_ptr<Context> context,const algebra::Expr& state,bool pure,bool positive,
                    const algebra::Space& space,const std::vector<algebra::Expr>& coherent,
                    const std::vector<algebra::Expr>& channels,const EvolutionOptions& options,
                    bool sampled=false,UniformCallback uniform={},JumpObserver observe={});
// Linear operator evolution preserves trace weights and arbitrary complex RHS.
algebra::Expr evolve_linear(std::shared_ptr<Context> context,const algebra::Expr& state,
                    const algebra::Space& space,const std::vector<algebra::Expr>& coherent,
                    const std::vector<algebra::Expr>& channels,const EvolutionOptions& options,
                    const std::vector<Index>& silent={});
// Full operator-space column batches use the same symbolic time partition as
// state evolution. Empty input requests the map's full coordinate matrix.
Array evolve_columns(std::shared_ptr<Context> context,const Array& columns,
                    const algebra::Space& space,const std::vector<algebra::Expr>& coherent,
                    const std::vector<algebra::Expr>& channels,const EvolutionOptions& options,
                    const std::vector<Index>& silent={});

} // namespace hb::execution
