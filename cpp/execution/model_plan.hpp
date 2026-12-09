#pragma once

#include "execution/context.hpp"
#include "structure/lindblad.hpp"
#include "dynamics/generator.hpp"
#include "dynamics/no_jump.hpp"
#include "propagation/integration.hpp"

namespace hb::execution {
class ProductTrajectory;

struct EvolutionOptions {
    double start=0, duration=0, rtol=1e-9, atol=1e-11;
    double max_step=std::numeric_limits<double>::infinity();
    std::vector<std::pair<double,double>> segments;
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
    const std::vector<structure::FactorModes>& factor_modes();
    std::vector<std::pair<std::vector<std::size_t>,std::shared_ptr<Kernel>>> callback_factors();
    std::shared_ptr<NoJumpFlow> waiting(double duration,bool mixed=false);
    std::optional<OperatorAction> static_drift();
    double waiting_frequency();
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
    std::unordered_map<std::uint64_t,OperatorAction> restricted_actions_;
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
    PreparedModel(std::shared_ptr<Context> context,const algebra::Space& space,
                  const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels);
    Array coherent(const Array& value,const Options& options);
    Array sample(const Array& value,const Options& options,bool mixed,UniformCallback uniform={},JumpObserver observe={});
};

std::shared_ptr<PreparedModel> prepare_model(std::shared_ptr<Context> context,const algebra::Space& space,
                  const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels);
std::shared_ptr<Kernel> prepare_kernel(std::shared_ptr<Context> context,const algebra::Space& space,
                  const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels,
                  const std::optional<std::vector<Index>>& positions = {});

algebra::Expr evolve(std::shared_ptr<Context> context,const algebra::Expr& state,bool pure,bool positive,
                    const algebra::Space& space,const std::vector<algebra::Expr>& coherent,
                    const std::vector<algebra::Expr>& channels,const EvolutionOptions& options,
                    bool sampled=false,UniformCallback uniform={},JumpObserver observe={});
// Linear operator evolution preserves trace weights and arbitrary complex RHS.
algebra::Expr evolve_linear(std::shared_ptr<Context> context,const algebra::Expr& state,
                    const algebra::Space& space,const std::vector<algebra::Expr>& coherent,
                    const std::vector<algebra::Expr>& channels,const EvolutionOptions& options,
                    const std::vector<Index>& silent={});

} // namespace hb::execution
