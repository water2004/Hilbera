#pragma once
#include "algebra/models.hpp"
#include "execution/context.hpp"
#include "execution/model_plan.hpp"

namespace hb::execution {
using Contexts=std::vector<std::shared_ptr<Context>>;
using EnvironmentResolver=std::function<std::shared_ptr<Context>(const Contexts&,const std::shared_ptr<const algebra::StageMetadata>&)>;
using ExternalEvolution=std::function<Array(const algebra::IntervalPtr&,const algebra::Space&,const std::vector<Index>&,
                                            std::shared_ptr<Context>,const Array&,bool)>;
struct MapStorage;
struct SolveOptions {
    std::optional<double> rtol,atol;
    // Internal composition control. The enclosing operation performs one
    // original-equation check; rank/condition checks remain mandatory below.
    bool verify_original = true;
};
struct MapCacheInfo {
    std::size_t bytes=0,entries=0,matrices=0,factors=0,sylvester_factors=0,preconditioners=0,byte_limit=0,entry_limit=0;
    std::uint64_t factorizations=0,iterations=0,preconditioner_calls=0,iterative_actions=0;
    std::map<std::string,std::uint64_t> materializations;
};
MapCacheInfo map_cache_info(Context& context);
void map_cache_limits(Context& context,std::size_t bytes,std::size_t entries);
class MapPlan : public std::enable_shared_from_this<MapPlan> {
public:
    algebra::MapPtr map;
    std::shared_ptr<Context> output;
    std::vector<std::shared_ptr<MapPlan>> children;
    ExternalEvolution external;
    std::shared_ptr<const algebra::StageMetadata> adapter_metadata;
    bool exported=false,homogeneous=true,has_callback=false,contains_evolution=false,single_history=false,requires_adapter=false;
    algebra::Expr apply(const algebra::Expr& state);
    Array columns(const Array& value,std::shared_ptr<Context> owner);
    Array solve_columns(const Array& value,std::shared_ptr<Context> owner,const SolveOptions& options = {});
    Array matrix(bool retain=true);
    algebra::Expr solve(const algebra::Expr& rhs,const SolveOptions& options = {});
    const std::string& key()const;
private:
    mutable std::string cache_key_;
    Array materialize();
    Array inverse_columns(const Array& value,std::shared_ptr<Context> owner,
                          const SolveOptions& options,bool& verify);
};
std::shared_ptr<MapPlan> prepare_map(const algebra::MapPtr& bound,const Contexts& owners,
                                   const EnvironmentResolver& resolver,const ExternalEvolution& external={});
std::shared_ptr<MapPlan> export_map(std::shared_ptr<MapPlan> plan,std::shared_ptr<Context> output);
algebra::Expr apply_map(const algebra::MapPtr&,const algebra::Expr&,const EnvironmentResolver&,
                       const ExternalEvolution& = {},bool export_selected=false);
algebra::Expr solve_map(const algebra::MapPtr&,const algebra::Expr&,const algebra::Space&,
                       const EnvironmentResolver&,const ExternalEvolution& = {},bool export_selected=false,
                       const SolveOptions& options = {});
} // namespace hb::execution
