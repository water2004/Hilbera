#pragma once
#include "execution/model_plan.hpp"
#include "execution/density_coordinates.hpp"

namespace hb { class LinearFlow; }

namespace hb::execution {

// A single interface for arbitrary linear density actions. A selection changes
// storage for this application only; it never narrows the model's endpoints.
class DensityPlan : public std::enable_shared_from_this<DensityPlan> {
public:
    const ContextRef context;
    const DensityCoordinatesPtr coordinates;
    const std::vector<algebra::Expr> ownership_terms;
    DensityPlan(std::shared_ptr<Context> context,DensityCoordinatesPtr coordinates,
                std::vector<algebra::Expr> ownership_terms = {})
        :context(std::move(context)),coordinates(std::move(coordinates)),ownership_terms(std::move(ownership_terms)){}
    virtual ~DensityPlan()=default;
    virtual Array apply(const Array& value,const Options& options)=0;
    virtual Array matrix(const Options& options);
    virtual std::vector<std::size_t> propagation_dimensions()const{return {coordinates->size};}
    virtual std::string strategy()const{return "general";}
    virtual std::size_t storage_bytes()const{return 0;}
    virtual std::map<std::string,std::size_t> diagnostics()const{return {}; }
};
std::shared_ptr<DensityPlan> prepare_density(std::shared_ptr<Kernel> kernel,
                     DensityCoordinatesPtr coordinates,const std::vector<Index>&silent={});
std::shared_ptr<DensityPlan> prepare_density(std::shared_ptr<PreparedModel> model,
                     DensityCoordinatesPtr coordinates,const std::vector<Index>&silent={});
std::shared_ptr<DensityPlan> prepare_density(std::shared_ptr<PreparedModel> model,
                     CoordinatePtr positions,const std::vector<Index>&silent={});

std::shared_ptr<LinearFlow> density_feed(const std::shared_ptr<Runtime>& runtime,std::size_t size,
                                       const structure::SparseModes& modes);
std::pair<std::size_t,std::size_t> density_cache_info(const std::shared_ptr<Context>& context);
} // namespace hb::execution
