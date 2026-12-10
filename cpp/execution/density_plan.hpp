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
    Array apply(const Array& value,const Options& options);
    Array matrix(const Options& options);
    virtual std::vector<std::size_t> propagation_dimensions()const{return {coordinates->size};}
    virtual std::string strategy()const{return "general";}
    virtual std::size_t storage_bytes()const{return 0;}
    virtual std::map<std::string,std::size_t> diagnostics()const{return {}; }
    // Cache accounting follows actual strong numerical owners. The lists are
    // assembled only when a plan is retained, never on a numerical action.
    virtual void retained_kernels(std::vector<std::shared_ptr<Kernel>>&)const{}
    virtual void retained_models(std::vector<std::shared_ptr<PreparedModel>>&)const{}
    // A cached plan already pays for this selection and its geometry. A new
    // result then adds only its numerical values, not another coordinate table.
    bool retains_coordinates() const noexcept { return !cache_.expired(); }
protected:
    virtual Array apply_impl(const Array& value,const Options& options)=0;
    virtual Array matrix_impl(const Options& options);
private:
    friend struct DensityPlanCache;
    std::weak_ptr<DensityPlanCache> cache_;
    std::size_t cached_bytes_=0,cache_metadata_bytes_=0;
    void update_storage();
};
std::shared_ptr<DensityPlan> prepare_density(std::shared_ptr<Kernel> kernel,
                     DensityCoordinatesPtr coordinates,const std::vector<Index>&silent={});
std::shared_ptr<DensityPlan> prepare_density(std::shared_ptr<PreparedModel> model,
                     DensityCoordinatesPtr coordinates,const std::vector<Index>&silent={});
std::shared_ptr<DensityPlan> prepare_density(std::shared_ptr<PreparedModel> model,
                     CoordinatePtr positions,const std::vector<Index>&silent={});

std::shared_ptr<LinearFlow> density_feed(const std::shared_ptr<Runtime>& runtime,std::size_t size,
                                       const structure::SparseModes& modes);
std::pair<std::size_t,std::size_t> density_cache_info(const std::shared_ptr<Context>& context,bool refresh=true);
} // namespace hb::execution
