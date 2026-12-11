#include "structure/map_analysis.hpp"
#include "structure/lindblad.hpp"

#include <algorithm>
#include <unordered_map>

namespace hb::structure {
using namespace algebra;
namespace {

struct Factor {
    MapPtr local;
    Space spectator = Space::unit();
};

class MapTensorReader {
    ProofBudget budget;
    std::unordered_map<std::uint64_t, Factor> saved;

    Space common_spectator(const Space& a,const Space& b) {
        auto left=factors(a),right=factors(b);std::vector<Space> common;
        budget.spend(left.size()*right.size());
        for(const auto& part:left)
            if(std::find(right.begin(),right.end(),part)!=right.end())common.push_back(part);
        return tensor_product(common);
    }

    Factor visit(const MapPtr& map) {
        const auto& kind=map->kind;
        if(kind=="identity")
            return {bind_map(make_map("identity",{},Space::unit()),Space::unit()),map->source};
        if(kind=="local") {
            // A sector projection is not an identity spectator. The bound
            // algebra already represents those with explicit inclusions.
            if(map->spectator.is_empty() ||
               tensor_product({map->local_source,map->spectator})!=map->source ||
               tensor_product({map->local_target,map->spectator})!=map->target)return {map};
            auto inner=read(map->children.at(0));
            inner.spectator=tensor_product({inner.spectator,map->spectator});
            return inner;
        }
        if(kind=="scale") {
            auto inner=read(map->children.at(0));
            if(inner.spectator.is_unit())return {map};
            return {bind_map(scale_map(inner.local,map->coefficient),inner.local->source,inner.local->target),inner.spectator};
        }
        if(kind=="add" || kind=="subtract" || kind=="compose") {
            auto left=read(map->children.at(0)),right=read(map->children.at(1));
            auto spectator=common_spectator(left.spectator,right.spectator);
            if(spectator.is_unit())return {map};
            auto source=tensor_quotient(map->source,spectator);
            auto target=tensor_quotient(map->target,spectator);
            auto middle=kind=="compose" ? tensor_quotient(map->children[1]->target,spectator) : source;
            auto a=bind_map(left.local,middle,target);
            auto b=bind_map(right.local,source,kind=="compose"?middle:target);
            return {bind_map(combine_map(kind,a,b),source,target),spectator};
        }
        if(map->source!=map->target)return {map};
        if(kind=="kraus" || kind=="bilateral") {
            for(const auto& amplitude:map->amplitudes)if(amplitude->has_callback)return {map};
            budget.spend(map->amplitudes.size());
            if(auto terms=local_terms(map->source,{},map->amplitudes)) {
                auto local=make_map(kind,{},terms->space,terms->space,terms->channels,
                                    {},0,{},{},1.,map->selection);
                return {bind_map(local,terms->space),tensor_quotient(map->source,terms->space)};
            }
        }
        if(kind=="evolution") {
            // Opaque external implementations have their own domain contract;
            // do not silently call one on a different system. Native scalar
            // callbacks can also observe invocation counts, so leave them in
            // the existing path rather than treating them as pure symbols.
            if(map->interval->adapter)return {map};
            const auto model=bind_dynamics(map->interval->model,map->source);
            for(const auto* group:{&model->coherent,&model->collapse})
                for(const auto& expression:*group)if(expression->has_callback)return {map};
            budget.spend(model->coherent.size()+model->collapse.size());
            if(auto terms=local_terms(map->source,model->coherent,model->collapse)) {
                auto local_model=make_dynamics(terms->space,terms->coherent,terms->channels);
                std::vector<ChannelSelector> silent;
                for(auto index:map->silent)silent.emplace_back(index);
                const auto& interval=*map->interval;
                auto local_interval=make_interval(local_model,interval.start,interval.duration,std::move(silent),
                    interval.rtol,interval.atol,interval.max_step,interval.segments);
                auto local=make_map("evolution",{},terms->space,terms->space,{}, {},0,
                                    std::move(local_interval),{},1.,map->selection);
                return {bind_map(local,terms->space),tensor_quotient(map->source,terms->space)};
            }
        }
        return {map};
    }

public:
    MapTensorReader() { budget.entries=4096;budget.work=1u<<18; }

    Factor read(const MapPtr& map) {
        budget.spend();
        if(auto found=saved.find(map->id);found!=saved.end())return found->second;
        {
            std::lock_guard lock(map->mutex);
            if(map->tensor_factor_checked)
                return map->tensor_factor ? Factor{map->tensor_factor->local,map->tensor_factor->spectator} : Factor{map};
        }
        ProofFrame frame(budget);
        auto result=visit(map);
        std::shared_ptr<const MapTensorFactor> proof;
        if(!result.spectator.is_unit()) {
            // Check the entire endpoints, not just their dimensions or the
            // factors touched by an input. A proof remains valid for all RHS.
            if(tensor_product({result.local->source,result.spectator})!=map->source ||
               tensor_product({result.local->target,result.spectator})!=map->target)
                throw AlgebraError("map tensor-factor proof has incompatible endpoints");
            auto factored=bind_map(result.local,map->source,map->target);
            if(factored->kind!="local")throw AlgebraError("map tensor-factor proof did not produce a tensor extension");
            proof=std::make_shared<MapTensorFactor>(MapTensorFactor{result.local,result.spectator,std::move(factored)});
        }
        {
            std::lock_guard lock(map->mutex);
            if(!map->tensor_factor_checked){map->tensor_factor=std::move(proof);map->tensor_factor_checked=true;}
            result=map->tensor_factor ? Factor{map->tensor_factor->local,map->tensor_factor->spectator} : Factor{map};
        }
        budget.storage(saved.size()+1);saved.emplace(map->id,result);
        return result;
    }
};
} // namespace

std::shared_ptr<const MapTensorFactor> map_tensor_factor(const MapPtr& map) {
    if(!map || !map->bound)throw std::invalid_argument("map structure analysis requires resolved mathematical endpoints");
    {
        std::lock_guard lock(map->mutex);
        if(map->tensor_factor_checked)return map->tensor_factor;
    }
    // UNIT has no nontrivial independent spectator to remove.
    if(!map->source.is_unit()&&!map->target.is_unit()) {
        try {MapTensorReader{}.read(map);}
        catch(const Unproved&) { /* The unchanged mathematical map remains usable. */ }
    }
    std::lock_guard lock(map->mutex);map->tensor_factor_checked=true;return map->tensor_factor;
}

} // namespace hb::structure
