#include "algebra/models.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>

namespace hb::algebra {
namespace {
std::uint64_t next_model_id() { static std::atomic<std::uint64_t> id{1}; return id.fetch_add(1, std::memory_order_relaxed); }
std::size_t mix(std::size_t h, std::size_t value) { return h ^ (value + std::size_t(0x9e3779b97f4a7c15ULL) + (h << 6) + (h >> 2)); }
std::vector<Expr> instrument_terms(const InstrumentPtr& instrument) {
    std::vector<Expr> values;
    for (const auto& group : instrument->groups) values.insert(values.end(), group.begin(), group.end());
    return values;
}
struct Hint { Space space; bool declared = false; };
Hint source_hint(const MapPtr&);
bool preserves_space(const MapPtr& map) {
    if (map->kind == "scale") return preserves_space(map->children[0]);
    if (map->kind == "compose" || map->kind == "add" || map->kind == "subtract")
        return std::all_of(map->children.begin(), map->children.end(), preserves_space);
    return map->kind == "identity" || map->kind == "evolution";
}
Hint source_hint(const MapPtr& map) {
    if (!map->source.is_empty()) return {map->source, true};
    const auto& kind = map->kind;
    if (kind == "scale") return source_hint(map->children[0]);
    if (kind == "evolution") return {dynamics_space(map->interval->model), false};
    if (kind == "kraus" || kind == "bilateral") return {kraus_source(map->amplitudes), false};
    if (kind == "instrument") return {map->instrument->source.is_empty() ? kraus_source(instrument_terms(map->instrument)) : map->instrument->source, false};
    if (kind == "compose") {
        auto hint = source_hint(map->children[1]);
        if (hint.declared || !preserves_space(map->children[1])) return hint;
        auto left = source_hint(map->children[0]);
        return left.space.is_empty() ? hint : left;
    }
    if (kind == "add" || kind == "subtract") {
        auto left = source_hint(map->children[0]), right = source_hint(map->children[1]);
        if (left.declared || right.declared) {
            if (!left.declared) return right;
            if (!right.declared) return left;
            return left.space == right.space ? left : Hint{};
        }
        if (left.space.is_empty()) return right;
        if (right.space.is_empty()) return left;
        if (left.space == right.space) return left;
    }
    return {};
}
std::optional<std::pair<Space,Space>> declared_endpoints(const MapPtr& map) {
    if (!map->source.is_empty()) {
        const auto bound = bind_map(map,map->source);
        return std::make_pair(bound->source,bound->target);
    }
    if (!map->target.is_empty()) return {};
    if (map->kind == "scale") return declared_endpoints(map->children[0]);
    std::pair<Space,Space> result;
    if (map->kind == "kraus" || map->kind == "bilateral") result = kraus_endpoints(map->amplitudes);
    else if (map->kind == "instrument") result = {map->instrument->source,map->instrument->target};
    else return {};
    return result.first.is_empty() ? std::optional<std::pair<Space,Space>>{} : result;
}
std::shared_ptr<Map> result_map(std::string kind,const Space& source,const Space& target,
                               std::vector<MapPtr> children = {}) {
    auto out=std::make_shared<Map>();
    out->kind=std::move(kind);out->source=source;out->target=target;
    out->children=std::move(children);out->bound=true;out->id=next_model_id();
    return out;
}
MapPtr local_map(const MapPtr& inner,const Space& source,const Space& target) {
    const auto occurrence=map_occurrence(inner->source,inner->target,source,target);
    const auto a=section_layout(source,occurrence.source);
    const auto b=section_layout(occurrence.target,occurrence.destination);
    MapPtr part=inner;
    if(a.support!=inner->source || b.support!=inner->target) {
        auto local=result_map("local",a.support,b.support,{inner});
        local->local_source=inner->source;local->local_target=inner->target;
        local->spectator=occurrence.source.spectator;
        local->input_axes=a.axes;local->output_axes=b.axes;
        part=std::move(local);
    }
    // A finite local map acts on its declared section.  The complement is
    // zero, unlike exponentiating a generator extended by zero.  Inclusion
    // amplitudes retain every coherent pair in the common spectator space.
    if(a.support!=source) {
        auto restrict=result_map("kraus",source,a.support);
        restrict->amplitudes={adjoint_expression(inclusion_expression(source,a.support))};
        part=result_map("compose",source,part->target,{part,std::move(restrict)});
    }
    if(b.support!=occurrence.target) {
        auto inject=result_map("kraus",b.support,occurrence.target);
        inject->amplitudes={inclusion_expression(occurrence.target,b.support)};
        part=result_map("compose",source,occurrence.target,{std::move(inject),part});
    }
    return part;
}
MapPtr bind_impl(const MapPtr& map,const Space& source,const Space& target) {
    if (!map->source.is_empty() && map->source != source)
        return local_map(bind_map(map,map->source),source,target);
    if (map->bound) {
        if (!target.is_empty() && target != map->target) throw AlgebraError("requested target does not match this operator map's output space");
        return map;
    }
    const auto& kind=map->kind;
    if (kind == "identity") return result_map(kind,source,source);
    if (kind == "evolution") {
        const auto dynamics=bind_dynamics(map->interval->model,source);
        const auto silent=silent_channels(dynamics,map->interval->no_jump);
        if (map->interval->duration == 0 && !map->selection && !map->interval->adapter)
            return result_map("identity",source,source);
        auto out=result_map(kind,source,source);
        out->interval=map->interval;out->silent=silent;out->selection=map->selection;
        return out;
    }
    if (kind == "coordinates") {
        auto out=result_map(kind,source,map->target);
        out->coordinates=map->coordinates;out->selection=map->selection;
        return out;
    }
    if (kind == "kraus" || kind == "bilateral" || kind == "instrument") {
        const auto declared=map->target.is_empty() ? target : map->target;
        if (!target.is_empty() && target != declared) throw AlgebraError("requested target conflicts with the map's declared target");
        std::vector<Expr> amplitudes;
        Space output;
        if (kind == "kraus" || kind == "bilateral") {
            amplitudes=place_group(map->amplitudes,source,declared);output=amplitudes.front()->target;
        } else {
            const auto instrument=bind_instrument(map->instrument,source,declared);
            amplitudes=instrument->groups[map->outcome];output=instrument->target;
        }
        auto out=result_map(kind == "bilateral" ? "bilateral" : "kraus",source,output);
        out->amplitudes=std::move(amplitudes);out->selection=map->selection;
        return out;
    }
    if (kind == "scale") {
        const auto inner=bind_map(map->children[0],source,target);
        auto out=result_map(kind,source,inner->target,{inner});out->coefficient=map->coefficient;
        return out;
    }
    if (kind == "compose") {
        MapPtr right;
        try { right=bind_map(map->children[1],source); }
        catch(const AlgebraError&) {
            if(target.is_empty())throw;
            const auto intermediate=map_source_for(map->children[0],target);
            right=bind_map(map->children[1],source,intermediate);
        }
        const auto left=bind_map(map->children[0],right->target,target);
        if(left->kind=="identity")return right;
        if(right->kind=="identity")return left;
        return result_map(kind,source,left->target,{left,right});
    }
    if (kind == "add" || kind == "subtract") {
        auto right=bind_map(map->children[1],source,target),left=bind_map(map->children[0],source,target);
        if(left->target!=right->target)throw AlgebraError(kind=="add" ? "addition requires matching target Hilbert spaces" : "subtraction requires matching target Hilbert spaces");
        return result_map(kind,source,left->target,{left,right});
    }
    throw std::invalid_argument("unknown mathematical operator map operation");
}
}

DynamicsPtr make_dynamics(Space space,std::vector<Expr> coherent,std::vector<Expr> collapse) {
    if(!space.is_empty()) {
        for(auto& expr:coherent)expr=place_square(expr,space);
        for(auto& expr:collapse)expr=place_amplitude(expr,space);
    }
    auto result=std::make_shared<Dynamics>();
    result->space=std::move(space);result->coherent=std::move(coherent);result->collapse=std::move(collapse);result->id=next_model_id();
    for(const auto& expr:result->coherent)result->has_resident=result->has_resident||expr->has_resident;
    for(const auto& expr:result->collapse)result->has_resident=result->has_resident||expr->has_resident;
    return result;
}
DynamicsPtr bind_dynamics(const DynamicsPtr& model,const Space& space) {
    if(model->space==space)return model;
    {
        std::lock_guard lock(model->mutex);
        for(const auto& binding:model->bindings)if(binding.first==space)return binding.second;
    }
    auto result=make_dynamics(space,model->coherent,model->collapse);
    std::lock_guard lock(model->mutex);
    for(const auto& binding:model->bindings)if(binding.first==space)return binding.second;
    if(model->bindings.size()>=32)model->bindings.erase(model->bindings.begin());
    model->bindings.emplace_back(space,result);
    return result;
}
DynamicsPtr add_dynamics(const DynamicsPtr& left,const DynamicsPtr& right) {
    auto coherent=left->coherent,collapse=left->collapse;
    coherent.insert(coherent.end(),right->coherent.begin(),right->coherent.end());
    collapse.insert(collapse.end(),right->collapse.begin(),right->collapse.end());
    return make_dynamics(left->space==right->space ? left->space : Space{},std::move(coherent),std::move(collapse));
}
Space dynamics_space(const DynamicsPtr& model) {
    if(!model->space.is_empty())return model->space;
    auto terms=model->coherent;terms.insert(terms.end(),model->collapse.begin(),model->collapse.end());
    return common_space(terms);
}
Expr hamiltonian(const DynamicsPtr& model) {
    if(model->coherent.empty())return {};
    auto result=model->coherent.front();
    for(std::size_t i=1;i<model->coherent.size();++i)result=binary_expression("add",result,model->coherent[i]);
    return result;
}
bool equal_dynamics(const DynamicsPtr& a,const DynamicsPtr& b) {
    return a==b || (a && b && a->space==b->space && a->coherent==b->coherent && a->collapse==b->collapse);
}
std::size_t hash_dynamics(const DynamicsPtr& model) {
    auto hash=model->space.hash();
    for(const auto& e:model->coherent)hash=mix(hash,e->id);
    hash=mix(hash,53);
    for(const auto& e:model->collapse)hash=mix(hash,e->id);
    return hash;
}
std::vector<std::size_t> silent_channels(const DynamicsPtr& model,const std::vector<ChannelSelector>& selectors) {
    std::vector<std::size_t> selected;
    for(const auto& selector:selectors) {
        std::vector<std::size_t> matches;
        if(const auto* index=std::get_if<std::size_t>(&selector)) {
            if(*index<model->collapse.size())matches.push_back(*index);
        } else {
            try {
                const auto operand=place_amplitude(std::get<Expr>(selector),model->space)->operand;
                for(std::size_t i=0;i<model->collapse.size();++i)
                    if(*model->collapse[i]->operand==*operand)matches.push_back(i);
            } catch(const AlgebraError&) {}
        }
        if(matches.empty())throw std::invalid_argument("select a distinct collapse channel with a declared amplitude or its zero-based index");
        if(matches.size()>1)throw std::invalid_argument("amplitude occurs in multiple channels; select a distinct collapse channel by index");
        if(std::find(selected.begin(),selected.end(),matches[0])!=selected.end())throw std::invalid_argument("channel was selected twice; no_jump requires distinct collapse channels");
        selected.push_back(matches[0]);
    }
    std::sort(selected.begin(),selected.end());return selected;
}
std::pair<Space,Space> kraus_endpoints(const std::vector<Expr>& expressions) {
    if(expressions.empty())throw std::invalid_argument("a Kraus group needs at least one operator");
    const auto source=expressions.front()->source,target=expressions.front()->target;
    if(source.is_empty() || target.is_empty())return {};
    for(const auto& expr:expressions)if(expr->source!=source || expr->target!=target)return {};
    return {source,target};
}
Space kraus_source(const std::vector<Expr>& expressions) {
    auto endpoints=kraus_endpoints(expressions);
    return endpoints.first.is_empty() ? common_space(expressions) : endpoints.first;
}
InstrumentPtr make_instrument(std::vector<std::vector<Expr>> groups) {
    if(groups.empty())throw std::invalid_argument("an instrument needs at least one outcome");
    auto value=std::make_shared<Instrument>();value->groups=std::move(groups);value->id=next_model_id();
    for(const auto& group:value->groups) {
        if(group.empty())throw std::invalid_argument("a Kraus group needs at least one operator");
        for(const auto& expr:group)value->has_resident=value->has_resident||expr->has_resident;
    }
    const auto endpoints=kraus_endpoints(instrument_terms(value));value->source=endpoints.first;value->target=endpoints.second;
    return value;
}
InstrumentPtr bind_instrument(const InstrumentPtr& instrument,const Space& source,const Space& target) {
    if(instrument->source==source && (target.is_empty() || target==instrument->target))return instrument;
    {
        std::lock_guard lock(instrument->mutex);
        for(const auto& entry:instrument->bindings)
            if(entry.source==source && entry.target==target)return entry.value;
    }
    auto bound=place_group(instrument_terms(instrument),source,target);
    std::vector<std::vector<Expr>> groups;
    std::size_t index=0;
    for(const auto& group:instrument->groups) {
        groups.emplace_back(bound.begin()+index,bound.begin()+index+group.size());index+=group.size();
    }
    auto result=make_instrument(std::move(groups));
    {
        std::lock_guard lock(instrument->mutex);
        for(const auto& entry:instrument->bindings)
            if(entry.source==source && entry.target==target)return entry.value;
        if(instrument->bindings.size()==32)instrument->bindings.erase(instrument->bindings.begin());
        instrument->bindings.push_back({source,target,result});
    }
    return result;
}
IntervalPtr make_interval(DynamicsPtr model,double start,double duration,std::vector<ChannelSelector> selectors,
                          std::optional<double> rtol,std::optional<double> atol,std::optional<double> max_step,
                          std::vector<std::pair<double,double>> segments,std::shared_ptr<const StageMetadata> adapter) {
    if(!std::isfinite(start) || !std::isfinite(duration) || duration<0 || !std::isfinite(start+duration))
        throw std::invalid_argument("duration must be nonnegative with a finite end time");
    for(const auto value:{rtol,atol,max_step})if(value && (!std::isfinite(*value) || *value<=0))throw std::invalid_argument("solver tolerances and max_step must be positive");
    auto result=std::make_shared<EvolutionInterval>();
    result->model=std::move(model);result->start=start;result->duration=duration;result->no_jump=std::move(selectors);
    result->rtol=rtol;result->atol=atol;result->max_step=max_step;result->segments=std::move(segments);result->adapter=std::move(adapter);
    return result;
}
MapPtr make_map(std::string kind,std::vector<MapPtr> children,Space source,Space target,std::vector<Expr> amplitudes,
                InstrumentPtr instrument,std::size_t outcome,IntervalPtr interval,std::shared_ptr<const DenseLeaf> coordinates,
                ScalarValue coefficient,std::shared_ptr<const StageMetadata> selection) {
    auto out=std::make_shared<Map>();out->kind=std::move(kind);out->children=std::move(children);out->source=std::move(source);out->target=std::move(target);
    out->amplitudes=std::move(amplitudes);out->instrument=std::move(instrument);out->outcome=outcome;out->interval=std::move(interval);
    out->coordinates=std::move(coordinates);out->coefficient=coefficient;out->selection=std::move(selection);out->id=next_model_id();
    if(out->kind=="instrument" && (!out->instrument || out->outcome>=out->instrument->groups.size()))throw std::invalid_argument("instrument outcome is outside the ordered group table");
    if(out->kind=="kraus" && out->amplitudes.empty())throw std::invalid_argument("a Kraus group needs at least one operator");
    if(out->kind=="bilateral" && out->amplitudes.size()!=2)throw std::invalid_argument("a bilateral map needs its left factor and adjoint right factor");
    return out;
}
MapPtr combine_map(const std::string& kind,const MapPtr& a,const MapPtr& b) {
    auto aa=declared_endpoints(a),bb=declared_endpoints(b);Space source;
    if(aa && bb) {
        if(kind=="compose" && aa->first==bb->second)source=bb->first;
        else if(kind!="compose" && aa->first==bb->first && aa->second==bb->second)source=aa->first;
    }
    return make_map(kind,{a,b},source);
}
MapPtr scale_map(const MapPtr& map,ScalarValue coefficient) {
    if(!std::isfinite(coefficient.real()) || !std::isfinite(coefficient.imag()))throw std::invalid_argument("scalar coefficient must be finite");
    return coefficient==ScalarValue(1.) ? map : make_map("scale",{map},{},{},{},{},0,{},{},coefficient);
}
Space map_input_space(const MapPtr& map,const Space& requested) {
    const auto hint=source_hint(map);
    if(hint.declared && (requested.is_empty() || requested==hint.space))return hint.space;
    if(!requested.is_empty())return requested;
    if(!map->target.is_empty())return map_source_for(map,map->target);
    if(hint.space.is_empty())throw AlgebraError("operator map needs a joint source space; pass space=");
    return hint.space;
}
Space map_source_for(const MapPtr& map,const Space& target) {
    if(!map->source.is_empty()) {
        auto inner=bind_map(map,map->source);
        if(target==inner->target)return inner->source;
        return map_occurrence(inner->target,inner->source,target).target;
    }
    const auto& kind=map->kind;
    if(kind=="scale")return map_source_for(map->children[0],target);
    if(kind=="identity" || kind=="evolution")return target;
    if(kind=="compose")return map_source_for(map->children[1],map_source_for(map->children[0],target));
    if(kind=="add" || kind=="subtract") {
        Space candidate;
        std::vector<Space> candidates;
        for(const auto& child:map->children)try { candidates.push_back(map_source_for(child,target)); }
            catch(const AlgebraError&) {}
        for(const auto& current:candidates) {
            if(candidate.is_empty())candidate=current;
            else if(candidate!=current)throw AlgebraError("operator map has no unique source for this rhs; pass space=");
        }
        if(!candidate.is_empty())return candidate;
        throw AlgebraError("operator map has no unique source for this rhs; pass space=");
    }
    auto expressions=kind=="instrument" ? instrument_terms(map->instrument) : map->amplitudes;
    for(auto& expression:expressions)expression=adjoint_expression(expression);
    return place_group(expressions,target).front()->target;
}
MapPtr bind_map(const MapPtr& map,const Space& source,const Space& target) {
    if(source.is_empty())throw AlgebraError("operator map needs a joint source space; pass space=");
    {
        std::lock_guard lock(map->mutex);
        for(const auto& binding:map->bindings)if(binding.source==source && binding.target==target)return binding.value;
    }
    auto out=bind_impl(map,source,target);
    if(!target.is_empty() && out->target!=target)throw AlgebraError("requested target does not match this operator map's output space");
    // Extending an already-bound view creates a local node whose child is this
    // view. Keeping that extension strongly on its child would close a native
    // ownership cycle. Original models may own their independent bound views.
    if(out!=map && !map->bound) {
        std::lock_guard lock(map->mutex);
        // A callback cannot run here; a concurrent identical preparation may
        // have completed while the pure mathematical analysis ran unlocked.
        for(const auto& binding:map->bindings)if(binding.source==source && binding.target==target)return binding.value;
        if(map->bindings.size()>=32)map->bindings.erase(map->bindings.begin());
        map->bindings.push_back({source,target,out});
    }
    return out;
}

} // namespace hb::algebra
