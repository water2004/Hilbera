#include "algebra/placement.hpp"
#include <algorithm>
#include <functional>
#include <iterator>
#include <unordered_map>
#include <unordered_set>

namespace hb::algebra {
namespace {
template<class T> void append_unique(std::vector<T>& result, const T& item) {
    if (std::find(result.begin(), result.end(), item) == result.end()) result.push_back(item);
}
template<class T> void extend_unique(std::vector<T>& result, const std::vector<T>& more) {
    for (const auto& value : more) append_unique(result, value);
}
Identities unite(const Identities& a, const Identities& b) {
    Identities out;
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}
bool disjoint(const Identities& a, const Identities& b) {
    auto i = a.begin(), j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i == *j) return false;
        if (*i < *j) ++i; else ++j;
    }
    return true;
}
Space replacement_space(const Space& source, const Space& target, const Space& joint) {
    const auto spectator = tensor_quotient(joint, source);
    if (spectator.is_empty()) return {};
    try { return tensor_product({target, spectator}); }
    catch (const AlgebraError&) { return {}; }
}
std::vector<Space> output_layouts(const std::vector<Space>& domains,
                                const std::vector<Space>& ranges, const Space& source) {
    std::vector<Space> output;
    for (const auto& domain : domains) {
        if (domain == source) extend_unique(output, ranges);
        else {
            append_unique(output, source);
            for (const auto& target : ranges) {
                const auto replacement = replacement_space(domain, target, source);
                if (!replacement.is_empty()) append_unique(output, replacement);
            }
        }
    }
    return output;
}
std::vector<Space> destination_layouts(const Space& domain, const Space& source,
                                     const Space& destination, const Space& local_target = {}) {
    if (source.kind() != SpaceKind::tensor || destination.kind() != SpaceKind::tensor) return {};
    auto touched = domain.identities();
    if (!local_target.is_empty()) touched = unite(touched, local_target.identities());
    std::vector<Space> result;
    bool changed = false, replacement = false;
    for (const auto& part : factors(source)) {
        if (disjoint(part.identities(), touched)) result.push_back(part);
        else changed = true;
    }
    for (const auto& part : factors(destination)) {
        if (!disjoint(part.identities(), touched)) { result.push_back(part); replacement = true; }
    }
    if (!changed || !replacement) return {};
    try { return {tensor_product(result)}; }
    catch (const AlgebraError&) { return {}; }
}
Space independent_middle(const Expr& left, const Expr& right, const Space& source, const Space& target) {
    if (source.kind() != SpaceKind::tensor || target.kind() != SpaceKind::tensor) return {};
    const auto lhs = operand_identities(left), rhs = operand_identities(right);
    if (!disjoint(lhs, rhs)) return {};
    auto before = factors(source), after = factors(target);
    auto both = before; both.insert(both.end(), after.begin(), after.end());
    for (const auto& factor : both)
        if (!disjoint(factor.identities(), lhs) && !disjoint(factor.identities(), rhs)) return {};
    std::vector<Space> result;
    for (const auto& part : before) if (disjoint(part.identities(), rhs)) result.push_back(part);
    for (const auto& part : after) if (!disjoint(part.identities(), rhs)) result.push_back(part);
    try { return tensor_product(result); }
    catch (const AlgebraError&) { return {}; }
}
using Endpoints = std::pair<std::vector<Space>, std::vector<Space>>;
Endpoints local_endpoints(const Expr& expr) {
    if (!expr->open()) return {{expr->source}, {expr->target}};
    if (expr->operation == "scale") return local_endpoints(expr->children[1]);
    if (expr->operation == "add" || expr->operation == "compose") {
        auto [a,b] = local_endpoints(expr->children[0]);
        auto [c,d] = local_endpoints(expr->children[1]);
        if (!a.empty() && !c.empty()) {
            if (expr->operation == "add") { extend_unique(a,c); extend_unique(b,d); return {a,b}; }
            if (a.size() == 1 && a == d) return {c,b};
        }
    }
    return {};
}
Expr extend(const Expr& expr, const Space& source, const Space& target,
            const Section& src, const Section& dst) {
    if (expr->source == source && expr->target == target) return expr;
    const auto before = section_layout(source, src), after = section_layout(target, dst);
    if (source == target && source == before.support && target == after.support &&
        expr->endomorphism() && !before.axes.empty()) return tensor_lift(expr, source, before.axes);
    if (source == target && source.kind() == SpaceKind::tensor) {
        const auto active_ids = unite(expr->source.identities(), expr->target.identities());
        const auto leaves = factors(source);
        std::vector<std::size_t> active_axes;
        std::vector<Space> active_parts, rest_parts;
        for (std::size_t i=0; i<leaves.size(); ++i) {
            if (disjoint(leaves[i].identities(), active_ids)) rest_parts.push_back(leaves[i]);
            else { active_parts.push_back(leaves[i]); active_axes.push_back(i); }
        }
        if (!active_axes.empty() && active_axes.size() < leaves.size()) {
            const auto active = tensor_product(active_parts), rest = tensor_product(rest_parts);
            const auto remaining = tensor_quotient(before.spectator, rest);
            if (!remaining.is_empty()) {
                auto inner = extend(expr, active, active, {expr->source, remaining}, {expr->target, remaining});
                return tensor_lift(inner, source, active_axes);
            }
        }
    }
    auto result = before.spectator.is_unit() ? expr : tensor_expression(expr, identity_expression(before.spectator));
    if (after.support != target) result = binary_expression("compose", inclusion_expression(target, after.support), result);
    if (before.support != source) result = binary_expression("compose", result, adjoint_expression(inclusion_expression(source, before.support)));
    return result;
}
struct Query {
    std::uint64_t id;
    Space source, target, hint;
    bool operator==(const Query& q) const { return id == q.id && source == q.source && target == q.target && hint == q.hint; }
};
struct QueryHash {
    std::size_t operator()(const Query& q) const {
        auto hash = std::hash<std::uint64_t>{}(q.id);
        for (const auto& space : {q.source,q.target,q.hint}) hash ^= space.hash()+0x9e3779b9+(hash<<6)+(hash>>2);
        return hash;
    }
};
using Pair = std::pair<Space,Space>;
class Resolver {
    std::unordered_map<Query,std::vector<Expr>,QueryHash> memo_;
    std::unordered_map<std::uint64_t,std::vector<Pair>> scopes_;
    std::size_t work_ = 0;
    std::vector<Space> outputs(const Expr& expr, const Space& source, const Space& hint = {}) {
        std::vector<Space> result;
        if (expr->open()) for (const auto& bound : bindings(expr,source,{},hint)) append_unique(result,bound->target);
        else if (expr->target.is_unit())
            for (const auto& occurrence : map_occurrences(expr->source,Space::unit(),source)) append_unique(result,occurrence.target);
        else {
            result = output_layouts({expr->source},{expr->target},source);
            if (!hint.is_empty()) extend_unique(result,destination_layouts(expr->source,source,hint,expr->target));
        }
        return result;
    }
    std::vector<Space> contracted_middles(const std::vector<Space>& domains, const Space& middle, const Space& source) {
        std::vector<Space> result;
        for (const auto& domain : domains) try {
            const auto section = selected_section(domain, source);
            if (section) append_unique(result,tensor_product({middle,section->spectator}));
        } catch (const AlgebraError&) {}
        return result;
    }
    std::vector<Expr> composition(const Expr& left, const Expr& right,
                                  const Space& source, const Space& target, const Space& hint) {
        if (left->operation == "identity" && left->source == target) return bindings(right,source,target,hint);
        if (right->operation == "identity" && right->source == source) return bindings(left,source,target,hint);
        auto [left_sources,ranges] = local_endpoints(left);
        auto [domains,right_targets] = local_endpoints(right);
        std::vector<Expr> result;
        std::vector<Space> middles;
        if (left_sources.size() == 1 && left_sources == right_targets) {
            const auto middle = left_sources[0];
            if (target.is_empty()) {
                auto destinations = output_layouts(domains,ranges,source);
                if (!hint.is_empty()) for (const auto& domain : domains)
                    extend_unique(destinations,destination_layouts(domain,source,hint));
                for (const auto& destination : destinations) {
                    auto choices = composition(left,right,source,destination,hint);
                    result.insert(result.end(),choices.begin(),choices.end());
                }
                return result;
            }
            middles = contracted_middles(domains,middle,source);
            if (!target.is_unit()) extend_unique(middles,contracted_middles(ranges,middle,target));
        } else {
            const auto destination = target.is_empty() ? hint : target;
            if (target.is_empty() || target.is_unit()) {
                for (const auto& b : bindings(right,source,{},destination))
                    for (const auto& a : bindings(left,b->target,target,destination)) result.push_back(bound_binary("compose",a,b));
                return result;
            }
            const auto proven = independent_middle(left,right,source,target);
            if (!proven.is_empty()) middles = {proven};
            else {
                middles = outputs(right,source,target);
                extend_unique(middles,outputs(adjoint_expression(left),target,source));
            }
        }
        for (const auto& middle : middles)
            for (const auto& b : bindings(right,source,middle))
                for (const auto& a : bindings(left,middle,target)) result.push_back(bound_binary("compose",a,b));
        return result;
    }
    std::vector<Expr> candidates(const Expr& expr, const Space& source, Space target, const Space& hint) {
        std::vector<Expr> result;
        if (!expr->open()) {
            std::vector<Space> seen;
            for (const auto& occurrence : map_occurrences(expr->source,expr->target,source,target)) {
                append_unique(seen,occurrence.target);
                result.push_back(extend(expr,source,occurrence.target,occurrence.source,occurrence.destination));
            }
            if (target.is_empty() && !hint.is_empty() && hint != source)
                for (const auto& output : destination_layouts(expr->source,source,hint,expr->target))
                    if (std::find(seen.begin(),seen.end(),output) == seen.end())
                        for (const auto& occurrence : map_occurrences(expr->source,expr->target,source,output))
                            result.push_back(extend(expr,source,output,occurrence.source,occurrence.destination));
            return result;
        }
        if (target.is_empty() && hint.is_empty() && square_only(expr)) target = source;
        const auto& args = expr->children;
        if (expr->operation == "compose") {
            if (target == source && square_only(expr)) {
                for (const auto& group : groups(args,source,source)) result.push_back(bound_binary("compose",group[0],group[1]));
            } else result = composition(args[0],args[1],source,target,hint);
        } else if (expr->operation == "add") {
            for (const auto& group : groups(args,source,target,hint)) result.push_back(bound_binary("add",group[0],group[1]));
        } else if (expr->operation == "scale") {
            for (const auto& bound : bindings(args[1],source,target,hint)) result.push_back(make_expression("scale",{args[0],bound},source,bound->target));
        } else if (expr->operation == "dag") result = bindings(adjoint_expression(args[0]),source,target,hint);
        else if (expr->operation == "power") {
            if (target.is_empty() || target == source)
                for (const auto& bound : bindings(args[0],source,source))
                    result.push_back(make_expression("power",{bound},source,source,false,{},expr->integer));
        } else throw AlgebraError("unsupported contextual operation: " + expr->operation);
        return result;
    }
public:
    std::vector<Expr> bindings(const Expr& expr, const Space& source, const Space& target = {}, const Space& hint = {}) {
        const Query query{expr->id,source,target,hint};
        if (auto it=memo_.find(query);it!=memo_.end()) return it->second;
        // The budget bounds pathological ambiguity work, never changes a map.
        if (++work_ > 262144) throw AlgebraError("linear endpoint analysis exceeded its ambiguity budget; declare complete endpoints");
        auto result = candidates(expr,source,target,hint);
        memo_.emplace(query,result);
        return result;
    }
    std::vector<std::vector<Expr>> groups(const std::vector<Expr>& terms, const Space& source,
                                        Space target = {}, const Space& hint = {}) {
        std::vector<Expr> unique;
        for (const auto& term : terms) append_unique(unique,term);
        if (target.is_empty() && hint.is_empty() && std::all_of(unique.begin(),unique.end(),square_only)) target=source;
        if (target.is_empty()) {
            std::vector<Space> destinations;
            for (const auto& term : unique) extend_unique(destinations,outputs(term,source,hint));
            std::vector<std::vector<Expr>> result;
            for (const auto& output : destinations) {
                auto choices = groups(terms,source,output);
                result.insert(result.end(),choices.begin(),choices.end());
            }
            return result;
        }
        std::unordered_map<std::uint64_t,std::vector<Expr>> choices;
        for (const auto& term : unique) {
            auto values = bindings(term,source,target);
            if (values.empty()) return {};
            choices.emplace(term->id,std::move(values));
        }
        std::vector<Expr> first;
        for (const auto& term : terms) first.push_back(choices.at(term->id)[0]);
        std::vector<std::vector<Expr>> result{first};
        for (const auto& term : unique) if (choices.at(term->id).size() > 1) {
            for (std::size_t i=0;i<terms.size();++i) if (terms[i] == term) first[i] = choices.at(term->id)[1];
            result.push_back(std::move(first));
            break;
        }
        return result;
    }
    std::vector<Space> edge_scopes(const Expr& expr, bool source) {
        if (!expr->open()) return expr->scoped ? std::vector<Space>{source ? expr->source : expr->target} : std::vector<Space>{};
        const auto& args=expr->children;
        if (expr->operation == "compose") return edge_scopes(args[source ? 1 : 0],source);
        if (expr->operation == "scale") return edge_scopes(args[1],source);
        if (expr->operation == "dag") return edge_scopes(args[0],!source);
        if (expr->operation == "power") return edge_scopes(args[0],source);
        if (expr->operation == "add") { auto result=edge_scopes(args[0],source);extend_unique(result,edge_scopes(args[1],source));return result; }
        return {};
    }
    std::vector<Pair> scopes(const Expr& expr) {
        if (auto it=scopes_.find(expr->id);it!=scopes_.end()) return it->second;
        std::vector<Pair> result;
        if (!expr->open()) { if (expr->scoped) result.emplace_back(expr->source,expr->target); }
        else {
            const auto& args=expr->children;
            if (expr->operation == "add") { result=scopes(args[0]);extend_unique(result,scopes(args[1])); }
            else if (expr->operation == "compose") {
                const auto left=args[0],right=args[1];
                for (const auto& input:edge_scopes(right,true)) for (const auto& output:edge_scopes(left,false)) append_unique(result,Pair{input,output});
                for (const auto& [outer,middle]:scopes(right)) {
                    if (square_only(left)) append_unique(result,Pair{outer,middle});
                    else for (const auto& bound:bindings(left,middle)) append_unique(result,Pair{outer,bound->target});
                }
                const auto reversed=adjoint_expression(right);
                for (const auto& [middle,outer]:scopes(left)) {
                    if (square_only(reversed)) append_unique(result,Pair{middle,outer});
                    else for (const auto& bound:bindings(reversed,middle)) append_unique(result,Pair{bound->target,outer});
                }
            } else if (expr->operation == "dag") {
                for (const auto& [s,t]:scopes(args[0])) append_unique(result,Pair{t,s});
            } else if (expr->operation == "scale" || expr->operation == "power") result=scopes(args[expr->operation == "scale" ? 1 : 0]);
            else throw AlgebraError("unsupported contextual operation: " + expr->operation);
        }
        scopes_.emplace(expr->id,result);
        return result;
    }
};
template<class T,class F> T unique_binding(const std::vector<T>& candidates,F output) {
    if (candidates.empty()) throw Absent("operator has no placement with complete local endpoints in the declared Hilbert space");
    if (candidates.size()>1) {
        if (output(candidates[0]) != output(candidates[1])) throw AlgebraError("ambiguous space placement; operator can also replace a tensor factor; specify target=");
        throw AlgebraError("ambiguous linear-map endpoints; specify the complete source and target");
    }
    return candidates[0];
}
Expr product_node(const Expr& left,const Expr& right) {
    if (!left->open() && left->source == right->target) {
        auto node=bound_binary("compose",left,right);
        return left->scoped || right->scoped ? with_scope(node) : node;
    }
    return make_expression("compose",{left,right},{},{});
}
Expr join_composable(const Expr& left,const Expr& right) {
    const auto [sources,unused1]=local_endpoints(left);
    const auto [unused2,targets]=local_endpoints(right);
    if (sources.size()==1 && sources==targets) return product_node(left,right);
    Expr coefficient,joined;
    if (left->open() && left->operation=="scale") { coefficient=left->children[0];joined=join_composable(left->children[1],right); }
    else if (right->open() && right->operation=="scale") { coefficient=right->children[0];joined=join_composable(left,right->children[1]); }
    if (coefficient) return joined ? make_expression("scale",{coefficient,joined},joined->source,joined->target,joined->scoped) : Expr{};
    if (left->open() && left->operation=="compose") {
        joined=join_composable(left->children[1],right);
        if (joined) return product_node(left->children[0],joined);
    } else if (right->open() && right->operation=="compose") {
        joined=join_composable(left,right->children[0]);
        if (joined) return product_node(joined,right->children[1]);
    }
    return {};
}
} // namespace

std::optional<Section> selected_section(const Space& local,const Space& ambient) {
    auto spectator=common_contexts(local,ambient,local.identities());
    return spectator.is_empty() ? std::optional<Section>{} : Section{local,spectator};
}
SectionLayout section_layout(const Space&,const Section& section) {
    auto support=section.space();
    const auto leaves=factors(support);
    std::vector<std::size_t> axes;
    for (const auto& part:factors(section.local)) {
        const auto it=std::find(leaves.begin(),leaves.end(),part);
        if (it==leaves.end()) throw AlgebraError("local section is not a complete independent factor");
        axes.push_back(static_cast<std::size_t>(it-leaves.begin()));
    }
    return {support,std::move(axes),section.spectator};
}
std::optional<std::pair<Section,Section>> map_sections(const Space& source,const Space& target,
                                                    const Space& ambient_source,const Space& ambient_target) {
    const auto active=unite(source.identities(),target.identities());
    const auto before=common_contexts(source,ambient_source,active),after=common_contexts(target,ambient_target,active);
    if (before.is_empty() || after.is_empty()) return {};
    const auto spectator=intersection_space(before,after);
    if (spectator.is_empty()) return {};
    return std::make_pair(Section{source,spectator},Section{target,spectator});
}
std::vector<MapOccurrence> map_occurrences(const Space& local_source,const Space& local_target,
                                         const Space& source,const Space& target) {
    if (local_source==source && (target.is_empty() || local_target==target))
        return {{local_target,{local_source,Space::unit()},{local_target,Space::unit()}}};
    std::vector<Space> outputs;
    if (target.is_empty() && (local_source.is_unit() || local_target.is_unit())) {
        auto output=replacement_space(local_source,local_target,source);
        if (!output.is_empty()) outputs.push_back(output);
    } else outputs=target.is_empty() ? output_layouts({local_source},{local_target},source) : std::vector<Space>{target};
    std::vector<MapOccurrence> result;
    for (const auto& output:outputs) try {
        const auto sections=map_sections(local_source,local_target,source,output);
        if (sections) result.push_back({output,sections->first,sections->second});
    } catch (const AlgebraError&) {}
    return result;
}
MapOccurrence map_occurrence(const Space& local_source,const Space& local_target,const Space& source,const Space& target) {
    return unique_binding(map_occurrences(local_source,local_target,source,target),[](const auto& item){return item.target;});
}
Expr tensor_lift(const Expr& expr,const Space& space,const std::vector<std::size_t>& axes) {
    const auto leaves=factors(space);
    std::vector<Space> selected;
    bool valid=!axes.empty() && std::is_sorted(axes.begin(),axes.end()) && std::adjacent_find(axes.begin(),axes.end())==axes.end();
    for (auto index:axes) { if (index>=leaves.size()) valid=false; else selected.push_back(leaves[index]); }
    if (!expr->endomorphism() || !valid || selected!=factors(expr->source))
        throw AlgebraError("tensor lift requires matching endomorphism factors in declared order");
    if (expr->source==space) return expr;
    return make_expression("lift",{expr},space,space,false,{},0,axes);
}
Expr bound_binary(const std::string& operation,const Expr& left,const Expr& right) {
    const auto source=right->source,target=left->target;
    if (left->endomorphism() && right->endomorphism() && left->source==right->source) {
        if (operation=="compose" && (left->operation=="zero" || right->operation=="zero"))
            return make_expression("zero",{left,right},source,target);
        if (operation=="add") {
            if (left->operation=="zero" && left->children.empty()) return right;
            if (right->operation=="zero" && right->children.empty()) return left;
        }
        if (left->operation=="sum" && right->operation=="sum") {
            if (left->children.size()!=right->children.size()) throw AlgebraError("sum operands have different decompositions");
            std::vector<Expr> blocks;
            for (std::size_t i=0;i<left->children.size();++i) blocks.push_back(bound_binary(operation,left->children[i],right->children[i]));
            const bool zero=std::all_of(blocks.begin(),blocks.end(),[](const auto& node){return node->operation=="zero";});
            return make_expression(zero ? "zero" : "sum",std::move(blocks),source,target);
        }
        if (operation=="compose" && left->operation=="lift" && right->operation=="lift") {
            auto a=left,b=right;
            if (a->indices.front()>b->indices.front()) std::swap(a,b);
            if (a->indices.back()<b->indices.front()) {
                auto axes=a->indices;axes.insert(axes.end(),b->indices.begin(),b->indices.end());
                return tensor_lift(tensor_expression(a->children[0],b->children[0]),source,axes);
            }
        }
    }
    return make_expression(operation,{left,right},source,target);
}
bool square_only(const Expr& expr) {
    if (!expr->open()) return expr->endomorphism();
    std::unordered_map<std::uint64_t,bool> memo;
    std::function<bool(const Expr&)> visit = [&](const Expr& node) {
        if (!node->open()) return node->endomorphism();
        if (auto found=memo.find(node->id);found!=memo.end()) return found->second;
        const auto& op=node->operation;
        bool result;
        if (op=="power") result=true;
        else if (op=="compose" || op=="add") result=visit(node->children[0]) && visit(node->children[1]);
        else if (op=="scale") result=visit(node->children[1]);
        else if (op=="dag") result=visit(node->children[0]);
        else throw AlgebraError("unsupported contextual operation: " + op);
        // Cache the endpoint property, not expression occurrences. Shared
        // operands still retain both edges and their numerical multiplicity.
        memo.emplace(node->id,result);
        return result;
    };
    return visit(expr);
}
Identities operand_identities(const Expr& expr) {
    if (!expr->open()) return unite(expr->source.identities(),expr->target.identities());
    Identities result;
    for (const auto& child:expr->children) result=unite(result,operand_identities(child));
    return result;
}
Expr adjoint_expression(const Expr& expr) {
    if (expr->operation=="dag") return expr->scoped ? with_scope(expr->children.at(0)) : expr->children.at(0);
    if (expr->open()) {
        auto args=expr->children;
        if (expr->operation=="compose") { std::swap(args[0],args[1]);for(auto& arg:args)arg=adjoint_expression(arg); }
        else if (expr->operation=="add" || expr->operation=="scale") for(auto& arg:args)arg=adjoint_expression(arg);
        else if (expr->operation=="power") args[0]=adjoint_expression(args[0]);
        else throw AlgebraError("unsupported contextual adjoint: " + expr->operation);
        return make_expression(expr->operation,std::move(args),{},{},false,{},expr->integer);
    }
    return make_expression("dag",{expr},expr->target,expr->source,expr->scoped);
}
Expr resolve_ambient(const Expr& expr) {
    if (!expr->open()) return expr;
    Resolver resolver;
    std::vector<Expr> choices;
    for(const auto& [source,target]:resolver.scopes(expr)) {
        auto values=resolver.bindings(expr,source,target);
        choices.insert(choices.end(),values.begin(),values.end());
        if(choices.size()>1)break;
    }
    if(choices.empty())throw ContextRequired("supply the joint tensor space or direct sum before evaluating this operator");
    return unique_binding(choices,[](const Expr& item){return item->target;});
}
Expr place(const Expr& expr,const Space& source,const Space& target) {
    if(source.is_empty())throw AlgebraError("expected a Hilbert space object");
    if(!expr->open()) {
        if(expr->source==source && (target.is_empty() || expr->target==target))return expr;
        const auto occurrence=map_occurrence(expr->source,expr->target,source,target);
        return extend(expr,source,occurrence.target,occurrence.source,occurrence.destination);
    }
    Resolver resolver;
    return unique_binding(resolver.bindings(expr,source,target),[](const Expr& item){return item->target;});
}
Expr place_square(const Expr& expr,const Space& space){return place(expr,space,space);}
std::vector<Expr> place_group(const std::vector<Expr>& expressions,const Space& source,const Space& target) {
    Resolver resolver;
    return unique_binding(resolver.groups(expressions,source,target),[](const auto& group){return group[0]->target;});
}
Space common_space(const std::vector<Expr>& terms) {
    if(terms.empty())return {};
    auto space=terms[0]->source;
    if(!space.is_empty() && !space.is_unit() && std::all_of(terms.begin(),terms.end(),[&](const Expr& term){return term->source==space && term->target==space;}))return space;
    Resolver resolver;
    std::vector<Space> proposals,valid;
    for(const auto& term:terms)for(const auto& [source,target]:resolver.scopes(term))if(source==target)append_unique(proposals,source);
    for(const auto& candidate:proposals) {
        bool good=true;
        for(const auto& term:terms)if(resolver.bindings(term,candidate,candidate).empty()){good=false;break;}
        if(good)valid.push_back(candidate);
    }
    return valid.size()==1 ? valid[0] : Space{};
}
Expr contextual_binary(const std::string& operation,const Expr& left,const Expr& right) {
    if(operation=="add") {
        if(left->source.is_unit() || left->target.is_unit() || right->source.is_unit() || right->target.is_unit())
            throw AlgebraError("addition requires the same source and target for linear maps");
        return make_expression(operation,{left,right},{},{});
    }
    if(!left->source.is_unit() && !left->target.is_unit() && !right->source.is_unit() && !right->target.is_unit()) {
        auto joined=join_composable(left,right);
        return joined ? joined : make_expression(operation,{left,right},{},{});
    }
    if(!right->target.is_empty())try {
        const auto lifted=place(left,right->target);
        return make_expression("compose",{lifted,right},right->source,lifted->target,true);
    }catch(const Absent&){}
    if(!left->source.is_empty())try {
        const auto lifted=place(adjoint_expression(right),left->source);
        return make_expression("compose",{left,adjoint_expression(lifted)},lifted->target,left->target,true);
    }catch(const Absent&){}
    if(right->source.is_unit()) {
        if(left->operation=="identity" && !right->target.is_empty() && selected_section(right->target,left->target))
            return make_expression(operation,{left,right},{},{});
        throw AlgebraError("composition requires matching physical endpoints; different-space bra and ket are not an inner product");
    }
    return make_expression(operation,{left,right},{},{});
}
Expr named_binding(const Expr& original,const Expr& bound) {
    std::vector<Space> occurrence;
    if(original->open()) occurrence={bound->source,bound->target};
    else {
        const auto map=map_occurrence(original->source,original->target,bound->source,bound->target);
        occurrence={original->source,original->target,bound->source,bound->target,map.source.spectator,map.destination.spectator};
    }
    return as_placement(bound,original,std::move(occurrence));
}
Expr place_amplitude(const Expr& expr,const Space& space) {
    const auto bound=place_square(expr,space);
    return expr==bound ? expr : named_binding(expr,bound);
}
} // namespace hb::algebra
