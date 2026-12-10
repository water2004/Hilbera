#include "algebra/configurations.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hb::algebra {
namespace {
std::size_t mix(std::size_t h, std::size_t x) {
    return h ^ (x + std::size_t(0x9e3779b97f4a7c15ULL) + (h << 6) + (h >> 2));
}
std::size_t id_hash(const Identity& id) {
    std::size_t h = 1469598103934665603ULL;
    for (unsigned char c : id.first) h = (h ^ c) * std::size_t(1099511628211ULL);
    // Keep the integral component explicit: MSVC's std::hash<uint64_t>
    // hashes its bytes, while libstdc++ uses the value directly. Exact
    // comparison never relies on this hash, including natural collisions.
    return mix(h, static_cast<std::size_t>(id.second));
}
Identities merged(Identities a, const Identities& b) {
    Identities out;
    out.reserve(a.size() + b.size());
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}
Identities decision_support(const Identity& v, const Config& l, const Config& h) {
    return merged(merged(l->support, h->support), {v});
}
Identities product_support(const std::vector<Config>& parts) {
    Identities out;
    std::size_t count=0;
    for(const auto& p:parts)count+=p->support.size();
    out.reserve(count);
    for(const auto& p:parts)out.insert(out.end(),p->support.begin(),p->support.end());
    std::sort(out.begin(),out.end());
    out.erase(std::unique(out.begin(),out.end()),out.end());
    return out;
}
std::size_t product_hash(const std::vector<Config>& parts) {
    std::size_t h = 17;
    for (const auto& p : parts) h = mix(h, p->hash_value);
    return h;
}
BigInt product_count(const std::vector<Config>& parts) {
    BigInt n = 1;
    for (const auto& p : parts) n *= p->count;
    return n;
}
struct Terminal final : ConfigNode {
    explicit Terminal(bool one) : ConfigNode(one ? ConfigKind::one : ConfigKind::zero,
                                            one ? 1 : 0, {}, one ? 1 : 0) {}
};
struct PtrPair {
    const ConfigNode *first, *second;
    bool operator==(const PtrPair& other) const {
        return first == other.first && second == other.second;
    }
};
struct PairHash {
    std::size_t operator()(const PtrPair& p) const {
        return mix(std::hash<const void*>{}(p.first), std::hash<const void*>{}(p.second));
    }
};

// Weak, per-thread interning has no model ownership or cross-thread/fork mutex.
// Equal structures built in different threads are still exactly equal.
Config intern(Config candidate) {
    thread_local std::unordered_map<std::size_t, std::vector<std::weak_ptr<const ConfigNode>>> table;
    if (table.size() > 32768) table.clear();
    auto& bucket = table[candidate->hash_value];
    for (auto i = bucket.begin(); i != bucket.end();) {
        if (auto existing = i->lock()) {
            if (existing->equals(*candidate)) return existing;
            ++i;
        } else i = bucket.erase(i);
    }
    // Hash collisions cannot make the weak bucket itself unbounded.
    if (bucket.size() >= 64) bucket.erase(bucket.begin());
    bucket.push_back(candidate);
    return candidate;
}
Config raw_decision(const Identity& v, Config l, Config h) {
    return intern(std::make_shared<Decision>(v, std::move(l), std::move(h)));
}
const Identity* top(const Config& root) {
    return root->support.empty() ? nullptr : &root->support.front();
}
bool has_factor(const std::vector<Config>& parts, const Config& needle) {
    return std::any_of(parts.begin(), parts.end(), [&](const auto& p) { return equal(p, needle); });
}
std::pair<Config, Config> split(const Config& root, const Identity& variable) {
    if (!top(root) || *top(root) != variable) return {root, zero_family()};
    if (root->kind == ConfigKind::decision) {
        const auto& d = static_cast<const Decision&>(*root);
        return {d.low, d.high};
    }
    const auto& p = static_cast<const Product&>(*root);
    std::vector<Config> other;
    Config selected;
    for (const auto& factor : p.parts) {
        if (std::binary_search(factor->support.begin(), factor->support.end(), variable)) selected = factor;
        else other.push_back(factor);
    }
    auto pair = split(selected, variable);
    auto rest = multiply(other);
    return {family_product(pair.first, rest), family_product(pair.second, rest)};
}
std::vector<Config> common_factors(const Config& a, const Config& b) {
    std::vector<Config> common;
    const auto left = factor_roots(a), right = factor_roots(b);
    for (const auto& part : left) if (has_factor(right, part)) common.push_back(part);
    return common;
}
Config remainder(const Config& root, const std::vector<Config>& common) {
    std::vector<Config> rest;
    for (const auto& p : factor_roots(root)) if (!has_factor(common, p)) rest.push_back(p);
    return multiply(rest);
}
enum class SetOp { unite, intersect, subtract };
class SetOperation {
    SetOp operation_;
    std::unordered_map<PtrPair, Config, PairHash> memo_;
    // Keys use addresses only within this operation; these strong anchors
    // protect every input/intermediate and make address reuse impossible.
    std::vector<Config> anchors_;
public:
    explicit SetOperation(SetOp operation) : operation_(operation) {}
    Config apply(Config a, Config b) {
        if (operation_ == SetOp::unite) {
            if (a->kind == ConfigKind::zero || equal(a, b)) return b;
            if (b->kind == ConfigKind::zero) return a;
        } else if (operation_ == SetOp::intersect) {
            if (a->kind == ConfigKind::zero || b->kind == ConfigKind::zero) return zero_family();
            if (equal(a, b)) return a;
        } else {
            if (a->kind == ConfigKind::zero || equal(a, b)) return zero_family();
            if (b->kind == ConfigKind::zero) return a;
        }
        if (operation_ != SetOp::subtract && std::less<const ConfigNode*>{}(b.get(), a.get())) std::swap(a, b);
        const PtrPair key{a.get(), b.get()};
        const auto found = memo_.find(key);
        if (found != memo_.end()) return found->second;
        anchors_.push_back(a); anchors_.push_back(b);
        Config result;
        const auto common = common_factors(a, b);
        if (!common.empty()) result = family_product(multiply(common), apply(remainder(a, common), remainder(b, common)));
        else {
            const auto *ta = top(a), *tb = top(b);
            const Identity variable = !ta ? *tb : !tb ? *ta : std::min(*ta, *tb);
            const auto ab = split(a, variable), cd = split(b, variable);
            result = decision(variable, apply(ab.first, cd.first), apply(ab.second, cd.second));
        }
        memo_.emplace(key, result);
        return result;
    }
};
}

ConfigNode::ConfigNode(ConfigKind k, std::size_t h, Identities s, BigInt n)
    : kind(k), hash_value(h), support(std::move(s)), count(std::move(n)) {}
Decision::Decision(Identity v, Config l, Config h)
    : ConfigNode(ConfigKind::decision, mix(mix(mix(13, id_hash(v)), l->hash_value), h->hash_value),
                 decision_support(v, l, h), l->count + h->count),
      variable(std::move(v)), low(std::move(l)), high(std::move(h)) {}
Product::Product(std::vector<Config> p)
    : ConfigNode(ConfigKind::product, product_hash(p), product_support(p), product_count(p)), parts(std::move(p)) {}

bool ConfigNode::equals(const ConfigNode& other) const {
    if (this == &other) return true;
    std::vector<PtrPair> pending{{this, &other}};
    std::unordered_set<PtrPair, PairHash> seen;
    while (!pending.empty()) {
        auto pair = pending.back(); pending.pop_back();
        const auto *a = pair.first, *b = pair.second;
        if (a == b || !seen.insert(pair).second) continue;
        if (a->kind != b->kind || a->hash_value != b->hash_value) return false;
        if (a->kind == ConfigKind::decision) {
            const auto& aa = static_cast<const Decision&>(*a);
            const auto& bb = static_cast<const Decision&>(*b);
            if (aa.variable != bb.variable) return false;
            pending.push_back({aa.low.get(), bb.low.get()});
            pending.push_back({aa.high.get(), bb.high.get()});
        } else if (a->kind == ConfigKind::product) {
            const auto& aa = static_cast<const Product&>(*a).parts;
            const auto& bb = static_cast<const Product&>(*b).parts;
            if (aa.size() != bb.size()) return false;
            for (std::size_t i = 0; i < aa.size(); ++i) pending.push_back({aa[i].get(), bb[i].get()});
        }
    }
    return true;
}
Config zero_family() { static Config zero = std::make_shared<Terminal>(false); return zero; }
Config unit_family() { static Config one = std::make_shared<Terminal>(true); return one; }
bool equal(const Config& a, const Config& b) { return a == b || (a && b && a->equals(*b)); }
Config atom(const Identity& v) { return raw_decision(v, zero_family(), unit_family()); }
std::vector<Config> factor_roots(Config root) {
    if (root->kind == ConfigKind::zero) throw std::invalid_argument("the empty configuration family has no Hilbert factorization");
    if (root->kind == ConfigKind::one) return {};
    if (root->kind == ConfigKind::product) return static_cast<const Product&>(*root).parts;
    return {std::move(root)};
}
Config multiply(const std::vector<Config>& roots) {
    std::vector<Config> parts;
    for (const auto& root : roots) {
        if (root->kind == ConfigKind::zero) return zero_family();
        auto f = factor_roots(root); parts.insert(parts.end(), f.begin(), f.end());
    }
    if (parts.empty()) return unit_family();
    if (parts.size() == 1) return parts.front();
    std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) { return a->support.front() < b->support.front(); });
    return intern(std::make_shared<Product>(std::move(parts)));
}
Config decision(const Identity& v, Config l, Config h) {
    if (h->kind == ConfigKind::zero) return l;
    if (l->kind == ConfigKind::zero) return multiply({atom(v), h});
    const auto common = common_factors(l, h);
    auto residual = raw_decision(v, remainder(l, common), remainder(h, common));
    auto all = common; all.push_back(std::move(residual));
    return multiply(all);
}
Config family_union(Config a, Config b) { return SetOperation(SetOp::unite).apply(std::move(a), std::move(b)); }
Config family_intersection(Config a, Config b) { return SetOperation(SetOp::intersect).apply(std::move(a), std::move(b)); }
Config family_difference(Config a, Config b) { return SetOperation(SetOp::subtract).apply(std::move(a), std::move(b)); }
Config family_product(Config a, Config b) {
    if (a->kind == ConfigKind::zero || b->kind == ConfigKind::zero) return zero_family();
    if (a->kind == ConfigKind::one) return b;
    if (b->kind == ConfigKind::one) return a;
    for (const auto& id : a->support)
        if (std::binary_search(b->support.begin(), b->support.end(), id))
            throw std::invalid_argument("configuration product requires independent physical supports");
    return multiply({std::move(a), std::move(b)});
}
Config family_project(Config root, const Identities& retained_input) {
    auto retained = retained_input; std::sort(retained.begin(), retained.end());
    std::unordered_map<const ConfigNode*, Config> memo;
    std::function<Config(const Config&)> visit = [&](const Config& current) -> Config {
        if (current->kind == ConfigKind::zero || current->kind == ConfigKind::one) return current;
        if (auto i = memo.find(current.get()); i != memo.end()) return i->second;
        Config result;
        if (current->kind == ConfigKind::product) {
            std::vector<Config> parts;
            for (const auto& p : static_cast<const Product&>(*current).parts) parts.push_back(visit(p));
            result = multiply(parts);
        } else {
            const auto& d = static_cast<const Decision&>(*current);
            auto l = visit(d.low), h = visit(d.high);
            result = std::binary_search(retained.begin(), retained.end(), d.variable)
                ? decision(d.variable, l, h) : family_union(l, h);
        }
        memo.emplace(current.get(), result); return result;
    };
    return visit(root);
}
bool contains(Config root, const Identities& input) {
    auto config = input; std::sort(config.begin(), config.end());
    config.erase(std::unique(config.begin(), config.end()), config.end());
    if (!std::includes(root->support.begin(), root->support.end(), config.begin(), config.end())) return false;
    if (root->kind == ConfigKind::product) {
        for (const auto& p : static_cast<const Product&>(*root).parts) {
            Identities selected;
            std::set_intersection(config.begin(), config.end(), p->support.begin(), p->support.end(), std::back_inserter(selected));
            if (!contains(p, selected)) return false;
        }
        return true;
    }
    while (root->kind == ConfigKind::decision) {
        const auto& d = static_cast<const Decision&>(*root);
        const auto i = std::lower_bound(config.begin(), config.end(), d.variable);
        if (i != config.end() && *i == d.variable) { config.erase(i); root = d.high; }
        else root = d.low;
        if (root->kind == ConfigKind::product) return contains(root, config);
    }
    return root->kind == ConfigKind::one && config.empty();
}
BigInt weighted_dimension(Config root, const std::vector<std::pair<Identity, BigInt>>& dimensions) {
    const std::map<Identity, BigInt> dims(dimensions.begin(), dimensions.end());
    std::unordered_map<const ConfigNode*, BigInt> memo;
    std::function<BigInt(const Config&)> visit = [&](const Config& current) -> BigInt {
        if (current->kind == ConfigKind::zero) return 0;
        if (current->kind == ConfigKind::one) return 1;
        if (auto i = memo.find(current.get()); i != memo.end()) return i->second;
        BigInt result;
        if (current->kind == ConfigKind::product) {
            result = 1;
            for (const auto& p : static_cast<const Product&>(*current).parts) result *= visit(p);
        } else {
            const auto& d = static_cast<const Decision&>(*current);
            const auto it = dims.find(d.variable);
            if (it == dims.end()) throw std::invalid_argument("configuration family is missing primitive-space metadata");
            result = visit(d.low) + it->second * visit(d.high);
        }
        memo.emplace(current.get(), result); return result;
    };
    return visit(root);
}
std::vector<Config> children(Config root) {
    if (root->kind == ConfigKind::product) return static_cast<const Product&>(*root).parts;
    if (root->kind == ConfigKind::decision) { const auto& d = static_cast<const Decision&>(*root); return {d.low, d.high}; }
    return {};
}
std::size_t node_count(Config root) {
    std::unordered_set<const ConfigNode*> seen;
    std::vector<Config> pending{std::move(root)};
    while (!pending.empty()) {
        auto current = std::move(pending.back()); pending.pop_back();
        if (current->kind == ConfigKind::zero || current->kind == ConfigKind::one || !seen.insert(current.get()).second) continue;
        auto cs = children(current); pending.insert(pending.end(), cs.begin(), cs.end());
    }
    return seen.size();
}
ConfigArchive archive(Config root) {
    ConfigArchive out{0, {}};
    std::unordered_map<const ConfigNode*, std::size_t> indices{{zero_family().get(),0}, {unit_family().get(),1}};
    std::function<std::size_t(const Config&)> visit = [&](const Config& current) -> std::size_t {
        if (auto i = indices.find(current.get()); i != indices.end()) return i->second;
        ConfigRecord r{current->kind, {}, 0, 0, {}};
        if (current->kind == ConfigKind::product) {
            for (const auto& p : static_cast<const Product&>(*current).parts) r.parts.push_back(visit(p));
        } else {
            const auto& d = static_cast<const Decision&>(*current);
            r.variable = d.variable; r.low = visit(d.low); r.high = visit(d.high);
        }
        const auto index = out.records.size() + 2;
        out.records.push_back(std::move(r)); indices.emplace(current.get(), index); return index;
    };
    out.root = visit(root); return out;
}
Config restore(const ConfigArchive& in) {
    std::vector<Config> nodes{zero_family(), unit_family()};
    for (const auto& r : in.records) {
        if (r.kind == ConfigKind::decision) {
            if (r.low >= nodes.size() || r.high >= nodes.size()) throw std::invalid_argument("invalid configuration DAG archive");
            for(const auto index:{r.low,r.high})
                if(!nodes[index]->support.empty() && !(r.variable<nodes[index]->support.front()))
                    throw std::invalid_argument("invalid configuration DAG archive variable order");
            nodes.push_back(decision(r.variable, nodes[r.low], nodes[r.high]));
        } else if (r.kind == ConfigKind::product) {
            Config result = unit_family();
            for (const auto index : r.parts) {
                if (index >= nodes.size()) throw std::invalid_argument("invalid configuration DAG archive");
                result = family_product(result, nodes[index]);
            }
            nodes.push_back(result);
        } else throw std::invalid_argument("invalid configuration DAG archive node");
    }
    if (in.root >= nodes.size()) throw std::invalid_argument("invalid configuration DAG archive root");
    return nodes[in.root];
}
bool family_order(const Config& a, const Config& b) {
    if (a->support != b->support) return a->support < b->support;
    if (equal(a,b)) return false;
    const auto aa = archive(a), bb = archive(b);
    if (aa.root != bb.root) return aa.root < bb.root;
    for (std::size_t i=0; i<std::min(aa.records.size(), bb.records.size()); ++i) {
        const auto& x=aa.records[i]; const auto& y=bb.records[i];
        if (x.kind != y.kind) return x.kind == ConfigKind::decision;
        if (x.kind == ConfigKind::product) { if (x.parts != y.parts) return x.parts < y.parts; }
        else {
            if (x.variable != y.variable) return x.variable < y.variable;
            if (x.low != y.low) return x.low < y.low;
            if (x.high != y.high) return x.high < y.high;
        }
    }
    return aa.records.size() < bb.records.size();
}
std::size_t checked_size(const BigInt& n, const char* purpose) {
    if (n < 0 || n > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error(std::string(purpose) + " exceeds the addressable native index range; symbolic space remains valid");
    return n.convert_to<std::size_t>();
}

} // namespace hb::algebra
