#include "algebra/spaces.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <unordered_map>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hb::algebra {
namespace {
long process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<long>(getpid());
#endif
}
Identity new_identity() {
    struct Allocator {
        long process = -1;
        std::string name;
        std::uint64_t next = 0;
        void reset(long pid) {
            std::random_device entropy;
            std::ostringstream s;
            s << std::hex << std::setfill('0');
            for (int i = 0; i < 4; ++i) s << std::setw(8) << entropy();
            s << '-' << pid << '-' << std::chrono::steady_clock::now().time_since_epoch().count();
            name = s.str(); next = 0; process = pid;
        }
    };
    // Per-thread namespaces avoid a global registry and an inherited allocator
    // mutex after fork. Existing identities persist; child declarations diverge.
    thread_local Allocator allocator;
    const auto pid = process_id();
    if (allocator.process != pid || allocator.next == std::numeric_limits<std::uint64_t>::max()) allocator.reset(pid);
    return {allocator.name, allocator.next++};
}
std::vector<Primitive> merge_atoms(const std::vector<Space>& spaces) {
    std::map<Identity, std::size_t> table;
    for (const auto& s : spaces) {
        if (s.is_empty()) throw AlgebraError("expected a nonempty Hilbert space");
        for (const auto& p : s.atoms()) {
            const auto inserted = table.emplace(p.identity, p.dimension);
            if (!inserted.second && inserted.first->second != p.dimension)
                throw AlgebraError("one physical identity has inconsistent primitive dimensions");
        }
    }
    std::vector<Primitive> out;
    for (auto& p : table) out.push_back({p.first, p.second});
    return out;
}
void verify_shared_atoms(const Space& left,const Space& right) {
    auto a=left.atoms().begin(),b=right.atoms().begin();
    while(a!=left.atoms().end() && b!=right.atoms().end()) {
        if(a->identity<b->identity)++a;
        else if(b->identity<a->identity)++b;
        else {
            if(a->dimension!=b->dimension)
                throw AlgebraError("one physical identity has inconsistent primitive dimensions");
            ++a;++b;
        }
    }
}
std::vector<Primitive> select_atoms(const Config& family, const std::vector<Primitive>& atoms) {
    std::vector<Primitive> result;
    result.reserve(std::min(family->support.size(),atoms.size()));
    for (const auto& p : atoms)
        if (std::binary_search(family->support.begin(), family->support.end(), p.identity)) result.push_back(p);
    return result;
}
Space intern_space(Space candidate) {
    thread_local std::unordered_map<std::size_t, std::vector<std::weak_ptr<const SpaceData>>> table;
    if (table.size() > 4096) table.clear();
    auto& bucket = table[candidate.hash()];
    for (auto i = bucket.begin(); i != bucket.end();) {
        if (auto p = i->lock()) {
            Space existing(p);
            if (existing == candidate) {
                if (existing.dim() != candidate.dim()) throw AlgebraError("one physical identity has inconsistent primitive dimensions");
                return existing;
            }
            ++i;
        } else i = bucket.erase(i);
    }
    if (bucket.size() >= 64) bucket.erase(bucket.begin());
    bucket.push_back(candidate.handle());
    return candidate;
}
Identities subtract_ids(const Identities& a, const Identities& b) {
    Identities out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}
}

SpaceData::SpaceData(Config f, std::vector<Primitive> a, SpaceKind k, std::vector<Space> p, BigInt d)
    : family(std::move(f)), atoms(std::move(a)), kind(k), parts(std::move(p)), dimension(std::move(d)) {}
Space Space::unit() {
    static Space unit(std::make_shared<SpaceData>(unit_family(), std::vector<Primitive>{}, SpaceKind::unit, std::vector<Space>{}, BigInt(1)));
    return unit;
}
Space Space::primitive(std::size_t n) { return primitive(new_identity(), n); }
Space Space::primitive(Identity id, std::size_t n) {
    if (n == 0) throw AlgebraError("a primitive Hilbert space requires a nonempty orthonormal basis");
    if (id.first.empty()) throw AlgebraError("physical identity namespace must not be empty");
    auto root = atom(id);
    return intern_space(Space(std::make_shared<SpaceData>(root, std::vector<Primitive>{{std::move(id), n}}, SpaceKind::primitive, std::vector<Space>{}, BigInt(n))));
}
SpaceKind Space::kind() const { return data_ ? data_->kind : SpaceKind::empty; }
const BigInt& Space::dim() const { static BigInt zero = 0; return data_ ? data_->dimension : zero; }
std::size_t Space::numeric_dim() const { return checked_size(dim(), "Hilbert dimension"); }
Config Space::family() const { return data_ ? data_->family : zero_family(); }
const Identities& Space::identities() const { return family()->support; }
const std::vector<Primitive>& Space::atoms() const { static const std::vector<Primitive> empty; return data_ ? data_->atoms : empty; }
const std::vector<Space>& Space::parts() const { static const std::vector<Space> empty; return data_ ? data_->parts : empty; }
std::size_t Space::hash() const { return data_ ? data_->family->hash_value : 0; }
bool Space::operator==(const Space& other) const {
    if(data_==other.data_)return true;
    if(!equal(family(),other.family()))return false;
    // A malformed restored declaration cannot change an existing physical
    // identity's basis dimension, including across thread-local intern tables.
    if(atoms().size()!=other.atoms().size())throw AlgebraError("one physical identity has inconsistent primitive dimensions");
    for(std::size_t i=0;i<atoms().size();++i)
        if(atoms()[i].dimension!=other.atoms()[i].dimension)
            throw AlgebraError("one physical identity has inconsistent primitive dimensions");
    return true;
}

Space from_family(Config root, const std::vector<Primitive>& declarations) {
    if (root->kind == ConfigKind::zero) return {};
    if (root->kind == ConfigKind::one) return Space::unit();
    auto atoms = select_atoms(root, declarations);
    std::sort(atoms.begin(), atoms.end(), [](const auto& a, const auto& b) { return a.identity < b.identity; });
    for (std::size_t i = 1; i < atoms.size(); ++i) {
        if (atoms[i-1].identity == atoms[i].identity && atoms[i-1].dimension != atoms[i].dimension)
            throw AlgebraError("one physical identity has inconsistent primitive dimensions");
    }
    atoms.erase(std::unique(atoms.begin(), atoms.end(), [](const auto& a, const auto& b) { return a.identity == b.identity; }), atoms.end());
    Identities available;
    for (const auto& a : atoms) available.push_back(a.identity);
    if (available != root->support) throw AlgebraError("configuration family is missing primitive-space metadata");
    std::unordered_map<const ConfigNode*, Space> memo;
    std::vector<Config> anchors;
    std::function<Space(const Config&)> view = [&](const Config& current) -> Space {
        if (current->kind == ConfigKind::one) return Space::unit();
        if (auto i = memo.find(current.get()); i != memo.end()) return i->second;
        auto own_atoms = select_atoms(current, atoms);
        Space result;
        if (current->kind == ConfigKind::decision) {
            const auto& d = static_cast<const Decision&>(*current);
            if (d.low->kind == ConfigKind::zero && d.high->kind == ConfigKind::one) {
                result = Space::primitive(d.variable, own_atoms.front().dimension);
            }
        }
        if (result.is_empty()) {
            std::vector<Space> parts;
            SpaceKind kind;
            BigInt dimension;
            if (current->kind == ConfigKind::product) {
                kind = SpaceKind::tensor; dimension = 1;
                for (const auto& p : static_cast<const Product&>(*current).parts) {
                    parts.push_back(view(p)); dimension *= parts.back().dim();
                }
            } else {
                const auto& d = static_cast<const Decision&>(*current);
                kind = SpaceKind::sum;
                if (d.low->kind != ConfigKind::zero) parts = sectors(view(d.low));
                parts.push_back(view(family_product(atom(d.variable), d.high)));
                std::sort(parts.begin(), parts.end(), space_order);
                dimension = 0; for (const auto& p : parts) dimension += p.dim();
            }
            result = intern_space(Space(std::make_shared<SpaceData>(current, std::move(own_atoms), kind, std::move(parts), std::move(dimension))));
        }
        anchors.push_back(current);
        memo.emplace(current.get(), result); return result;
    };
    return view(root);
}
Space tensor_product(const std::vector<Space>& spaces) {
    const auto atoms = merge_atoms(spaces);
    std::size_t declared=0;
    std::vector<Config> roots;
    roots.reserve(spaces.size());
    for (const auto& s : spaces) {
        if(s.identities().size()>atoms.size()-declared)
            throw AlgebraError("a tensor product cannot repeat a physical degree of freedom; declare an independent space");
        declared+=s.identities().size();
        roots.push_back(s.family());
    }
    // merge_atoms verifies declaration metadata and retains each identity
    // once. Equality of these counts proves pairwise disjoint support, so the
    // complete canonical product can be constructed in one pass. Building all
    // prefixes repeatedly sorted and copied their growing identity vectors.
    if(declared!=atoms.size())
        throw AlgebraError("a tensor product cannot repeat a physical degree of freedom; declare an independent space");
    return from_family(multiply(roots), atoms);
}
Space direct_sum(const std::vector<Space>& spaces) {
    Config root = zero_family();
    const auto atoms = merge_atoms(spaces);
    for (const auto& s : spaces) {
        if (family_intersection(root, s.family())->kind != ConfigKind::zero)
            throw AlgebraError("a direct sum cannot repeat an identical physical configuration; declare distinct sector identities");
        root = family_union(root, s.family());
    }
    return from_family(root, atoms);
}
std::vector<Space> factors(const Space& s) {
    if (s.is_empty()) throw AlgebraError("the empty configuration family has no Hilbert factorization");
    return s.is_unit() ? std::vector<Space>{} : s.kind() == SpaceKind::tensor ? s.parts() : std::vector<Space>{s};
}
std::vector<Space> sectors(const Space& s) {
    return s.is_empty() ? std::vector<Space>{} : s.kind() == SpaceKind::sum ? s.parts() : std::vector<Space>{s};
}
bool space_order(const Space& a, const Space& b) { return family_order(a.family(), b.family()); }
bool is_subspace(const Space& local, const Space& ambient) {
    verify_shared_atoms(local,ambient);
    return family_difference(local.family(), ambient.family())->kind == ConfigKind::zero;
}
Space intersection_space(const Space& a, const Space& b) {
    if (a.is_empty() || b.is_empty()) return {};
    return from_family(family_intersection(a.family(), b.family()), merge_atoms({a,b}));
}
Space difference_space(const Space& a, const Space& b) {
    if (a.is_empty()) return {};
    verify_shared_atoms(a,b);
    return from_family(family_difference(a.family(), b.family()), a.atoms());
}
Space tensor_quotient(const Space& s, const Space& over) {
    if (s.is_empty() || over.is_empty()) return {};
    verify_shared_atoms(s,over);
    if(over.is_unit())return s;
    if(s==over)return Space::unit();
    // Most contractions select complete canonical factors. Their independence
    // is already proved by the configuration Product node; do not rediscover it
    // by projecting and rebuilding the same decision DAG on every call.
    if(s.kind()==SpaceKind::tensor) {
        const auto selected=factors(over);
        std::vector<Space> remaining;
        std::size_t matched=0;
        for(const auto& part:s.parts()) {
            if(std::find(selected.begin(),selected.end(),part)!=selected.end())++matched;
            else remaining.push_back(part);
        }
        if(matched==selected.size()) {
            if(remaining.empty())return Space::unit();
            if(remaining.size()==1)return remaining.front();
            return tensor_product(remaining);
        }
    }
    if (!std::includes(s.identities().begin(), s.identities().end(), over.identities().begin(), over.identities().end())) return {};
    const auto rest = family_project(s.family(), subtract_ids(s.identities(), over.identities()));
    if (!equal(family_product(over.family(), rest), s.family())) return {};
    return from_family(rest, s.atoms());
}
std::pair<Space, Space> context_spaces(const Space& local, const Space& ambient, const Identities& input_active) {
    verify_shared_atoms(local,ambient);
    auto active = input_active; std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    if (!std::includes(active.begin(), active.end(), local.identities().begin(), local.identities().end()))
        throw AlgebraError("local endpoint identities must belong to the active support");
    const auto spectators = subtract_ids(ambient.identities(), active);
    const auto candidates = family_project(ambient.family(), spectators);
    const auto required = family_product(local.family(), candidates);
    const auto missing = family_difference(required, ambient.family());
    const auto bad = family_project(missing, spectators);
    const auto complete = family_difference(candidates, bad);
    const auto touched = family_project(family_intersection(ambient.family(), required), spectators);
    const auto partial = family_difference(touched, complete);
    return {from_family(complete, ambient.atoms()), from_family(partial, ambient.atoms())};
}
Space common_contexts(const Space& local, const Space& ambient, const Identities& active) {
    auto result = context_spaces(local, ambient, active);
    if (!result.second.is_empty())
        throw AlgebraError("the system contains only part of a declared local endpoint; use an explicit projection or complete endpoints");
    return result.first;
}
Coordinates coordinate_at(const Space& s, BigInt index) {
    if (index < 0 || index >= s.dim()) throw std::out_of_range("Hilbert coordinate index is outside the space");
    if (s.is_unit()) return {};
    if (s.kind() == SpaceKind::primitive) return {{s.atoms().front().identity, std::move(index)}};
    if (s.kind() == SpaceKind::sum) {
        for (const auto& p : s.parts()) {
            if (index < p.dim()) return coordinate_at(p, index);
            index -= p.dim();
        }
    } else {
        Coordinates labels;
        for (auto p = s.parts().rbegin(); p != s.parts().rend(); ++p) {
            BigInt local = index % p->dim(); index /= p->dim();
            auto part = coordinate_at(*p, std::move(local)); labels.insert(labels.end(), part.begin(), part.end());
        }
        std::sort(labels.begin(), labels.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        return labels;
    }
    throw std::logic_error("invalid canonical Hilbert coordinate");
}
BigInt coordinate_index(const Space& s, Coordinates labels) {
    std::sort(labels.begin(), labels.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    Identities configuration;
    for (const auto& p : labels) {
        if (!configuration.empty() && configuration.back() == p.first) throw AlgebraError("physical basis labels repeat an identity");
        configuration.push_back(p.first);
    }
    if (!contains(s.family(), configuration)) throw AlgebraError("physical basis configuration is not contained in this space");
    if (s.is_unit()) return 0;
    if (s.kind() == SpaceKind::primitive) {
        const auto index = labels.front().second;
        if (index < 0 || index >= s.dim()) throw std::out_of_range("primitive basis coordinate is outside the space");
        return index;
    }
    if (s.kind() == SpaceKind::sum) {
        BigInt offset = 0;
        for (const auto& p : s.parts()) {
            if (contains(p.family(), configuration)) return offset + coordinate_index(p, labels);
            offset += p.dim();
        }
    } else {
        BigInt index = 0;
        for (const auto& p : s.parts()) {
            Coordinates selected;
            for (const auto& label : labels)
                if (std::binary_search(p.identities().begin(), p.identities().end(), label.first)) selected.push_back(label);
            index = index * p.dim() + coordinate_index(p, std::move(selected));
        }
        return index;
    }
    throw std::logic_error("invalid canonical Hilbert configuration");
}
std::vector<std::size_t> inclusion_indices(const Space& local, const Space& ambient) {
    if (!is_subspace(local, ambient)) throw AlgebraError("the selected space is not a physical configuration subspace");
    const auto n = local.numeric_dim(); ambient.numeric_dim();
    std::vector<std::size_t> out; out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back(checked_size(coordinate_index(ambient, coordinate_at(local, i)), "inclusion coordinate"));
    return out;
}
std::vector<std::size_t> tensor_indices(const Space& first, const Space& second, const Space& target) {
    if (tensor_product({first, second}) != target) throw AlgebraError("tensor coordinate endpoints do not match");
    const auto n = first.numeric_dim(), m = second.numeric_dim(), total = target.numeric_dim();
    std::vector<std::size_t> out; out.reserve(total);
    if(total==0)return out;
    // Independent Product factors already have canonical local coordinates,
    // including a factor that is itself a direct sum. Align these whole factors
    // with integer strides instead of expanding every physical basis label.
    const auto left=factors(first),right=factors(second),joint=factors(target);
    std::vector<Space> input=left;input.insert(input.end(),right.begin(),right.end());
    if(input.size()==joint.size()) {
        std::vector<std::size_t> strides(joint.size()),mapped(input.size()),dimensions;
        std::size_t stride=1;
        for(std::size_t k=joint.size();k>0;--k) {
            strides[k-1]=stride;stride*=joint[k-1].numeric_dim();
        }
        bool aligned=true;
        for(std::size_t k=0;k<input.size();++k) {
            const auto found=std::find(joint.begin(),joint.end(),input[k]);
            if(found==joint.end()){aligned=false;break;}
            mapped[k]=strides[static_cast<std::size_t>(found-joint.begin())];
            dimensions.push_back(input[k].numeric_dim());
        }
        if(aligned) {
            for(std::size_t k=0;k<total;++k) {
                std::size_t remainder=k,index=0;
                for(std::size_t axis=input.size();axis>0;--axis) {
                    index+=(remainder%dimensions[axis-1])*mapped[axis-1];
                    remainder/=dimensions[axis-1];
                }
                out.push_back(index);
            }
            return out;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        auto before = coordinate_at(first, i);
        for (std::size_t j = 0; j < m; ++j) {
            auto labels = before, after = coordinate_at(second, j);
            labels.insert(labels.end(), after.begin(), after.end());
            out.push_back(checked_size(coordinate_index(target, std::move(labels)), "tensor coordinate"));
        }
    }
    return out;
}

} // namespace hb::algebra
