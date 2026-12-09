#pragma once

#include <boost/multiprecision/cpp_int.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hb::algebra {

using BigInt = boost::multiprecision::cpp_int;
using Identity = std::pair<std::string, std::uint64_t>;
using Identities = std::vector<Identity>;
enum class ConfigKind { zero, one, decision, product };
struct ConfigNode;
using Config = std::shared_ptr<const ConfigNode>;

// The native configuration DAG is the sole mathematical family representation.
// All owned edges are strong and acyclic; interning keeps only bounded weak edges.
struct ConfigNode : std::enable_shared_from_this<ConfigNode> {
    const ConfigKind kind;
    const std::size_t hash_value;
    const Identities support;
    const BigInt count;
    virtual ~ConfigNode() = default;
    bool equals(const ConfigNode& other) const;
protected:
    ConfigNode(ConfigKind, std::size_t, Identities, BigInt);
};
struct Decision final : ConfigNode {
    const Identity variable;
    const Config low;
    const Config high;
    Decision(Identity variable, Config low, Config high);
};
struct Product final : ConfigNode {
    const std::vector<Config> parts;
    explicit Product(std::vector<Config> parts);
};

Config zero_family();
Config unit_family();
bool equal(const Config&, const Config&);
Config atom(const Identity&);
Config decision(const Identity&, Config low, Config high);
Config multiply(const std::vector<Config>&);
Config family_union(Config, Config);
Config family_intersection(Config, Config);
Config family_difference(Config, Config);
Config family_product(Config, Config);
Config family_project(Config, const Identities& retained);
std::vector<Config> factor_roots(Config);
bool contains(Config, const Identities& configuration);
BigInt weighted_dimension(Config, const std::vector<std::pair<Identity, BigInt>>& dimensions);
std::size_t node_count(Config);
std::vector<Config> children(Config);

struct ConfigRecord {
    ConfigKind kind;
    Identity variable;
    std::size_t low = 0, high = 0;
    std::vector<std::size_t> parts;
};
struct ConfigArchive {
    std::size_t root;
    std::vector<ConfigRecord> records;
};
ConfigArchive archive(Config);
Config restore(const ConfigArchive&);
bool family_order(const Config&, const Config&);
std::size_t checked_size(const BigInt&, const char* purpose);

} // namespace hb::algebra
