#pragma once

#include "algebra/configurations.hpp"
#include <stdexcept>

namespace hb::algebra {

struct AlgebraError : std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct Primitive {
    Identity identity;
    std::size_t dimension;
};
enum class SpaceKind { empty, unit, primitive, tensor, sum };
struct SpaceData;
class Space {
public:
    Space() = default; // No space / missing endpoint; distinct from the scalar unit.
    explicit Space(std::shared_ptr<const SpaceData> data) : data_(std::move(data)) {}
    static Space unit();
    static Space primitive(std::size_t dimension);
    static Space primitive(Identity identity, std::size_t dimension);
    SpaceKind kind() const;
    bool is_empty() const { return !data_; }
    bool is_unit() const { return kind() == SpaceKind::unit; }
    const BigInt& dim() const;
    std::size_t numeric_dim() const;
    Config family() const;
    const Identities& identities() const;
    const std::vector<Primitive>& atoms() const;
    const std::vector<Space>& parts() const;
    std::size_t hash() const;
    bool operator==(const Space&) const;
    bool operator!=(const Space& other) const { return !(*this == other); }
    const std::shared_ptr<const SpaceData>& handle() const { return data_; }
private:
    std::shared_ptr<const SpaceData> data_;
};
struct SpaceData {
    const Config family;
    const std::vector<Primitive> atoms;
    const SpaceKind kind;
    const std::vector<Space> parts;
    const BigInt dimension;
    SpaceData(Config family, std::vector<Primitive> atoms, SpaceKind kind,
              std::vector<Space> parts, BigInt dimension);
};

Space from_family(Config, const std::vector<Primitive>&);
Space tensor_product(const std::vector<Space>&);
Space direct_sum(const std::vector<Space>&);
std::vector<Space> factors(const Space&);
std::vector<Space> sectors(const Space&);
bool space_order(const Space&, const Space&);
bool is_subspace(const Space& local, const Space& ambient);
Space intersection_space(const Space&, const Space&);
Space difference_space(const Space&, const Space&);
Space tensor_quotient(const Space& space, const Space& over);
std::pair<Space, Space> context_spaces(const Space& local, const Space& ambient,
                                     const Identities& active);
Space common_contexts(const Space& local, const Space& ambient, const Identities& active);
using Coordinates = std::vector<std::pair<Identity, BigInt>>;
Coordinates coordinate_at(const Space&, BigInt index);
BigInt coordinate_index(const Space&, Coordinates labels);
std::vector<std::size_t> inclusion_indices(const Space& local, const Space& ambient);
// Coordinates for combining stored local axes; generated once in native preparation.
std::vector<std::size_t> tensor_indices(const Space& first, const Space& second,
                                      const Space& target);

} // namespace hb::algebra
