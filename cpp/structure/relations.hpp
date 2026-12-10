#pragma once

#include "algebra/expression.hpp"
#include "algebra/coordinates.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace hb::structure {

using Index = std::size_t;
using Coordinate = algebra::Coordinate;
inline constexpr Index coordinate_capacity = 524288;

// Unknown is the full rectangle, while an empty finite relation proves zero.
// Entries are sorted and unique. Every resident representation and execution
// plan can share this object without reconstructing Python coordinate sets.
using Relation = algebra::CoordinateRelation;
using RelationPtr = algebra::CoordinateRelationPtr;
RelationPtr unknown_relation();
RelationPtr empty_relation();
RelationPtr finite_relation(std::vector<Coordinate> entries, Index limit = coordinate_capacity);
RelationPtr union_relation(const RelationPtr& a, const RelationPtr& b, Index limit = coordinate_capacity);
RelationPtr intersect_relation(const RelationPtr& a, const RelationPtr& b);
RelationPtr adjoint_relation(const RelationPtr& relation);
RelationPtr hermitian_relation(const RelationPtr& relation);
RelationPtr compose_relation(const RelationPtr& a, const RelationPtr& b,
                             Index rows, Index middle, Index columns,
                             Index limit = coordinate_capacity);
RelationPtr expression_support(const algebra::Expr& expression, Index limit = coordinate_capacity);
RelationPtr projector_relation(const RelationPtr& relation, Index dimension);
RelationPtr kraus_relation(const std::vector<algebra::Expr>& amplitudes, const RelationPtr& input);
RelationPtr traced_relation(const algebra::Expr& expression, const algebra::Space& kept,
                            const algebra::Space& discarded, bool pure);

using Adjacency = std::map<Index, std::vector<Index>>;
struct GeneratorRelations : std::enable_shared_from_this<GeneratorRelations> {
    Adjacency drift;
    std::vector<Adjacency> channels; // original channel order, never split amplitudes
    Index entries = 0;
    std::map<Index, Index> component_of;
    std::map<Index, std::vector<Index>> members;
    std::vector<Adjacency> component_channels;
    bool components_known = false;
    // Reachability depends on immutable support, never on state amplitudes.
    // Its owner cache charges this bounded lazy preparation as it grows.
    struct AmplitudeClosure { Index dimension;RelationPtr input,result;std::size_t bytes; };
    mutable std::mutex closure_mutex;
    mutable std::vector<AmplitudeClosure> amplitude_closures;
    mutable std::size_t closure_bytes=0;
    mutable std::function<void(std::size_t)> closure_storage_changed;
};
using GeneratorRelationsPtr = std::shared_ptr<const GeneratorRelations>;
GeneratorRelationsPtr generator_relations(const std::vector<algebra::Expr>& coherent,
                                         const std::vector<algebra::Expr>& channels);
RelationPtr density_closure(const GeneratorRelationsPtr& relations, const RelationPtr& initial,
                           Index dimension, const std::vector<Index>& silent = {});
RelationPtr amplitude_closure(Index dimension, const RelationPtr& initial,
                             const std::vector<Adjacency>& relations);
RelationPtr amplitude_closure(const GeneratorRelationsPtr& relations, Index dimension,
                             const RelationPtr& initial);
std::vector<std::vector<Index>> support_components(const std::vector<std::vector<Index>>& supports);

} // namespace hb::structure
