#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace hb::algebra {
using Coordinate = std::pair<std::size_t, std::size_t>;
// A conservative mathematical relation. Unknown is never an observed numerical
// zero; an explicit empty relation is a proof of a zero linear action.
struct CoordinateRelation : std::enable_shared_from_this<CoordinateRelation> {
    bool unknown = false;
    std::vector<Coordinate> entries;
    explicit CoordinateRelation(bool full = false) : unknown(full) {}
    explicit CoordinateRelation(std::vector<Coordinate> values);
    std::size_t hash() const noexcept;
    bool operator==(const CoordinateRelation& other) const;
};
using CoordinateRelationPtr = std::shared_ptr<const CoordinateRelation>;
} // namespace hb::algebra
