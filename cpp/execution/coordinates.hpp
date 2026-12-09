#pragma once

#include "runtime/runtime.hpp"
#include "algebra/coordinates.hpp"

#include <optional>

namespace hb::execution {

// A coordinate selection is immutable and can be shared by states and plans.
// Its entries describe strict zeros, independently of the stored precision.
struct Coordinates {
    const std::vector<Index> positions;
    const std::size_t hash;
    explicit Coordinates(std::vector<Index> positions);
};
using CoordinatePtr = std::shared_ptr<const Coordinates>;

// Storage has a complete mathematical shape. Null coordinates means full
// column-major storage. A selected value stores one column of nonzero slots;
// a slot remains present even if its current rounded value is zero.
struct Resident {
    Array values;
    CoordinatePtr coordinates;
    std::size_t rows = 0, cols = 0;

    explicit Resident(Array values);
    Resident(Array values, CoordinatePtr coordinates, std::size_t rows, std::size_t cols);
    Resident(Array values, std::vector<Index> indices, std::size_t rows, std::size_t cols);
    bool compact() const noexcept { return bool(coordinates); }
    std::size_t size() const noexcept { return values.size(); }
    Resident view(std::size_t rows, std::size_t cols) const;
    algebra::CoordinateRelationPtr support() const;
};

std::size_t checked_area(std::size_t rows, std::size_t cols);
CoordinatePtr coordinate_set(std::vector<Index> positions);
Resident retained(Runtime& rt, Array values, CoordinatePtr positions,
                  std::size_t rows, std::size_t cols, bool select_storage = true);
Resident retained(Runtime& rt, Array values, std::vector<Index> positions,
                  std::size_t rows, std::size_t cols, bool select_storage = true);
// Callers hold the Runtime transaction lock for all operations below.
Array materialize(Runtime& rt, const Resident& value);
Array gather(Runtime& rt, const Resident& value, const std::vector<Index>& positions,
             std::size_t rows, std::size_t cols = 1);
Resident scaled(Runtime& rt, const Resident& value, Complex coefficient);
Resident linear(Runtime& rt, const std::vector<Resident>& values,
                const std::vector<Complex>& coefficients);
Resident adjoint(Runtime& rt, const Resident& value);
Complex inner(Runtime& rt, const Resident& left, const Resident& right);
Complex trace(Runtime& rt, const Resident& value);
Resident projector(Runtime& rt, const Resident& value);
Resident normalized(Runtime& rt, const Resident& value, bool pure, double budget);
void validate(Runtime& rt, const Resident& value, bool pure, bool positivity, double tolerance);
void validate_conditioned(Runtime& rt, const Resident& value, double tolerance);
Resident imported(Runtime& target, Runtime& source, const Resident& value);

} // namespace hb::execution
