#pragma once

#include "runtime/runtime.hpp"
#include "algebra/coordinates.hpp"

#include <optional>

namespace hb::execution {

struct CoordinateGeometry;
struct CoordinateBlocks;

// A coordinate selection is immutable and can be shared by states and plans.
// Its entries describe strict zeros, independently of the stored precision.
struct Coordinates : std::enable_shared_from_this<Coordinates> {
    const IndexPlanPtr index_plan;
    const std::vector<Index>& positions;
    const std::size_t hash;
    const bool canonical;
    const Index minimum, maximum;
    explicit Coordinates(std::vector<Index> positions);
    Coordinates(std::vector<Index> positions,std::weak_ptr<const Coordinates> transpose_origin,
                std::size_t rows,std::size_t cols);
    void check(std::size_t area,bool require_canonical=true) const;
    std::shared_ptr<const CoordinateGeometry> geometry(std::size_t rows,std::size_t cols) const;
    std::shared_ptr<const CoordinateBlocks> density_blocks(std::size_t dimension) const;
    IndexPlanPtr density_block_indices(const std::shared_ptr<const CoordinateBlocks>& blocks,
                                      std::size_t block) const;
    std::shared_ptr<const Coordinates> transposed(const CoordinateGeometry& geometry) const;
    IndexPlanPtr selection(const std::shared_ptr<const Coordinates>& requested) const;
    std::size_t storage_bytes() const noexcept { return bytes_.load(std::memory_order_relaxed); }
private:
    mutable std::mutex mutex_;
    mutable std::vector<std::shared_ptr<const CoordinateGeometry>> geometries_;
    struct Selection { IndexPlanPtr requested, slots;std::size_t bytes; };
    mutable std::vector<Selection> selections_;
    mutable std::size_t geometry_bytes_=0,selection_bytes_=0;
    mutable std::atomic<std::size_t> bytes_;
    std::shared_ptr<const CoordinateGeometry> geometry_locked(std::size_t rows,std::size_t cols) const;
    bool retain_geometry_growth(const std::shared_ptr<const CoordinateGeometry>& geometry,
                                std::size_t bytes) const;
    void update_bytes() const;
    // The reverse of a prepared transpose can reuse its original selection.
    // This is weak: two repeatedly adjointed residents must not form a cycle.
    const std::weak_ptr<const Coordinates> transpose_origin_;
    const std::size_t transpose_rows_=0,transpose_cols_=0;
};
using CoordinatePtr = std::shared_ptr<const Coordinates>;

// The same shape-dependent mathematical geometry serves support, adjoint,
// trace and normalization. Device buffers are prepared by the selected Runtime.
struct CoordinateGeometry {
    const std::size_t rows,cols;
    algebra::CoordinateRelationPtr support;
    CoordinatePtr adjoint_selection; // null when the canonical selection is unchanged
    IndexPlanPtr adjoint_order,diagonal;
    mutable std::size_t bytes=0;
    CoordinateGeometry(const Coordinates& coordinates,std::size_t rows,std::size_t cols);
private:
    friend struct Coordinates;
    mutable std::shared_ptr<const CoordinateBlocks> blocks_;
};

// Connected Hilbert blocks belong to the same immutable coordinate geometry.
// The row groups are sufficient for density planning; conditional PSD checks
// lazily prepare their gather slots under the owning Coordinates mutex.
struct CoordinateBlocks {
    const std::size_t dimension;
    const std::vector<std::vector<Index>> rows;
    const bool complete;
    CoordinateBlocks(const Coordinates& coordinates,std::size_t dimension);
private:
    friend struct Coordinates;
    const IndexPlanPtr source_;
    mutable std::vector<IndexPlanPtr> indices_;
    mutable std::size_t bytes_;
};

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
Array gather(Runtime& rt, const Resident& value, const CoordinatePtr& positions,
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
