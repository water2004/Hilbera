#pragma once

#include "runtime/runtime.hpp"

#include <limits>
#include <utility>

namespace hb {

// Immutable, runtime-owned linear map. The CSR adjoint and lift permutations
// are supplied by lowering, in the same numerical coordinates as the forward action.
class OperatorAction {
public:
    explicit OperatorAction(Array matrix);
    // Rates are the caller-proved diagonal of the forward CSR matrix.
    OperatorAction(SparseArray forward, SparseArray adjoint, Array diagonal_rates = {},
                   double norm_bound = std::numeric_limits<double>::infinity());
    OperatorAction(OperatorAction local, std::size_t spectators, Indices gather = {}, Indices restore = {});
    OperatorAction(OperatorAction left, OperatorAction right);
    static OperatorAction compose(OperatorAction left, OperatorAction right);
    static OperatorAction add(OperatorAction left, OperatorAction right);
    static OperatorAction blocks(OperatorAction left, OperatorAction right, bool split_rows, bool split_cols);
    static OperatorAction identity(std::size_t dim);
    static OperatorAction zero(std::size_t rows, std::size_t cols);
    OperatorAction scaled(Complex scale) const;
    OperatorAction dual() const;

    std::size_t rows() const noexcept;
    std::size_t cols() const noexcept;
    std::size_t dimension() const noexcept;
    const Array* dense() const noexcept;
    const Array* diagonal_rates() const noexcept;
    double norm_bound() const noexcept;
    // Multiply-adds per output row for a CSR action; a dense bound otherwise.
    double row_work() const noexcept;
    // Immutable owned numerical payload; shared child actions are counted once.
    std::size_t storage_bytes(bool fp32) const;

    struct Scratch {
        Array input, output;
        std::unique_ptr<Scratch> child;
        std::size_t storage_bytes(std::size_t item) const noexcept {
            return (input.size()+output.size())*item+(child?sizeof(Scratch)+child->storage_bytes(item):0);
        }
    };

    // The caller holds the runtime lock. Input and output must not overlap.
    void apply(Runtime& runtime, Array& out, const Array& in, bool adjoint, Scratch& scratch,
               Complex alpha = 1) const;

private:
    struct Data;
    explicit OperatorAction(std::shared_ptr<const Data> data) : data_(std::move(data)) {}
    std::shared_ptr<const Data> data_;
};

struct OperatorTerm {
    OperatorAction action;
    Index coefficient;
    Index conjugate_coefficient;

    OperatorTerm(OperatorAction action, Index coefficient, Index conjugate_coefficient)
        : action(std::move(action)), coefficient(coefficient), conjugate_coefficient(conjugate_coefficient) {}
};

} // namespace hb
