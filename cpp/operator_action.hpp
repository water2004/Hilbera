#pragma once

#include "runtime.hpp"

#include <utility>

namespace hb {

// Immutable, runtime-owned endomorphism. The CSR adjoint and lift permutations
// are supplied by lowering, in the same numerical coordinates as the forward action.
class OperatorAction {
public:
    explicit OperatorAction(Array matrix);
    OperatorAction(SparseArray forward, SparseArray adjoint);
    // Rates are the caller-proved diagonal of the forward CSR matrix.
    OperatorAction(SparseArray forward, SparseArray adjoint, Array diagonal_rates);
    OperatorAction(OperatorAction local, std::size_t spectators, Indices gather = {}, Indices restore = {});
    OperatorAction(OperatorAction left, OperatorAction right);
    static OperatorAction compose(OperatorAction left, OperatorAction right);

    std::size_t dimension() const noexcept;
    const Array* dense() const noexcept;
    const Array* diagonal_rates() const noexcept;

    struct Scratch {
        Array input, output;
        std::unique_ptr<Scratch> child;
    };

    // The caller holds the runtime lock. Input and output must not overlap.
    void apply(Runtime& runtime, Array& out, const Array& in, bool adjoint, Scratch& scratch) const;

private:
    struct Data;
    explicit OperatorAction(std::shared_ptr<const Data> data) : data_(std::move(data)) {}
    std::shared_ptr<const Data> data_;
};

struct OperatorTerm {
    OperatorAction action;
    Index coefficient;
    Index conjugate_coefficient;

    OperatorTerm(Array matrix, Index coefficient)
        : action(std::move(matrix)), coefficient(coefficient), conjugate_coefficient(-1) {}
    OperatorTerm(Term term) : OperatorTerm(std::move(term.matrix), term.coefficient) {}
    OperatorTerm(OperatorAction action, Index coefficient, Index conjugate_coefficient)
        : action(std::move(action)), coefficient(coefficient), conjugate_coefficient(conjugate_coefficient) {}
};

} // namespace hb
