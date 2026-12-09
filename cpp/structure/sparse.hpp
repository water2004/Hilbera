#pragma once

#include "structure/relations.hpp"
#include "structure/scalar_proof.hpp"
#include <complex>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>

namespace hb::structure {

template<class Number> using CoordinatesOf = std::map<Coordinate, Number>;
using SparseEntries = CoordinatesOf<std::complex<double>>;
using ExactEntries = CoordinatesOf<algebra::ExactComplex>;
using ScalarValueResolver = std::function<std::complex<double>(const algebra::Expr&)>;

struct CSR {
    std::vector<std::int64_t> offsets, columns;
    std::vector<std::complex<double>> values;
};
CSR csr_entries(std::size_t rows, const SparseEntries& entries);
std::optional<SparseEntries> sparse_coordinates(const algebra::Expr& expression,
                                               const ScalarValueResolver& scalar = {},
                                               std::size_t limit = coordinate_capacity);
std::optional<SparseEntries> sparse_coordinates(const algebra::Expr& expression,
                                               const ScalarValueResolver& scalar,
                                               algebra::ProofBudget& budget);
std::optional<ExactEntries> exact_coordinates(const algebra::Expr& expression,
                                            algebra::ProofBudget& budget);
SparseEntries sparse_adjoint(const SparseEntries&);
ExactEntries exact_adjoint(const ExactEntries&);
void sparse_accumulate(SparseEntries&, const SparseEntries&, std::complex<double> weight = 1.);
void sparse_accumulate(SparseEntries&, const SparseEntries&, std::complex<double> weight,
                       algebra::ProofBudget& budget);
void exact_accumulate(ExactEntries&, const ExactEntries&, const algebra::ExactComplex& weight,
                      algebra::ProofBudget& budget);
SparseEntries sparse_multiply(const SparseEntries&, const SparseEntries&, std::size_t limit = coordinate_capacity);
SparseEntries sparse_multiply(const SparseEntries&, const SparseEntries&, algebra::ProofBudget& budget);
ExactEntries exact_multiply(const ExactEntries&, const ExactEntries&, algebra::ProofBudget& budget);

} // namespace hb::structure
