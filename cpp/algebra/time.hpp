#pragma once

#include "algebra/expression.hpp"

namespace hb::algebra {

// Disjoint half-open intervals in the same absolute time coordinate as t.
// Children are the default followed by one scalar expression per interval.
struct PiecewiseIntervals final : LeafData {
    std::vector<std::pair<double,double>> intervals;
    explicit PiecewiseIntervals(std::vector<std::pair<double,double>> values)
        : intervals(std::move(values)) {}
};

Expr piecewise_expression(std::vector<std::pair<double,double>> intervals,
                         std::vector<Expr> values, Expr otherwise);
std::size_t piecewise_child(const Expr& expression, double time);
std::vector<double> time_breakpoints(const std::vector<Expr>& expressions,
                                     double start, double duration);
// Select only the locally active piece, retaining absolute t and every other
// symbolic coefficient. This is interval restriction, not a frozen time sample.
Expr time_branch(const Expr& expression, double time);

} // namespace hb::algebra
