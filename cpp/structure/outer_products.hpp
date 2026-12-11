#pragma once

#include "algebra/expression.hpp"

namespace hb::structure {

// A proved finite outer sum X = sum c u v*. The vectors may themselves be
// correlated or factored expressions. The number of terms is a rank upper
// bound, not a numerical rank or a Schmidt-rank certificate.
struct OuterTerm { algebra::Expr coefficient,left,right; };
struct OuterView {
    algebra::Space source,target;
    std::vector<OuterTerm> terms;
    algebra::BigInt elements() const;
    algebra::BigInt gram_work() const;
    bool profitable(bool gram = false) const;
};
using OuterPtr=std::shared_ptr<const OuterView>;

// Only algebraic construction establishes this relation. Numerical entries,
// singular values and resident arrays are never inspected by the reader.
OuterPtr outer_products(const algebra::Expr&);
algebra::Expr outer_expression(const OuterView&);

} // namespace hb::structure
