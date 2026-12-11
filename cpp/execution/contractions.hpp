#pragma once

#include "execution/context.hpp"
#include "structure/outer_products.hpp"

namespace hb::execution {

struct ContractionResult {
    Complex value{};
    // An a-posteriori rounding allowance. It is numerical error information,
    // never a strict zero, positivity or rank certificate.
    double error=0;
    bool reliable=true;
};

// A numerical preparation of the existing OuterView. The expression DAG
// remains the mathematical owner; these optional QR coordinates only serve
// contractions and are charged to Context's existing bounded numerical pool.
struct OuterContraction {
    ContractionResult square;
    std::optional<double> log_norm;
    Array left_basis,right_basis,core;
    double log_scale=0,relative_norm_error=0;
    std::size_t bytes() const {
        return sizeof(*this)+(left_basis.allocation_size()+right_basis.allocation_size()+core.allocation_size())*item_bytes;
    }
    std::size_t item_bytes=16;
};

// Null means no economical outer-product proof was available. A false
// reliability flag requests the caller's stable/exact bounded fallback.
std::optional<ContractionResult> checked_outer_inner(Context&,const algebra::Expr&,
    const algebra::Expr&,bool same=false);
std::optional<ContractionResult> checked_outer_trace(Context&,const algebra::Expr&);
std::optional<double> checked_outer_log_norm(Context&,const algebra::Expr&,NormBound = NormBound::estimate);
algebra::Expr resident_outer(Context&,const structure::OuterView&,const algebra::Expr& original = {});
algebra::Expr outer_action(Context&,const structure::OuterView&,const algebra::Expr& ket);
algebra::Expr outer_partial_trace(Context&,const structure::OuterView&,
    const algebra::Space& kept,const algebra::Space& discarded);

} // namespace hb::execution
