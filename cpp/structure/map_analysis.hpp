#pragma once

#include "algebra/models.hpp"

namespace hb::structure {

// A certificate of the complete equality M = local tensor I_spectator.
// Both endpoints factor with the same spectator. This is stronger than a
// statement about one RHS, a support rectangle, or an approximately idle axis.
// `factored` is the existing bound local-map representation of that equality;
// all mathematical operations can consume it without repeating the proof.
struct MapTensorFactor {
    algebra::MapPtr local;
    algebra::Space spectator;
    algebra::MapPtr factored;
};

// Only bound maps have an unambiguous scope. A missing result means no useful
// factor was proved within the analysis budget, not that none exists.
std::shared_ptr<const MapTensorFactor> map_tensor_factor(const algebra::MapPtr&);

// Complete action on End(source): sum coefficient * left * X * right.
// Right multiplication is written without an implicit conjugation. Kraus
// amplitudes, compositions and tensor extensions use this same proof.
struct BilateralTerm { algebra::Expr coefficient, left, right; };
struct BilateralView {
    algebra::Space source, target;
    std::vector<BilateralTerm> terms;
};
struct SylvesterForm { algebra::Expr left, right; };
// Exact decomposition L(X)=AX+XB+sum c_j C_j X D_j. A numerical
// preconditioner may use the principal part, but the remainder is never
// removed from the mathematical action or full-domain inverse analysis.
struct SylvesterSplit {
    SylvesterForm principal;
    std::vector<BilateralTerm> remainder;
};
struct SylvesterInverseBound {
    std::shared_ptr<const SylvesterSplit> split;
    // Outward-rounded consequences of exact rational complete-domain bounds:
    // Hermitian(M)>=alpha*I, ||R||_F<=rho<alpha, q=rho/alpha.
    double contraction=0., inverse_norm=0.;
};
std::shared_ptr<const SylvesterInverseBound> map_sylvester_inverse_bound(const algebra::MapPtr&);
std::shared_ptr<const BilateralView> map_bilateral_action(const algebra::MapPtr&);
std::shared_ptr<const SylvesterForm> map_sylvester_form(const algebra::MapPtr&);
std::shared_ptr<const SylvesterSplit> map_sylvester_split(const algebra::MapPtr&);

} // namespace hb::structure
