#pragma once
#include "algebra/models.hpp"

namespace hb::structure {
algebra::MathematicalProperties expression_properties(const algebra::Expr&);
algebra::MapProperties map_properties(const algebra::MapPtr&);
algebra::Expr resolve_state_expression(const algebra::Expr&);
algebra::Expr declare_density(const algebra::Expr&);
algebra::Expr joint_states(const std::vector<algebra::Expr>&);
// Numerical execution preserves mathematical provenance without using it as
// an exact coordinate/zero certificate.
algebra::Expr evaluated_properties(const algebra::Expr& result,const algebra::Expr& original);
algebra::Expr map_result_properties(const algebra::Expr& result,const algebra::MapPtr&,
                                   const algebra::Expr& input);
} // namespace hb::structure
