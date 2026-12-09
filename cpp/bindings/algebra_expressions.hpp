#pragma once
#include "algebra/expression.hpp"
#include "bindings/foreign.hpp"
#include <nanobind/nanobind.h>

namespace hb::bindings {
algebra::Expr as_expression(nanobind::handle);
void bind_algebra_expressions(nanobind::module_&);
}
