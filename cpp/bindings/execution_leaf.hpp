#pragma once
#include "algebra/expression.hpp"
#include <nanobind/nanobind.h>

namespace hb::execution { class Context; }
namespace hb::bindings {
nanobind::object python_execution(const std::shared_ptr<hb::execution::Context>&);
algebra::Expr parse_resident_leaf(nanobind::tuple args, const algebra::Space& source,
                                  const algebra::Space& target, bool scoped);
nanobind::tuple resident_arguments(const algebra::Expr& expression);
void bind_execution(nanobind::module_& module);
}
