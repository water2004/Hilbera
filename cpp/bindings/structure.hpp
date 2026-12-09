#pragma once
#include "algebra/coordinates.hpp"
#include <nanobind/nanobind.h>
namespace hb::bindings {
algebra::CoordinateRelationPtr as_relation(nanobind::handle value);
nanobind::object relation_object(const algebra::CoordinateRelationPtr& value);
void bind_structure(nanobind::module_& module);
}
