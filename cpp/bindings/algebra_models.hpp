#pragma once
#include "algebra/models.hpp"
#include "bindings/foreign.hpp"
#include <nanobind/nanobind.h>
namespace hb::bindings {
std::shared_ptr<const algebra::StageMetadata> stage_metadata(nanobind::handle);
nanobind::object stage_object(const std::shared_ptr<const algebra::StageMetadata>&);
algebra::DynamicsPtr as_dynamics(nanobind::handle);
algebra::MapPtr as_map(nanobind::handle);
algebra::InstrumentPtr as_instrument(nanobind::handle);
void bind_algebra_models(nanobind::module_&);
}
