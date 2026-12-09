#include "algebra_spaces.hpp"
#include "algebra_integer.hpp"
#include "algebra/spaces.hpp"
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace hb::algebra;
namespace {
std::int64_t python_hash(std::size_t value) {
    const auto result = static_cast<std::int64_t>(value);
    return result == -1 ? -2 : result;
}
nb::tuple archive_python(Config root) {
    ConfigArchive state;
    {
        nb::gil_scoped_release release;
        state=archive(std::move(root));
    }
    nb::list records;
    for (const auto& r : state.records) {
        if (r.kind == ConfigKind::product) records.append(nb::make_tuple(1, nb::tuple(nb::cast(r.parts))));
        else records.append(nb::make_tuple(0, r.variable, r.low, r.high));
    }
    return nb::make_tuple(state.root, nb::tuple(records));
}
Config restore_python(nb::tuple state) {
    if (state.size() != 2) throw std::invalid_argument("invalid configuration DAG archive");
    ConfigArchive a{nb::cast<std::size_t>(state[0]), {}};
    for (const auto& raw : nb::cast<nb::tuple>(state[1])) {
        auto record = nb::cast<nb::tuple>(raw);
        if(record.size()==0)throw std::invalid_argument("invalid configuration DAG archive record");
        const auto kind = nb::cast<int>(record[0]);
        if (kind == 1 && record.size() == 2)
            a.records.push_back({ConfigKind::product, {}, 0, 0, nb::cast<std::vector<std::size_t>>(record[1])});
        else if (kind == 0 && record.size() == 4)
            a.records.push_back({ConfigKind::decision, nb::cast<Identity>(record[1]), nb::cast<std::size_t>(record[2]), nb::cast<std::size_t>(record[3]), {}});
        else throw std::invalid_argument("invalid configuration DAG archive record");
    }
    nb::gil_scoped_release release;
    return restore(a);
}
nb::tuple space_archive(const Space& space) {
    nb::list atoms;
    for (const auto& p : space.atoms()) atoms.append(nb::make_tuple(p.identity, p.dimension));
    return nb::make_tuple(archive_python(space.family()), nb::tuple(atoms));
}
Space space_restore(nb::tuple state) {
    if (state.size() != 2) throw std::invalid_argument("invalid native space archive");
    auto root = restore_python(nb::cast<nb::tuple>(state[0]));
    std::vector<Primitive> atoms;
    for (const auto& raw : nb::cast<nb::tuple>(state[1])) {
        auto p = nb::cast<nb::tuple>(raw);
        if(p.size()!=2)throw std::invalid_argument("invalid native primitive-space archive record");
        atoms.push_back({nb::cast<Identity>(p[0]), nb::cast<std::size_t>(p[1])});
    }
    nb::gil_scoped_release release;
    return from_family(root, atoms);
}
}

void bind_algebra_spaces(nb::module_& module) {
    using nogil = nb::call_guard<nb::gil_scoped_release>;
    nb::exception<AlgebraError>(module, "SpaceError", PyExc_TypeError);
    nb::class_<ConfigNode>(module, "Configuration")
        .def("__hash__", [](const ConfigNode& n) { return python_hash(n.hash_value); })
        .def("__eq__", [](const ConfigNode& a, const ConfigNode& b) { return a.equals(b); }, nogil())
        .def_prop_ro("support", [](const ConfigNode& n) { return n.support; })
        .def_prop_ro("count", [](const ConfigNode& n) { return n.count; })
        .def("archive", &archive_python)
        .def("node_count", &node_count, nogil());
    nb::class_<Decision, ConfigNode>(module, "ConfigurationDecision")
        .def(nb::new_([](Identity id, Config low, Config high) { return std::make_shared<Decision>(std::move(id), std::move(low), std::move(high)); }))
        .def_ro("variable", &Decision::variable)
        .def_ro("low", &Decision::low)
        .def_ro("high", &Decision::high);
    nb::class_<Product, ConfigNode>(module, "ConfigurationProduct")
        .def(nb::new_([](std::vector<Config> parts) { return std::make_shared<Product>(std::move(parts)); }))
        .def_ro("parts", &Product::parts);
    module.def("configuration_zero", &zero_family);
    module.def("configuration_one", &unit_family);
    module.def("configuration_atom", &atom, nogil());
    module.def("configuration_node", &decision, nogil());
    module.def("configuration_multiply", &multiply, nogil());
    module.def("configuration_union", &family_union, nogil());
    module.def("configuration_intersection", &family_intersection, nogil());
    module.def("configuration_difference", &family_difference, nogil());
    module.def("configuration_product", &family_product, nogil());
    module.def("configuration_project", &family_project, nogil());
    module.def("configuration_contains", &contains, nogil());
    module.def("configuration_factors", &factor_roots, nogil());
    module.def("configuration_children", &children, nogil());
    module.def("configuration_weighted_dimension", &weighted_dimension, nogil());
    module.def("configuration_restore", &restore_python);
    nb::enum_<SpaceKind>(module, "SpaceKind")
        .value("empty", SpaceKind::empty).value("unit", SpaceKind::unit)
        .value("primitive", SpaceKind::primitive).value("tensor", SpaceKind::tensor).value("sum", SpaceKind::sum);
    nb::class_<Space>(module, "MathSpace", nb::is_weak_referenceable())
        .def(nb::init<>())
        .def_static("unit", &Space::unit)
        .def_static("primitive", nb::overload_cast<std::size_t>(&Space::primitive), nogil())
        .def_static("restore_primitive", nb::overload_cast<Identity,std::size_t>(&Space::primitive), nogil())
        .def_static("restore", &space_restore)
        .def("archive", &space_archive)
        .def_prop_ro("kind", &Space::kind)
        .def_prop_ro("dim", &Space::dim)
        .def_prop_ro("family", &Space::family)
        .def_prop_ro("identities", &Space::identities)
        .def_prop_ro("parts", &Space::parts)
        .def_prop_ro("primitives", [](const Space& s) {
            std::vector<Space> out;
            for (const auto& p : s.atoms()) out.push_back(Space::primitive(p.identity, p.dimension));
            return out;
        }, nogil())
        .def("is_empty", &Space::is_empty)
        .def("is_unit", &Space::is_unit)
        .def("numeric_dim", &Space::numeric_dim)
        .def("__hash__", [](const Space& s) { return python_hash(s.hash()); })
        .def("__eq__", &Space::operator==, nogil())
        .def("__lt__", &space_order, nogil());
    module.def("space_from_family", [](Config root, const std::vector<Space>& declarations) {
        std::vector<Primitive> atoms;
        for (const auto& s : declarations) atoms.insert(atoms.end(), s.atoms().begin(), s.atoms().end());
        return from_family(root, atoms);
    }, nogil());
    module.def("space_tensor", &tensor_product, nogil());
    module.def("space_sum", &direct_sum, nogil());
    module.def("space_factors", &factors, nogil());
    module.def("space_sectors", &sectors, nogil());
    module.def("space_is_subspace", &is_subspace, nogil());
    module.def("space_intersection", &intersection_space, nogil());
    module.def("space_difference", &difference_space, nogil());
    module.def("space_tensor_quotient", &tensor_quotient, nogil());
    module.def("space_contexts", &context_spaces, nogil());
    module.def("space_common_contexts", &common_contexts, nogil());
    module.def("space_coordinate_at", &coordinate_at, nogil());
    module.def("space_coordinate_index", &coordinate_index, nogil());
    module.def("space_inclusion_indices", &inclusion_indices, nogil());
    module.def("space_tensor_indices", &tensor_indices, nogil());
}
