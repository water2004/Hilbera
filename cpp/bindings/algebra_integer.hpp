#pragma once
#include "algebra/configurations.hpp"
#include <nanobind/nanobind.h>

namespace nanobind::detail {
template <> struct type_caster<hb::algebra::BigInt> {
    NB_TYPE_CASTER(hb::algebra::BigInt, const_name("int"));
    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        if (!PyLong_Check(src.ptr()) || PyBool_Check(src.ptr())) return false;
        try {
            value = hb::algebra::BigInt(nanobind::str(src).c_str());
            return true;
        } catch (...) { return false; }
    }
    static handle from_cpp(const Value& value, rv_policy, cleanup_list*) noexcept {
        try {
            auto decimal = value.str();
            return PyLong_FromString(decimal.data(), nullptr, 10);
        } catch (...) { return {}; }
    }
};
} // namespace nanobind::detail
