#pragma once
#include "algebra/configurations.hpp"
#include <nanobind/nanobind.h>
#include <limits>

namespace nanobind::detail {
template <> struct type_caster<hb::algebra::BigInt> {
    NB_TYPE_CASTER(hb::algebra::BigInt, const_name("int"));
    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        if (!PyLong_Check(src.ptr()) || PyBool_Check(src.ptr())) return false;
        try {
            // Basis indices, dimensions and ordinary powers fit in one native
            // word. Preserve arbitrary integers without routing every small
            // value through a decimal string and a multiprecision parser.
            int overflow = 0;
            const auto small = PyLong_AsLongLongAndOverflow(src.ptr(), &overflow);
            if (!overflow && !PyErr_Occurred()) {
                value = small;
                return true;
            }
            if (PyErr_Occurred()) return false;
            value = hb::algebra::BigInt(nanobind::str(src).c_str());
            return true;
        } catch (...) { return false; }
    }
    static handle from_cpp(const Value& value, rv_policy, cleanup_list*) noexcept {
        try {
            if (value >= std::numeric_limits<long long>::min() &&
                value <= std::numeric_limits<long long>::max())
                return PyLong_FromLongLong(value.template convert_to<long long>());
            if (value >= 0 && value <= std::numeric_limits<unsigned long long>::max())
                return PyLong_FromUnsignedLongLong(value.template convert_to<unsigned long long>());
            auto decimal = value.str();
            return PyLong_FromString(decimal.data(), nullptr, 10);
        } catch (...) { return {}; }
    }
};
} // namespace nanobind::detail
