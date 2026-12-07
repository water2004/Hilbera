#pragma once

#include "runtime.hpp"

#include <cmath>
#include <cstddef>
#include <functional>

namespace hb {

using ScalarLookup = std::function<Complex(std::size_t, double)>;

// Instructions are in dependency order; register i holds instruction i's value.
inline void evaluate_scalar(const Instruction* code, std::size_t size, double time,
                            Complex* registers, const ScalarLookup& callback = {}) {
    for (std::size_t i = 0; i < size; ++i) {
        const auto& instr = code[i];
        const auto operand = [&](std::int32_t index) -> const Complex& {
            if (index < 0 || static_cast<std::size_t>(index) >= i)
                throw std::invalid_argument("scalar operand is not an earlier register");
            return registers[index];
        };
        auto& out = registers[i];
        switch (instr.op) {
        case Op::constant: out = Complex(instr.re, instr.im); break;
        case Op::time: out = time; break;
        case Op::callback:
            if (instr.a < 0 || !callback)
                throw std::invalid_argument("scalar instruction requires a callback");
            out = callback(static_cast<std::size_t>(instr.a), time);
            break;
        case Op::add: out = operand(instr.a) + operand(instr.b); break;
        case Op::multiply: out = operand(instr.a) * operand(instr.b); break;
        case Op::divide: out = operand(instr.a) / operand(instr.b); break;
        case Op::negate: out = -operand(instr.a); break;
        case Op::power: {
            const auto base = operand(instr.a), exponent = operand(instr.b);
            // Match the device evaluator; complex exp(exponent * log(0)) is indeterminate.
            if (exponent.imag() == 0 && base.imag() == 0 && base.real() >= 0)
                out = Complex(std::pow(base.real(), exponent.real()), base.imag());
            else
                out = std::pow(base, exponent);
            break;
        }
        case Op::conjugate: out = std::conj(operand(instr.a)); break;
        case Op::exp: out = std::exp(operand(instr.a)); break;
        case Op::sin: out = std::sin(operand(instr.a)); break;
        case Op::cos: out = std::cos(operand(instr.a)); break;
        case Op::sqrt: out = std::sqrt(operand(instr.a)); break;
        case Op::log: out = std::log(operand(instr.a)); break;
        case Op::abs: out = std::abs(operand(instr.a)); break;
        default: throw std::invalid_argument("unknown scalar instruction");
        }
    }
}

} // namespace hb
