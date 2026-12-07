#pragma once

#include "runtime/runtime.hpp"

#include <functional>
#include <utility>

namespace hb {

using ScalarCallback = std::function<Complex(double)>;

// Validate register references and mark dependence on time or on a callback.
std::vector<bool> timed_registers(const std::vector<Instruction>& code,
                                  const std::vector<ScalarCallback>& callbacks);

// Keep the original register numbers while pruning unused instructions.
// The caller controls when cached registers must be evaluated again.
class ScalarProgram {
public:
    ScalarProgram() = default;
    ScalarProgram(const std::vector<Instruction>& code, std::vector<bool> live);

    bool uses_callbacks() const noexcept { return !callbacks_.empty(); }
    const Array& registers() const noexcept { return registers_; }
    void evaluate(Runtime& rt, double time, const std::vector<ScalarCallback>& callbacks);

private:
    std::vector<Instruction> instructions_;
    std::vector<std::pair<std::size_t, std::size_t>> callbacks_;
    Program program_;
    Array registers_;
};

} // namespace hb
