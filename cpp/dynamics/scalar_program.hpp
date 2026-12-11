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
    // Registers keep the scalar program's double precision on both runtimes.
    std::size_t storage_bytes() const noexcept {
        return instructions_.capacity()*sizeof(Instruction)+callbacks_.capacity()*sizeof(callbacks_[0])+roots_.capacity()*sizeof(std::size_t)
             +program_.size*sizeof(Instruction)+registers_.size()*sizeof(Complex);
    }

private:
    std::vector<Instruction> instructions_;
    std::vector<std::pair<std::size_t, std::size_t>> callbacks_;
    std::vector<std::size_t> roots_;
    bool selective_=false;
    Program program_;
    Array registers_;
};

} // namespace hb
