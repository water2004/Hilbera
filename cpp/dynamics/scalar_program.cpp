#include "scalar_program.hpp"

#include <cmath>

namespace hb {
namespace {

bool unary(Op op) {
    switch (op) {
    case Op::negate: case Op::conjugate: case Op::exp: case Op::sin: case Op::cos:
    case Op::sqrt: case Op::log: case Op::abs:
        return true;
    default:
        return false;
    }
}

bool binary(Op op) {
    return op == Op::add || op == Op::multiply || op == Op::divide || op == Op::power || op == Op::select_interval;
}

} // namespace

std::vector<bool> timed_registers(const std::vector<Instruction>& code,
                                  const std::vector<ScalarCallback>& callbacks) {
    std::vector<bool> dynamic(code.size());
    for (std::size_t i = 0; i < code.size(); ++i) {
        const auto& ins = code[i];
        const auto operand = [&](std::int32_t arg) {
            if (arg < 0 || static_cast<std::size_t>(arg) >= i)
                throw std::invalid_argument("invalid scalar instruction operand");
            return dynamic[arg];
        };
        if (binary(ins.op)) {
            const bool left = operand(ins.a), right = operand(ins.b);
            dynamic[i] = left || right || ins.op == Op::select_interval;
        } else if (unary(ins.op)) {
            dynamic[i] = operand(ins.a);
        } else if (ins.op == Op::time) {
            dynamic[i] = true;
        } else if (ins.op == Op::callback) {
            if (ins.a < 0 || static_cast<std::size_t>(ins.a) >= callbacks.size() || !callbacks[ins.a])
                throw std::invalid_argument("invalid scalar callback index");
            dynamic[i] = true;
        } else if (ins.op != Op::constant) {
            throw std::invalid_argument("unknown scalar instruction");
        }
    }
    return dynamic;
}

ScalarProgram::ScalarProgram(const std::vector<Instruction>& code, std::vector<bool> live) {
    for(std::size_t i=0;i<live.size();++i)if(live[i])roots_.push_back(i);
    for (std::size_t i = code.size(); i-- > 0;) {
        if (!live[i])
            continue;
        const auto op = code[i].op;
        if (unary(op) || binary(op))
            live[code[i].a] = true;
        if (binary(op))
            live[code[i].b] = true;
    }
    for (std::size_t i = 0; i < code.size(); ++i) {
        if (!live[i])
            continue;
        instructions_.resize(i + 1, {Op::constant});
        selective_=selective_||code[i].op==Op::select_interval;
        if (code[i].op == Op::callback)
            callbacks_.emplace_back(i, code[i].a);
        else
            instructions_[i] = code[i];
    }
}

void ScalarProgram::evaluate(Runtime& rt, double time, const std::vector<ScalarCallback>& functions) {
    if (instructions_.empty())
        return;
    if (!registers_.storage)
        registers_ = rt.registers(instructions_.size());
    std::vector<bool> active;
    if(selective_&&!callbacks_.empty()){
        active.resize(instructions_.size());
        for(auto root:roots_)active[root]=true;
        for(std::size_t i=instructions_.size();i-->0;)if(active[i]){
            const auto& instruction=instructions_[i];
            if(instruction.op==Op::select_interval)
                active[instruction.re<=time&&time<instruction.im?instruction.a:instruction.b]=true;
            else{
                if(unary(instruction.op)||binary(instruction.op))active[instruction.a]=true;
                if(binary(instruction.op))active[instruction.b]=true;
            }
        }
    }
    for (const auto& [instruction, function] : callbacks_) {
        if(selective_&&!active[instruction])continue;
        const Complex value = functions[function](time);
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
            throw std::runtime_error("scalar callback returned a nonfinite value");
        instructions_[instruction] = {Op::constant, 0, 0, value.real(), value.imag()};
    }
    if (!program_.storage || uses_callbacks())
        program_ = rt.program(instructions_);
    rt.evaluate(program_, time, registers_);
}

} // namespace hb
