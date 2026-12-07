#include "dynamics.hpp"
#include "density_ops.hpp"
#include "exponential.hpp"
#include "sparse_exponential.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace hb {
using runtime_ops::check_finite;
using runtime_ops::identity;
using runtime_ops::scratch_view;

namespace {

constexpr Complex minus_i{0, -1};
constexpr std::size_t cache_limit = 12;
constexpr std::size_t attempt_limit = 1000000;
constexpr double quarter_pi = 0.78539816339744830962;
enum class Flow { coherent, no_jump, density };

bool finite(Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

template<class Weight>
Integrator::Result sparse_amplitude(Runtime& rt, const OperatorAction& drift, const Array& state,
                                   double elapsed, const Clock& clock, double initial_weight,
                                   double threshold, Weight weight) {
    const double remaining = clock.duration - elapsed;
    // An error in survival moves the event in time, which can amplify the
    // phase error at the jump when the coherent motion is much faster than decay.
    const double rtol = threshold < 0 ? clock.rtol : std::max(8 * epsilon(rt), clock.rtol / 16);
    const auto scale = contractive_scale(remaining * drift.norm_bound(), rtol, rt.fp32);
    OperatorAction::Scratch scratch;
    const auto apply = [&](Array& out, const Array& in, double alpha) {
        drift.apply(rt, out, in, false, scratch, alpha);
    };
    auto next = rt.empty(state.rows, state.cols);
    if (!scale.steps) {
        const auto propagate = [&](Array& out, double duration, bool) {
            out = detail::sparse_exponential_action(rt, state, duration, rtol, clock.atol,
                [&](Array& target, const Array& in) { apply(target, in, 1); });
        };
        if (threshold < 0) {
            propagate(next, remaining, false);
            return {next, clock.duration, false};
        }
        return exact_wait(rt, next, elapsed, clock, initial_weight, threshold, propagate, weight);
    }

    auto current = rt.copy(state);
    double left = elapsed, left_weight = initial_weight;
    TaylorStep polynomial(rt, state);
    for (std::size_t j = 1; j <= scale.steps; ++j) {
        const double right = (j == scale.steps) ? clock.duration : elapsed + remaining * (double(j) / scale.steps);
        const double step = right - left;
        polynomial.apply(next, current, step, scale.degree, apply);
        if (threshold >= 0) {
            const double survival = weight(next);
            if (survival <= threshold) {
                // Locate the jump from this left endpoint, not by repeatedly
                // propagating the whole no-jump interval from its initial state.
                Clock segment = clock;
                segment.duration = step;
                auto result = exact_wait(rt, next, 0, segment, left_weight, threshold,
                    [&](Array& out, double h, bool) { polynomial.apply(out, current, h, scale.degree, apply); },
                    weight);
                result.time += left;
                return result;
            }
            left_weight = survival;
        }
        std::swap(current, next);
        left = right;
    }
    if (threshold >= 0 && left_weight > initial_weight * (1 + std::max(64 * epsilon(rt), 16 * clock.rtol)))
        throw std::runtime_error("non-physical no-jump survival probability");
    return {current, clock.duration, false};
}

std::vector<bool> recycle_mask(std::size_t count, const std::vector<Index>& silent) {
    std::vector<bool> recycle(count, true);
    for (const auto index : silent) {
        if (index < 0 || static_cast<std::size_t>(index) >= count || !recycle[index])
            throw std::invalid_argument("silent indices must identify distinct collapse channels");
        recycle[index] = false;
    }
    return recycle;
}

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
    return op == Op::add || op == Op::multiply || op == Op::divide || op == Op::power;
}

struct Vm {
    std::vector<Instruction> instructions;
    std::vector<std::pair<std::size_t, std::size_t>> callbacks;
    Program program;
    Array registers;

    void evaluate(Runtime& rt, double time, const std::vector<ScalarCallback>& functions) {
        if (instructions.empty())
            return;
        if (!registers.storage)
            registers = rt.registers(instructions.size());
        for (const auto& [instruction, function] : callbacks) {
            const Complex value = functions[function](time);
            if (!finite(value))
                throw std::runtime_error("scalar callback returned a nonfinite value");
            instructions[instruction] = {Op::constant, 0, 0, value.real(), value.imag()};
        }
        if (!program.storage || !callbacks.empty())
            program = rt.program(instructions);
        rt.evaluate(program, time, registers);
    }
};

} // namespace

struct Generator::Impl {
    struct Group {
        std::vector<OperatorTerm> terms;
        std::vector<SeriesTerm> dense_terms, diagonal_terms;
        bool timed = false;
        bool ready = false;
        Array matrix, loss;
        double time = std::numeric_limits<double>::quiet_NaN();

        bool dense() const { return dense_terms.size() == terms.size(); }
        bool diagonal() const { return diagonal_terms.size() == terms.size(); }
    };

    struct TermScratch {
        OperatorAction::Scratch action;
        Array raw, scaled;

        void apply(Runtime& rt, Array& out, const Array& in, const Group& group,
                   const Array& registers, bool dual = false) {
            bool first = true;
            for (const auto& term : group.terms) {
                auto work = scratch_view(rt, raw, in.rows, in.cols);
                term.action.apply(rt, work, in, dual, action);
                const Index coefficient = dual ? term.conjugate_coefficient : term.coefficient;
                if (first) {
                    rt.series(out, {{work, coefficient}}, registers);
                    first = false;
                } else {
                    auto contribution = scratch_view(rt, scaled, in.rows, in.cols);
                    rt.series(contribution, {{work, coefficient}}, registers);
                    rt.linear(out, {out, contribution}, {1, 1});
                }
            }
            if (first)
                rt.fill(out, 0);
        }
    };

    struct Cached {
        Flow flow;
        double duration;
        std::vector<bool> recycle;
        Array exponential;
    };

    std::shared_ptr<Runtime> runtime;
    std::vector<ScalarCallback> callbacks;
    std::vector<Group> groups;
    std::size_t dim = 0;
    bool timed = false, has_collapse = false;
    const bool verified_hamiltonian;
    const std::optional<OperatorAction> static_drift;
    Vm coherent_vm, full_vm;
    Array coherent_g, full_g, static_g, h_diagonal, coherent_rates;
    Array materialize_basis, hermitian_work, hermitian_delta;
    Array check_basis, check_forward, check_dual, check_delta, check_ones;
    TermScratch matrix_scratch, check_scratch;
    std::vector<Indices> check_tiles;
    double coherent_time = std::numeric_limits<double>::quiet_NaN();
    double full_time = std::numeric_limits<double>::quiet_NaN();
    double coherent_register_time = std::numeric_limits<double>::quiet_NaN();
    double full_register_time = std::numeric_limits<double>::quiet_NaN();
    double h_checked_time = std::numeric_limits<double>::quiet_NaN();
    double h_diagonal_time = std::numeric_limits<double>::quiet_NaN();
    std::vector<Cached> cache;

    Impl(std::shared_ptr<Runtime> rt, std::vector<Instruction> code,
         std::vector<std::vector<OperatorTerm>> terms, std::vector<ScalarCallback> scalar_callbacks,
         bool verified, std::optional<OperatorAction> drift)
        : runtime(std::move(rt)), callbacks(std::move(scalar_callbacks)), verified_hamiltonian(verified),
          static_drift(std::move(drift)) {
        if (!runtime)
            throw std::invalid_argument("a generator requires a runtime");
        if (terms.empty())
            terms.emplace_back();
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
                dynamic[i] = left || right;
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
        const auto original_size = code.size();
        const auto valid = [&](Index i) { return i >= 0 && static_cast<std::size_t>(i) < original_size; };
        groups.reserve(terms.size());
        for (auto& source : terms) {
            has_collapse = has_collapse || (!groups.empty() && !source.empty());
            Group group;
            for (auto& term : source) {
                const auto n = term.action.dimension();
                if (!n || (dim && dim != n))
                    throw std::invalid_argument("generator terms must have a common operator dimension");
                if (!valid(term.coefficient))
                    throw std::invalid_argument("invalid term coefficient register");
                const auto* matrix = term.action.dense();
                if (!valid(term.conjugate_coefficient))
                    throw std::invalid_argument("invalid conjugate term coefficient register");
                if (matrix)
                    group.dense_terms.push_back({*matrix, term.coefficient});
                if (const auto* rates = term.action.diagonal_rates())
                    group.diagonal_terms.push_back({*rates, term.coefficient});
                dim = n;
                group.timed = group.timed || dynamic[term.coefficient] || dynamic[term.conjugate_coefficient];
            }
            timed = timed || group.timed;
            group.terms = std::move(source);
            groups.push_back(std::move(group));
        }
        if (static_drift && (!dim || static_drift->dimension() != dim))
            throw std::invalid_argument("static drift must match the generator dimension");
        coherent_vm = make_vm(code, 1);
        if (groups.size() > 1)
            full_vm = make_vm(code, groups.size());
    }

    Vm make_vm(const std::vector<Instruction>& code, std::size_t count) const {
        Vm vm;
        std::vector<bool> live(code.size());
        const bool needs_dual = !use_matrix();
        for (std::size_t i = 0; i < count; ++i) {
            for (const auto& term : groups[i].terms) {
                live[term.coefficient] = true;
                if (needs_dual)
                    live[term.conjugate_coefficient] = true;
            }
        }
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
            vm.instructions.resize(i + 1, {Op::constant});
            if (code[i].op == Op::callback)
                vm.callbacks.emplace_back(i, code[i].a);
            else
                vm.instructions[i] = code[i];
        }
        return vm;
    }

    Runtime& rt() const { return *runtime; }

    bool use_matrix() const { return dim <= exponential_limit; }

    const OperatorAction* proven_drift(bool full) const {
        return static_drift && (full || !has_collapse) ? &*static_drift : nullptr;
    }

    bool uses_callbacks() const { return !coherent_vm.callbacks.empty() || !full_vm.callbacks.empty(); }

    void begin_operation() {
        if (!uses_callbacks())
            return;
        // Mutable user closures can produce a different result at the same time
        // in the next public operation. Keep only truly constant groups ready.
        coherent_time = full_time = std::numeric_limits<double>::quiet_NaN();
        coherent_register_time = full_register_time = std::numeric_limits<double>::quiet_NaN();
        if (groups.front().timed)
            h_checked_time = h_diagonal_time = std::numeric_limits<double>::quiet_NaN();
        for (auto& group : groups) {
            if (group.timed)
                group.ready = false;
        }
    }

    void ensure(Array& a) {
        if (!a.storage)
            a = rt().empty(dim, dim);
    }

    bool hermitian(const Array& h, double tolerance) {
        auto dual = scratch_view(rt(), hermitian_work, h.rows, h.cols);
        auto delta = scratch_view(rt(), hermitian_delta, h.rows, h.cols);
        rt().transform(dual, h, h.cols != 1, true);
        rt().linear(delta, {h, dual}, {1, -1});
        const double scale = rt().max_abs(h);
        const double deviation = rt().max_abs(delta);
        return std::isfinite(scale) && std::isfinite(deviation) &&
               deviation <= std::max(tolerance, 16 * epsilon(rt())) * (1 + scale);
    }

    bool stale(const Group& group, double time) const {
        return !group.ready || (group.timed && group.time != time);
    }

    const Vm& vm_at(bool full, double time) {
        full = full && groups.size() > 1;
        auto& vm = full ? full_vm : coherent_vm;
        auto& previous = full ? full_register_time : coherent_register_time;
        if (!std::isfinite(previous) || ((full ? timed : groups.front().timed) && previous != time)) {
            previous = std::numeric_limits<double>::quiet_NaN();
            vm.evaluate(rt(), time, callbacks);
            previous = time;
        }
        return vm;
    }

    const Array& diagonal_h(const Vm& vm, double time) {
        const auto& h = groups.front();
        if (!std::isfinite(h_diagonal_time) || (h.timed && h_diagonal_time != time)) {
            if (!h_diagonal.storage)
                h_diagonal = rt().empty(dim, 1);
            rt().series(h_diagonal, h.diagonal_terms, vm.registers);
            h_diagonal_time = time;
        }
        return h_diagonal;
    }

    void update_group(std::size_t i, const Vm& vm, double time) {
        auto& group = groups[i];
        if (!stale(group, time))
            return;
        group.ready = false;
        ensure(group.matrix);
        if (group.dense()) {
            rt().series(group.matrix, group.dense_terms, vm.registers);
        } else {
            if (!materialize_basis.storage)
                materialize_basis = identity(rt(), dim);
            matrix_scratch.apply(rt(), group.matrix, materialize_basis, group, vm.registers);
        }
        if (i && !static_drift) {
            ensure(group.loss);
            rt().gemm(group.loss, group.matrix, group.matrix, true, false, 1, 0);
        }
        group.time = time;
        group.ready = true;
    }

    bool check_h(const Vm& vm, double time, double tolerance) {
        auto& h = groups.front();
        if (h.terms.empty())
            return true;
        if (h.diagonal())
            return hermitian(diagonal_h(vm, time), tolerance);
        if (use_matrix()) {
            update_group(0, vm, time);
            return hermitian(h.matrix, tolerance);
        }

        auto& r = rt();
        constexpr std::size_t width = 8;
        if (check_tiles.empty()) {
            check_ones = r.empty(width, 1);
            r.fill(check_ones, 1);
            for (std::size_t start = 0; start < dim; start += width) {
                std::vector<Index> diagonal;
                for (std::size_t j = 0; j < std::min(width, dim - start); ++j)
                    diagonal.push_back(static_cast<Index>(start + j + j * dim));
                check_tiles.push_back(r.indices(diagonal));
            }
        }
        double scale = 0, deviation = 0;
        for (const auto& indices : check_tiles) {
            const auto cols = indices.size;
            auto input = scratch_view(r, check_basis, dim, cols);
            auto forward = scratch_view(r, check_forward, dim, cols);
            auto dual = scratch_view(r, check_dual, dim, cols);
            auto delta = scratch_view(r, check_delta, dim, cols);
            r.fill(input, 0);
            r.scatter(input, check_ones.view(cols, 1), indices);
            check_scratch.apply(r, forward, input, h, vm.registers);
            check_scratch.apply(r, dual, input, h, vm.registers, true);
            r.linear(delta, {forward, dual}, {1, -1});
            scale = std::max(scale, r.max_abs(forward));
            deviation = std::max(deviation, r.max_abs(delta));
        }
        return std::isfinite(scale) && std::isfinite(deviation) &&
               deviation <= std::max(tolerance, 16 * epsilon(r)) * (1 + scale);
    }

    bool needs_h_check(double time) const {
        return !verified_hamiltonian && (!std::isfinite(h_checked_time) ||
                                         (groups.front().timed && h_checked_time != time));
    }

    void require_h(const Vm& vm, double time) {
        if (needs_h_check(time)) {
            if (!check_h(vm, time, 1e-12))
                throw std::invalid_argument("the total Hamiltonian must be finite and Hermitian");
            h_checked_time = time;
        }
    }

    void require_h(double time) {
        if (needs_h_check(time))
            require_h(vm_at(false, time), time);
    }

    const Vm& prepare(bool full, double time) {
        const auto& vm = vm_at(full, time);
        require_h(vm, time);
        return vm;
    }

    const Array* stationary_rates(bool full, double time) {
        if (const auto* proven = proven_drift(full)) {
            if (const auto* rates = proven->diagonal_rates()) {
                require_h(time);
                return rates;
            }
        }
        const auto& h = groups.front();
        if ((full && has_collapse) || h.timed || h.terms.empty() || !h.diagonal())
            return nullptr;
        if (!coherent_rates.storage) {
            const auto& vm = prepare(false, time);
            auto rates = rt().empty(dim, 1);
            rt().linear(rates, {diagonal_h(vm, time)}, {minus_i});
            coherent_rates = std::move(rates);
        }
        return &coherent_rates;
    }

    void prepare_recycling(const std::vector<bool>& recycle, double time) {
        for (std::size_t i = 0; i < recycle.size(); ++i) {
            if (recycle[i] && stale(groups[i + 1], time))
                update_group(i + 1, vm_at(true, time), time);
        }
    }

    const Array& generator(bool full, double time) {
        if (const auto* proven = proven_drift(full)) {
            require_h(time);
            if (!static_g.storage) {
                if (const auto* matrix = proven->dense()) {
                    static_g = *matrix;
                } else {
                    auto result = rt().empty(dim, dim);
                    OperatorAction::Scratch scratch;
                    proven->apply(rt(), result, identity(rt(), dim), false, scratch);
                    static_g = std::move(result);
                }
            }
            return static_g;
        }
        full = full && groups.size() > 1;
        auto& output = full ? full_g : coherent_g;
        auto& previous = full ? full_time : coherent_time;
        if (std::isfinite(previous) && (!(full ? timed : groups.front().timed) || time == previous))
            return output;
        previous = std::numeric_limits<double>::quiet_NaN();
        const auto& vm = prepare(full, time);
        const std::size_t count = full ? groups.size() : 1;
        for (std::size_t i = 0; i < count; ++i)
            update_group(i, vm, time);
        ensure(output);
        rt().linear(output, {groups.front().matrix}, {minus_i});
        for (std::size_t i = 1; i < count; ++i)
            rt().linear(output, {output, groups[i].loss}, {1, -0.5});
        previous = time;
        return output;
    }

    struct Action {
        Impl& impl;
        Flow flow;
        bool density;
        const std::vector<bool>& recycle;
        Array left;
        Array loss_input, loss_output, reflected, reflected_action, contribution, channel_left;
        TermScratch scratch;
        OperatorAction::Scratch drift_scratch;

        Action(Impl& owner, Flow kind, bool is_density, const std::vector<bool>& channels)
            : impl(owner), flow(kind), density(is_density), recycle(channels) {}

        bool recycles() const {
            return std::any_of(recycle.begin(), recycle.end(), [](bool value) { return value; });
        }

        const OperatorAction* proven_drift() const { return impl.proven_drift(flow != Flow::coherent); }

        bool constant() const {
            if (!proven_drift())
                return !(flow == Flow::coherent ? impl.groups.front().timed : impl.timed);
            if (!impl.verified_hamiltonian && impl.groups.front().timed)
                return false;
            for (std::size_t i = 0; i < recycle.size(); ++i) {
                if (recycle[i] && impl.groups[i + 1].timed)
                    return false;
            }
            return true;
        }

        void with_matrix(Array& out, const Array& in, const Array& g) {
            auto& rt = impl.rt();
            if (!density) {
                rt.gemm(out, g, in, false, false, 1, 0);
                return;
            }
            apply_density(rt, out, in, g, g, true, left, [&](auto add) {
                for (std::size_t i = 0; i < recycle.size(); ++i) {
                    if (recycle[i]) {
                        const auto& channel = impl.groups[i + 1].matrix;
                        add(channel, channel, true);
                    }
                }
            });
        }

        void drift(Array& out, const Array& in, const Vm* vm) {
            auto& r = impl.rt();
            if (const auto* proven = proven_drift()) {
                proven->apply(r, out, in, false, drift_scratch);
                return;
            }
            const auto& groups = impl.groups;
            scratch.apply(r, out, in, groups.front(), vm->registers);
            if (!groups.front().terms.empty())
                r.linear(out, {out}, {minus_i});
            if (flow == Flow::coherent)
                return;
            for (std::size_t i = 1; i < groups.size(); ++i) {
                if (groups[i].terms.empty())
                    continue;
                auto applied = scratch_view(r, loss_input, in.rows, in.cols);
                auto loss = scratch_view(r, loss_output, in.rows, in.cols);
                scratch.apply(r, applied, in, groups[i], vm->registers);
                scratch.apply(r, loss, applied, groups[i], vm->registers, true);
                r.linear(out, {out, loss}, {1, -0.5});
            }
        }

        void adjoints(Array& out, const Array& in) {
            auto& r = impl.rt();
            const auto d = impl.dim;
            for (std::size_t first = 0; first < in.size(); first += d * d) {
                auto target = out.view(d, d, first);
                r.transform(target, in.view(d, d, first), true, true);
            }
        }

        void channel_sandwich(Array& out, const Array& in, const Group& group, const Vm& vm) {
            auto& r = impl.rt();
            auto first = scratch_view(r, channel_left, in.rows, in.cols);
            auto dual = scratch_view(r, reflected, in.rows, in.cols);
            auto second = scratch_view(r, reflected_action, in.rows, in.cols);
            // Adjointing the intermediate applies the same summed L on the
            // other side, including all cross terms of this one channel.
            scratch.apply(r, first, in, group, vm.registers);
            adjoints(dual, first);
            scratch.apply(r, second, dual, group, vm.registers);
            adjoints(out, second);
        }

        void with_actions(Array& out, const Array& in, const Vm* vm) {
            if (!density) {
                drift(out, in, vm);
                return;
            }
            auto& r = impl.rt();
            const auto d = impl.dim, plane = d * d;
            constexpr std::size_t capacity = (8 * 1024 * 1024) / sizeof(Complex);
            const auto width = std::min(std::size_t{8}, std::max(std::size_t{1}, capacity / plane));
            for (std::size_t start = 0; start < in.cols; start += width) {
                const auto cols = d * std::min(width, in.cols - start);
                const auto input = in.view(d, cols, start * plane);
                auto target = out.view(d, cols, start * plane);
                auto dual = scratch_view(r, reflected, d, cols);
                auto right = scratch_view(r, reflected_action, d, cols);
                auto extra = scratch_view(r, contribution, d, cols);
                drift(target, input, vm);
                adjoints(dual, input);
                drift(right, dual, vm);
                adjoints(extra, right);
                r.linear(target, {target, extra}, {1, 1});
                for (std::size_t i = 0; i < recycle.size(); ++i) {
                    if (recycle[i] && !impl.groups[i + 1].terms.empty()) {
                        channel_sandwich(extra, input, impl.groups[i + 1], *vm);
                        r.linear(target, {target, extra}, {1, 1});
                    }
                }
            }
        }

        void operator()(Array& out, const Array& in, double time) {
            const bool full = flow != Flow::coherent;
            if (impl.use_matrix()) {
                const auto& g = impl.generator(full, time);
                if (proven_drift())
                    impl.prepare_recycling(recycle, time);
                with_matrix(out, in, g);
            } else if (proven_drift()) {
                impl.require_h(time);
                with_actions(out, in, recycles() ? &impl.vm_at(true, time) : nullptr);
            } else {
                with_actions(out, in, &impl.prepare(full, time));
            }
        }

        void sandwich(Array& out, const Array& in, const Array& matrix) {
            auto& rt = impl.rt();
            if (!density) {
                rt.gemm(out, matrix, in, false, false, 1, 0);
                return;
            }
            apply_sandwich(rt, out, in, matrix, matrix, true, left, 0);
        }

        void jump(Array& out, const Array& in, std::size_t channel, double time) {
            const auto& group = impl.groups[channel + 1];
            const auto& vm = impl.prepare(true, time);
            if (impl.use_matrix()) {
                impl.update_group(channel + 1, vm, time);
                sandwich(out, in, group.matrix);
                return;
            }
            if (density) {
                const auto d = impl.dim;
                auto target = out.view(d, d);
                channel_sandwich(target, in.view(d, d), group, vm);
            } else {
                scratch.apply(impl.rt(), out, in, group, vm.registers);
            }
        }
    };

    Array liouvillian(const Array& g, const std::vector<bool>& recycle) {
        auto id = identity(rt(), dim);
        auto conjugate = rt().empty(dim, dim);
        auto out = rt().empty(dim * dim, dim * dim), work = rt().empty(out.rows, out.cols);
        rt().kron(out, id, g);
        rt().transform(conjugate, g, false, true);
        rt().kron(work, conjugate, id);
        rt().linear(out, {out, work}, {1, 1});
        for (std::size_t i = 0; i < recycle.size(); ++i) {
            if (!recycle[i])
                continue;
            const auto& channel = groups[i + 1].matrix;
            rt().transform(conjugate, channel, false, true);
            rt().kron(work, conjugate, channel);
            rt().linear(out, {out, work}, {1, 1});
        }
        return out;
    }

    bool small_exponential(const Action& action) const {
        return action.recycles() ? dim <= exponential_limit / dim : dim <= exponential_limit;
    }

    Array propagator(const Action& action, double duration, bool remember) {
        for (std::size_t i = 0; i < cache.size(); ++i) {
            auto& entry = cache[i];
            if (entry.duration == duration && entry.flow == action.flow && entry.recycle == action.recycle) {
                auto result = entry.exponential;
                std::rotate(cache.begin() + i, cache.begin() + i + 1, cache.end());
                return result;
            }
        }
        const auto& g = generator(action.flow != Flow::coherent, 0);
        if (action.proven_drift())
            prepare_recycling(action.recycle, 0);
        auto result = exponential(rt(), action.recycles() ? liouvillian(g, action.recycle) : g, duration);
        if (remember) {
            if (cache.size() == cache_limit)
                cache.erase(cache.begin());
            cache.push_back({action.flow, duration, action.recycle, result});
        }
        return result;
    }

    void small_flow(Array& out, const Array& in, Action& action, double duration, bool remember) {
        auto p = propagator(action, duration, remember);
        if (action.recycles())
            rt().gemm(out, p, in, false, false, 1, 0);
        else
            action.sandwich(out, in, p);
    }

    Array constant_action(const Array& state, Action& action, const Clock& clock) {
        const double duration = clock.duration;
        if (!action.density) {
            if (const auto* rates = stationary_rates(action.flow != Flow::coherent, 0)) {
                auto out = rt().empty(state.rows, state.cols);
                rt().diagonal_exp(out, *rates, state, duration);
                return out;
            }
            if (const auto* drift = action.proven_drift(); drift && std::isfinite(drift->norm_bound())) {
                require_h(clock.left);
                return sparse_amplitude(rt(), *drift, state, 0, clock, 0, -1,
                                        [](const Array&) { return 0.; }).state;
            }
        }
        if (small_exponential(action)) {
            auto out = rt().empty(state.rows, state.cols);
            small_flow(out, state, action, duration, true);
            return out;
        }
        if (!use_matrix())
            return {};
        // Medium-sized density actions still avoid building a Liouvillian.
        const auto& g = generator(action.flow != Flow::coherent, 0);
        if (action.proven_drift())
            prepare_recycling(action.recycle, 0);
        double bound = double(dim) * rt().max_abs(g) * (action.density ? 2 : 1);
        for (std::size_t i = 0; i < action.recycle.size(); ++i) {
            if (action.recycle[i]) {
                const double channel = double(dim) * rt().max_abs(groups[i + 1].matrix);
                bound += channel * channel;
            }
        }
        return taylor_action(rt(), state, bound, duration, [&](Array& out, const Array& in, double scale) {
            action.with_matrix(out, in, g);
            rt().linear(out, {out}, {scale});
        });
    }

    Array deterministic(const Array& state, const Clock& clock, Flow flow, const std::vector<bool>& recycle) {
        if (!state.size() || clock.duration == 0 || !dim || (flow == Flow::coherent && groups.front().terms.empty()))
            return rt().copy(state);
        Action action(*this, flow, flow == Flow::density, recycle);
        Array result;
        if (action.constant())
            result = constant_action(state, action, clock);
        if (!result.storage) {
            Integrator integrator(rt(), state);
            result = integrator.run(state, 0, clock, std::ref(action), [](const Array&) { return 0.0; }).state;
        }
        check_finite(rt(), result);
        return result;
    }
};

Generator::Generator(std::shared_ptr<Runtime> runtime, std::vector<Instruction> code,
                     std::vector<std::vector<OperatorTerm>> groups, std::vector<ScalarCallback> callbacks,
                     bool verified_hamiltonian, std::optional<OperatorAction> static_drift)
    : impl_(std::make_unique<Impl>(std::move(runtime), std::move(code), std::move(groups), std::move(callbacks),
                                  verified_hamiltonian, std::move(static_drift))) {}

Generator::~Generator() = default;

bool Generator::is_static() const noexcept { return !impl_->timed; }
std::size_t Generator::dimension() const noexcept { return impl_->dim; }
std::size_t Generator::channel_count() const noexcept { return impl_->groups.size() - 1; }

bool Generator::verify_hamiltonian(double time, double tolerance) const {
    if (!std::isfinite(time) || !std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("Hamiltonian verification requires finite time and nonnegative tolerance");
    auto& impl = *impl_;
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    return impl.check_h(impl.vm_at(false, time), time, tolerance);
}

Array Generator::constant_generator(bool no_jump) const {
    auto& impl = *impl_;
    if (!impl.proven_drift(no_jump) && (no_jump ? impl.timed : impl.groups.front().timed))
        throw std::invalid_argument("a time-dependent generator has no constant amplitude matrix");
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    if (!impl.dim)
        return impl.rt().empty(0, 0);
    if (!impl.use_matrix()) {
        const std::vector<bool> recycle;
        Impl::Action action(impl, no_jump ? Flow::no_jump : Flow::coherent, false, recycle);
        auto matrix = impl.rt().empty(impl.dim, impl.dim);
        action(matrix, identity(impl.rt(), impl.dim), 0);
        check_finite(impl.rt(), matrix);
        return matrix;
    }
    const auto& g = impl.generator(no_jump, 0);
    check_finite(impl.rt(), g);
    return impl.rt().copy(g);
}

Array Generator::coherent(const Array& state, const Options& options) const {
    auto& impl = *impl_;
    const Clock clock(options, impl.rt());
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("coherent propagation requires d-by-columns input");
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    check_finite(impl.rt(), state);
    return impl.deterministic(state, clock, Flow::coherent, {});
}

Array Generator::density(const Array& state, const Options& options, const std::vector<Index>& silent) const {
    auto& impl = *impl_;
    const Clock clock(options, impl.rt());
    const auto d = square_dimension(state.rows);
    if (impl.dim && d != impl.dim)
        throw std::invalid_argument("density propagation requires d*d-by-columns input");
    const auto recycle = recycle_mask(channel_count(), silent);
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    check_finite(impl.rt(), state);
    return impl.deterministic(state, clock, Flow::density, recycle);
}

Array Generator::density_action(const Array& state, double time, const std::vector<Index>& silent) const {
    auto& impl = *impl_;
    const auto d = square_dimension(state.rows);
    if (!std::isfinite(time) || (impl.dim && d != impl.dim))
        throw std::invalid_argument("density action requires finite time and d*d-by-columns input");
    const auto recycle = recycle_mask(channel_count(), silent);
    std::lock_guard lock(impl.rt().mutex);
    impl.begin_operation();
    check_finite(impl.rt(), state);
    auto out = impl.rt().empty(state.rows, state.cols);
    if (!state.cols)
        return out;
    if (!impl.dim) {
        impl.rt().fill(out, 0);
        return out;
    }
    Impl::Action action(impl, Flow::density, true, recycle);
    action(out, state, time);
    check_finite(impl.rt(), out);
    return out;
}

Array Generator::density_projected(const Array& state, const Options& options,
                                   const std::vector<Index>& active, const std::vector<Index>& silent) const {
    auto& impl = *impl_;
    auto& rt = impl.rt();
    const Clock clock(options, rt);
    const auto recycle = recycle_mask(channel_count(), silent);
    const std::size_t size = active.size(), full_size = impl.dim * impl.dim;
    if (!size || state.rows != size)
        throw std::invalid_argument("projected density requires one row per active coordinate");
    auto ordered = active;
    std::sort(ordered.begin(), ordered.end());
    if (ordered.front() < 0 || (full_size && static_cast<std::size_t>(ordered.back()) >= full_size) ||
        std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
        throw std::invalid_argument("active indices must be distinct full density coordinates");

    std::lock_guard lock(rt.mutex);
    impl.begin_operation();
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || !impl.dim)
        return rt.copy(state);
    if (size == full_size && active == ordered)
        return impl.deterministic(state, clock, Flow::density, recycle);

    constexpr std::size_t column_limit = 8;
    const bool restricted = size < full_size;
    const std::size_t width = std::min(column_limit, std::max(state.cols, size));
    auto index = rt.indices(active);
    auto lifted = rt.empty(full_size, width), image = rt.empty(full_size, width);
    Impl::Action action(impl, Flow::density, true, recycle);
    const bool constant = action.constant();
    const bool small_constant = constant && size <= exponential_limit;

    std::vector<Indices> basis;
    Array ones, zeros;
    if (restricted || small_constant) {
        if (full_size > static_cast<std::size_t>(std::numeric_limits<Index>::max()) / width)
            throw std::invalid_argument("projected density basis exceeds runtime index range");
        ones = rt.empty(width, 1);
        rt.fill(ones, 1);
        if (restricted)
            zeros = rt.zeros(size, 1);
        for (std::size_t first = 0; first < size; first += width) {
            std::vector<Index> columns;
            for (std::size_t j = 0; j < std::min(width, size - first); ++j)
                columns.push_back(static_cast<Index>(j * full_size) + active[first + j]);
            basis.push_back(rt.indices(columns));
        }
    }

    const auto prove = [&](double time, Array* compressed) {
        std::size_t first = 0;
        for (const auto& columns : basis) {
            const auto count = columns.size;
            auto input = lifted.view(full_size, count), output = image.view(full_size, count);
            rt.fill(input, 0);
            rt.scatter(input, ones.view(count, 1), columns);
            action(output, input, time);
            const double magnitude = rt.max_abs(output);
            if (!std::isfinite(magnitude))
                throw std::runtime_error("nonfinite projected density generator");
            for (std::size_t j = 0; j < count; ++j) {
                auto column = output.view(full_size, 1, j * full_size);
                if (compressed) {
                    auto target = compressed->view(size, 1, (first + j) * size);
                    rt.gather(target, column, index, false);
                }
                if (restricted)
                    rt.scatter(column, zeros, index);
            }
            if (restricted && rt.max_abs(output) != 0)
                throw std::invalid_argument("density coordinate layout is not invariant: generator leakage");
            first += count;
        }
    };

    if (small_constant) {
        auto compressed = rt.empty(size, size);
        prove(clock.left, &compressed);
        auto propagator = exponential(rt, compressed, clock.duration);
        auto out = rt.empty(size, state.cols);
        rt.gemm(out, propagator, state, false, false, 1, 0);
        check_finite(rt, out);
        return out;
    }

    double checked_time = std::numeric_limits<double>::quiet_NaN();
    const auto restricted_action = [&](Array& out, const Array& in, double time) {
        if (restricted && (!std::isfinite(checked_time) || (!constant && time != checked_time))) {
            prove(time, nullptr);
            checked_time = time;
        }
        for (std::size_t first = 0; first < in.cols; first += width) {
            const auto count = std::min(width, in.cols - first);
            auto input = lifted.view(full_size, count), output = image.view(full_size, count);
            rt.fill(input, 0);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = input.view(full_size, 1, j * full_size);
                rt.scatter(column, in.view(size, 1, (first + j) * size), index);
            }
            action(output, input, time);
            for (std::size_t j = 0; j < count; ++j) {
                auto column = out.view(size, 1, (first + j) * size);
                rt.gather(column, output.view(full_size, 1, j * full_size), index, false);
            }
        }
    };
    Integrator integrator(rt, state);
    auto result = integrator.run(state, 0, clock, restricted_action, [](const Array&) { return 0.0; }).state;
    check_finite(rt, result);
    return result;
}

Array Generator::once(const Array& state, const Options& options, bool mixed, UniformCallback uniform,
                      const NoJumpFlow* waiting_flow) const {
    auto& impl = *impl_;
    auto& rt = impl.rt();
    Clock clock(options, rt);
    const auto d = state.rows;
    if (!d || !state.cols || (impl.dim && d != impl.dim) || (mixed && state.cols != d))
        throw std::invalid_argument("trajectory propagation requires ket columns or a square density matrix");
    std::lock_guard lock(rt.mutex);
    impl.begin_operation();
    check_finite(rt, state);
    if (clock.duration == 0)
        return rt.copy(state);

    const auto flat = mixed ? state.view(d * d, 1) : state;
    const auto weight = [&](const Array& x) {
        const Complex w = mixed ? rt.trace(x.view(d, d)) : rt.dot(x, x);
        if (!finite(w))
            throw std::runtime_error("nonfinite trajectory weight");
        return w.real();
    };
    const auto normalize = [&](Array& out, const Array& x, double w) {
        if (!(w > 0))
            throw std::runtime_error("nonpositive trajectory weight");
        rt.linear(out, {x}, {1 / (mixed ? w : std::sqrt(w))});
        check_finite(rt, out);
    };
    const auto draw = [&]() {
        const double u = uniform ? uniform() : rt.uniform();
        if (!std::isfinite(u) || !(u >= 0 && u < 1))
            throw std::invalid_argument("trajectory random values must be in [0, 1)");
        return u;
    };

    const auto* prepared = waiting_flow;
    if (prepared && !prepared->matches(rt, d))
        throw std::invalid_argument("no-jump flow must use the trajectory runtime and amplitude dimension");
    const bool structured = prepared && prepared->useful() && impl.timed && !impl.uses_callbacks() &&
                            (impl.verified_hamiltonian || !impl.groups.front().timed);
    if (structured && !impl.verified_hamiltonian)
        impl.prepare(false, clock.left); // A constant H still needs its usual check.
    if (!structured && prepared && prepared->fastest())
        clock.max_step = std::min(clock.max_step, quarter_pi / prepared->fastest());

    const std::vector<bool> no_recycle;
    Impl::Action action(impl, Flow::no_jump, mixed, no_recycle);
    const bool constant = impl.dim && action.constant();
    const auto* rates = constant && !mixed ? impl.stationary_rates(true, clock.left) : nullptr;
    const bool exact = rates || (constant && impl.small_exponential(action));
    const auto* sparse_drift = constant && !exact && !mixed ? action.proven_drift() : nullptr;
    if (sparse_drift && !std::isfinite(sparse_drift->norm_bound()))
        sparse_drift = nullptr;
    if (sparse_drift)
        impl.require_h(clock.left);
    auto coords = rt.empty(flat.rows, flat.cols);
    const auto shaped = [&](const Array& value) { return mixed ? value.view(d, d) : value; };
    if (!impl.dim) {
        normalize(coords, flat, weight(flat));
        return shaped(coords);
    }

    auto waiting = exact ? rt.empty(flat.rows, flat.cols) : Array{};
    std::unique_ptr<Integrator> integrator;
    if (!exact && !structured && !sparse_drift)
        integrator = std::make_unique<Integrator>(rt, flat);
    Array candidate;
    std::vector<double> probabilities(channel_count());
    Array initial = flat;
    double elapsed = 0;
    for (std::size_t jump = 0; jump < attempt_limit; ++jump) {
        const double initial_weight = weight(initial);
        if (!(initial_weight > 0))
            throw std::runtime_error("nonpositive initial trajectory weight");
        const double threshold = channel_count()
            ? std::min(std::max(draw(), std::numeric_limits<double>::min()) * initial_weight,
                       std::nextafter(initial_weight, 0.0))
            : -1;
        Integrator::Result end;
        if (sparse_drift) {
            end = sparse_amplitude(rt, *sparse_drift, initial, elapsed, clock, initial_weight, threshold, weight);
        } else if (structured && !exact) {
            end = prepared->wait(initial, mixed, elapsed, clock, initial_weight, threshold, weight);
        } else if (exact) {
            const auto apply = [&](Array& out, double duration, bool remember) {
                if (rates)
                    rt.diagonal_exp(out, *rates, initial, duration);
                else
                    impl.small_flow(out, initial, action, duration, remember);
            };
            end = exact_wait(rt, waiting, elapsed, clock, initial_weight, threshold, apply, weight);
        } else {
            end = integrator->run(initial, elapsed, clock, std::ref(action), weight, threshold);
        }
        if (!end.event) {
            normalize(coords, end.state, weight(end.state));
            return shaped(coords);
        }
        if (!(end.time > elapsed))
            throw std::runtime_error("jump time could not be resolved at this precision");

        const double jump_time = clock.at(end.time);
        if (!candidate.storage)
            candidate = rt.empty(flat.rows, flat.cols);
        double total = 0;
        std::size_t chosen = 0;
        for (std::size_t i = 0; i < channel_count(); ++i) {
            action.jump(candidate, end.state, i, jump_time);
            const double p = weight(candidate);
            if (p < -std::max(1e-12, 16 * epsilon(rt)))
                throw std::runtime_error("negative collapse probability");
            probabilities[i] = std::max(0.0, p);
            if (p > 0)
                chosen = i;
            total += probabilities[i];
        }
        if (!(total > 0) || !std::isfinite(total))
            throw std::runtime_error("jump located at zero or invalid total rate");
        double target = draw() * total;
        for (std::size_t i = 0; i < probabilities.size(); ++i) {
            if (target < probabilities[i]) {
                chosen = i;
                break;
            }
            target -= probabilities[i];
        }
        action.jump(candidate, end.state, chosen, jump_time);
        normalize(coords, candidate, probabilities[chosen]);
        if (end.time >= clock.duration)
            return shaped(coords);
        initial = coords;
        elapsed = end.time;
    }
    throw std::runtime_error("propagation exceeded the trajectory jump limit");
}

} // namespace hb
