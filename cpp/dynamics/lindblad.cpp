#include "lindblad.hpp"
#include "operators/density_ops.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>

namespace hb {

using runtime_ops::identity;
using runtime_ops::scratch_view;
using runtime_ops::storage_epsilon;

namespace {
constexpr Complex minus_i{0, -1};
} // namespace

void LindbladKernel::TermScratch::apply(Runtime& rt, Array& out, const Array& in, const Group& group,
                                       const Array& registers, bool dual) {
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

LindbladKernel::LindbladKernel(std::shared_ptr<Runtime> rt, std::vector<Instruction> code,
                              std::vector<std::vector<OperatorTerm>> terms,
                              std::vector<ScalarCallback> scalar_callbacks,
                              bool verified, std::optional<OperatorAction> drift,bool exact_dissipativity)
    : runtime(std::move(rt)), callbacks(std::move(scalar_callbacks)), verified_hamiltonian(verified),
      dissipative_proof(exact_dissipativity),static_drift(std::move(drift)) {
    if (!runtime)
        throw std::invalid_argument("a generator requires a runtime");
    if (terms.empty())
        terms.emplace_back();
    const auto dynamic = timed_registers(code, callbacks);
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
    // Combining already dense terms saves repeated products. Preserve
    // sparse and lifted actions, and cap group matrices/losses separately
    // from a solver's workspace and endpoint retention.
    constexpr std::size_t group_workspace = 8 * 1024 * 1024;
    const auto entries = group_workspace / (runtime->fp32 ? sizeof(std::complex<float>) : sizeof(Complex));
    const bool dense = std::all_of(groups.begin(), groups.end(), [](const Group& group) { return group.dense(); });
    materialize = dense && dim && dim <= entries / dim / (2 * groups.size() + 3);
    coherent_vm = make_program(code, 1);
    if (groups.size() > 1)
        full_vm = make_program(code, groups.size());
}

ScalarProgram LindbladKernel::make_program(const std::vector<Instruction>& code, std::size_t count) const {
    std::vector<bool> live(code.size());
    const bool needs_dual = !materializes_groups();
    for (std::size_t i = 0; i < count; ++i) {
        for (const auto& term : groups[i].terms) {
            live[term.coefficient] = true;
            if (needs_dual)
                live[term.conjugate_coefficient] = true;
        }
    }
    return ScalarProgram(code, std::move(live));
}

bool LindbladKernel::materializes_groups() const { return materialize; }

std::size_t LindbladKernel::storage_bytes() const noexcept {
    const std::size_t item=runtime->fp32?8:16;
    std::size_t bytes=sizeof(*this)+callbacks.capacity()*sizeof(ScalarCallback)
        +groups.capacity()*sizeof(Group)+coherent_vm.storage_bytes()+full_vm.storage_bytes()
        +check_tiles.capacity()*sizeof(Indices)+check_tile_bytes;
    for(const auto* array:{&coherent_g,&full_g,&h_diagonal,&coherent_rates,&materialize_basis,
                          &hermitian_work,&hermitian_delta,&check_basis,&check_forward,&check_dual,&check_delta,&check_ones})
        bytes+=array->size()*item;
    // A dense static action can be borrowed without making another matrix.
    if(!static_drift||!static_drift->dense()||static_g.storage!=static_drift->dense()->storage)
        bytes+=static_g.size()*item;
    for(const auto& group:groups)
        bytes+=group.terms.capacity()*sizeof(OperatorTerm)
            +(group.dense_terms.capacity()+group.diagonal_terms.capacity())*sizeof(SeriesTerm)
            +(group.matrix.size()+group.loss.size())*item;
    for(const auto* scratch:{&matrix_scratch,&check_scratch})
        bytes+=(scratch->raw.size()+scratch->scaled.size())*item+scratch->action.storage_bytes(item);
    return bytes;
}

const OperatorAction* LindbladKernel::proven_drift(bool full) const {
    return static_drift && (full || !has_collapse) ? &*static_drift : nullptr;
}

bool LindbladKernel::uses_callbacks() const {
    return coherent_vm.uses_callbacks() || full_vm.uses_callbacks();
}

bool LindbladKernel::supports_prepared_wait() const {
    return !uses_callbacks() && (verified_hamiltonian || !groups.front().timed);
}

void LindbladKernel::check_waiting_hamiltonian(double time) {
    if (!verified_hamiltonian)
        prepare(false, time);
}

void LindbladKernel::begin_operation() {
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

void LindbladKernel::ensure(Array& a) {
    if (!a.storage)
        a = rt().empty(dim, dim);
}

bool LindbladKernel::hermitian(const Array& h, double tolerance) {
    auto dual = scratch_view(rt(), hermitian_work, h.rows, h.cols);
    auto delta = scratch_view(rt(), hermitian_delta, h.rows, h.cols);
    rt().transform(dual, h, h.cols != 1, true);
    rt().linear(delta, {h, dual}, {1, -1});
    const double scale = rt().max_abs(h);
    const double deviation = rt().max_abs(delta);
    return std::isfinite(scale) && std::isfinite(deviation) &&
           deviation <= std::max(tolerance, 16 * storage_epsilon(rt())) * (1 + scale);
}

bool LindbladKernel::stale(const Group& group, double time) const {
    return !group.ready || (group.timed && group.time != time);
}

const ScalarProgram& LindbladKernel::vm_at(bool full, double time) {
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

const Array& LindbladKernel::diagonal_h(const ScalarProgram& vm, double time) {
    const auto& h = groups.front();
    if (!std::isfinite(h_diagonal_time) || (h.timed && h_diagonal_time != time)) {
        if (!h_diagonal.storage)
            h_diagonal = rt().empty(dim, 1);
        rt().series(h_diagonal, h.diagonal_terms, vm.registers());
        h_diagonal_time = time;
    }
    return h_diagonal;
}

void LindbladKernel::update_group(std::size_t i, const ScalarProgram& vm, double time) {
    auto& group = groups[i];
    if (!stale(group, time))
        return;
    group.ready = false;
    ensure(group.matrix);
    if (group.dense()) {
        rt().series(group.matrix, group.dense_terms, vm.registers());
    } else {
        if (!materialize_basis.storage)
            materialize_basis = identity(rt(), dim);
        matrix_scratch.apply(rt(), group.matrix, materialize_basis, group, vm.registers());
    }
    if (i && !static_drift) {
        ensure(group.loss);
        rt().gemm(group.loss, group.matrix, group.matrix, true, false, 1, 0);
    }
    group.time = time;
    group.ready = true;
}

bool LindbladKernel::check_h(const ScalarProgram& vm, double time, double tolerance) {
    auto& h = groups.front();
    if (h.terms.empty())
        return true;
    if (h.diagonal())
        return hermitian(diagonal_h(vm, time), tolerance);
    if (materializes_groups()) {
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
            check_tile_bytes+=diagonal.size()*sizeof(Index);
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
        check_scratch.apply(r, forward, input, h, vm.registers());
        check_scratch.apply(r, dual, input, h, vm.registers(), true);
        r.linear(delta, {forward, dual}, {1, -1});
        scale = std::max(scale, r.max_abs(forward));
        deviation = std::max(deviation, r.max_abs(delta));
    }
    return std::isfinite(scale) && std::isfinite(deviation) &&
           deviation <= std::max(tolerance, 16 * storage_epsilon(r)) * (1 + scale);
}

bool LindbladKernel::needs_h_check(double time) const {
    return !verified_hamiltonian && (!std::isfinite(h_checked_time) ||
                                     (groups.front().timed && h_checked_time != time));
}

void LindbladKernel::require_h(const ScalarProgram& vm, double time) {
    if (needs_h_check(time)) {
        if (!check_h(vm, time, 1e-12))
            throw std::invalid_argument("the total Hamiltonian must be finite and Hermitian");
        h_checked_time = time;
    }
}

void LindbladKernel::require_h(double time) {
    if (needs_h_check(time))
        require_h(vm_at(false, time), time);
}

const ScalarProgram& LindbladKernel::prepare(bool full, double time) {
    const auto& vm = vm_at(full, time);
    require_h(vm, time);
    return vm;
}

const Array* LindbladKernel::stationary_rates(bool full, double time) {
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

void LindbladKernel::prepare_recycling(const std::vector<bool>& recycle, double time) {
    for (std::size_t i = 0; i < recycle.size(); ++i) {
        if (recycle[i] && stale(groups[i + 1], time))
            update_group(i + 1, vm_at(true, time), time);
    }
}

const Array& LindbladKernel::generator(bool full, double time) {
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

bool LindbladKernel::Action::recycles() const {
    return std::any_of(recycle.begin(), recycle.end(), [](bool value) { return value; });
}

const OperatorAction* LindbladKernel::Action::proven_drift() const {
    return kernel.proven_drift(mode != GeneratorMode::coherent);
}

bool LindbladKernel::Action::constant() const {
    if (!proven_drift())
        return !(mode == GeneratorMode::coherent ? kernel.groups.front().timed : kernel.timed);
    if (!kernel.verified_hamiltonian && kernel.groups.front().timed)
        return false;
    for (std::size_t i = 0; i < recycle.size(); ++i) {
        if (recycle[i] && kernel.groups[i + 1].timed)
            return false;
    }
    return true;
}

void LindbladKernel::Action::with_matrix(Array& out, const Array& in, const Array& g) {
    auto& rt = kernel.rt();
    if (!density) {
        rt.gemm(out, g, in, false, false, 1, 0);
        return;
    }
    apply_density(rt, out, in, g, g, true, left, [&](auto add) {
        for (std::size_t i = 0; i < recycle.size(); ++i) {
            if (recycle[i]) {
                const auto& channel = kernel.groups[i + 1].matrix;
                add(channel, channel, true);
            }
        }
    });
}

void LindbladKernel::Action::drift(Array& out, const Array& in, const ScalarProgram* vm) {
    auto& r = kernel.rt();
    if (const auto* proven = proven_drift()) {
        proven->apply(r, out, in, false, drift_scratch);
        return;
    }
    const auto& groups = kernel.groups;
    scratch.apply(r, out, in, groups.front(), vm->registers());
    if (!groups.front().terms.empty())
        r.linear(out, {out}, {minus_i});
    if (mode == GeneratorMode::coherent)
        return;
    for (std::size_t i = 1; i < groups.size(); ++i) {
        if (groups[i].terms.empty())
            continue;
        auto applied = scratch_view(r, loss_input, in.rows, in.cols);
        auto loss = scratch_view(r, loss_output, in.rows, in.cols);
        scratch.apply(r, applied, in, groups[i], vm->registers());
        scratch.apply(r, loss, applied, groups[i], vm->registers(), true);
        r.linear(out, {out, loss}, {1, -0.5});
    }
}

void LindbladKernel::Action::channel_sandwich(Array& out, const Array& in, const Group& group, const ScalarProgram& vm) {
    auto& r = kernel.rt();
    auto first = scratch_view(r, channel_left, in.rows, in.cols);
    auto dual = scratch_view(r, reflected, in.rows, in.cols);
    auto second = scratch_view(r, reflected_action, in.rows, in.cols);
    // Adjointing the intermediate applies the same summed L on the
    // other side, including all cross terms of this one channel.
    scratch.apply(r, first, in, group, vm.registers());
    runtime_ops::transpose_view(r, dual, first, first.rows, true);
    scratch.apply(r, second, dual, group, vm.registers());
    runtime_ops::transpose_view(r, out, second, second.cols, true);
}

void LindbladKernel::Action::with_actions(Array& out, const Array& in, const ScalarProgram* vm) {
    if (!density) {
        drift(out, in, vm);
        return;
    }
    auto& r = kernel.rt();
    const auto d = kernel.dim, plane = d * d;
    const auto width = runtime_ops::batch_width(r, plane, in.cols);
    for (std::size_t start = 0; start < in.cols; start += width) {
        const auto cols = d * std::min(width, in.cols - start);
        const auto input = in.view(d, cols, start * plane);
        auto target = out.view(d, cols, start * plane);
        auto dual = scratch_view(r, reflected, d, cols);
        auto right = scratch_view(r, reflected_action, d, cols);
        auto extra = scratch_view(r, contribution, d, cols);
        drift(target, input, vm);
        runtime_ops::transpose_view(r, dual, input, d, true);
        drift(right, dual, vm);
        runtime_ops::transpose_view(r, extra, right, cols, true);
        r.linear(target, {target, extra}, {1, 1});
        for (std::size_t i = 0; i < recycle.size(); ++i) {
            if (recycle[i] && !kernel.groups[i + 1].terms.empty()) {
                channel_sandwich(extra, input, kernel.groups[i + 1], *vm);
                r.linear(target, {target, extra}, {1, 1});
            }
        }
    }
}

void LindbladKernel::Action::operator()(Array& out, const Array& in, double time) {
    const bool full = mode != GeneratorMode::coherent;
    if (kernel.materializes_groups()) {
        with_matrix(out, in, prepare_matrix(time));
    } else if (proven_drift()) {
        kernel.require_h(time);
        with_actions(out, in, recycles() ? &kernel.vm_at(true, time) : nullptr);
    } else {
        with_actions(out, in, &kernel.prepare(full, time));
    }
}

void LindbladKernel::Action::sandwich(Array& out, const Array& in, const Array& matrix) {
    auto& rt = kernel.rt();
    if (!density) {
        rt.gemm(out, matrix, in, false, false, 1, 0);
        return;
    }
    apply_sandwich(rt, out, in, matrix, matrix, true, left, 0);
}

void LindbladKernel::Action::jump(Array& out, const Array& in, std::size_t channel, double time) {
    const auto& group = kernel.groups[channel + 1];
    const auto& vm = kernel.prepare(true, time);
    if (kernel.materializes_groups()) {
        kernel.update_group(channel + 1, vm, time);
        sandwich(out, in, group.matrix);
        return;
    }
    if (density) {
        const auto d = kernel.dim;
        auto target = out.view(d, d);
        channel_sandwich(target, in.view(d, d), group, vm);
    } else {
        scratch.apply(kernel.rt(), out, in, group, vm.registers());
    }
}

const Array& LindbladKernel::Action::prepare_matrix(double time) {
    const auto& g = kernel.generator(mode != GeneratorMode::coherent, time);
    if (proven_drift())
        kernel.prepare_recycling(recycle, time);
    return g;
}

Array LindbladKernel::Action::liouvillian(const Array& g) {
    auto& rt = kernel.rt();
    const auto dim = kernel.dim;
    auto id = identity(rt, dim);
    auto conjugate = rt.empty(dim, dim);
    auto out = rt.empty(dim * dim, dim * dim), work = rt.empty(out.rows, out.cols);
    rt.kron(out, id, g);
    rt.transform(conjugate, g, false, true);
    rt.kron(work, conjugate, id);
    rt.linear(out, {out, work}, {1, 1});
    for (std::size_t i = 0; i < recycle.size(); ++i) {
        if (!recycle[i])
            continue;
        const auto& channel = kernel.groups[i + 1].matrix;
        rt.transform(conjugate, channel, false, true);
        rt.kron(work, conjugate, channel);
        rt.linear(out, {out, work}, {1, 1});
    }
    return out;
}

double LindbladKernel::Action::dense_bound(const Array& g) const {
    auto& rt = kernel.rt();
    double bound = rt.one_norm(g) * (density ? 2 : 1);
    for (std::size_t i = 0; i < recycle.size(); ++i) {
        if (recycle[i]) {
            const double channel = rt.one_norm(kernel.groups[i + 1].matrix);
            bound += channel * channel;
        }
    }
    return bound;
}

} // namespace hb
