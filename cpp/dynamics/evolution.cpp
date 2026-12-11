#include "evolution.hpp"
#include "generator.hpp"
#include "no_jump.hpp"
#include "operators/density_ops.hpp"
#include "propagation/exponential.hpp"

#include <algorithm>
#include <cmath>

namespace hb {

using runtime_ops::check_finite;

namespace {

std::vector<bool> recycle_mask(std::size_t count, const std::vector<Index>& silent) {
    std::vector<bool> recycle(count, true);
    for (const auto index : silent) {
        if (index < 0 || static_cast<std::size_t>(index) >= count || !recycle[index])
            throw std::invalid_argument("silent indices must identify distinct collapse channels");
        recycle[index] = false;
    }
    return recycle;
}

} // namespace

std::size_t LindbladEvolution::storage_bytes() const noexcept {
    std::size_t bytes=sizeof(*this)-sizeof(kernel)+kernel.storage_bytes()
        +endpoints.capacity()*sizeof(Endpoint)+retained_bytes;
    for(const auto& endpoint:endpoints)bytes+=(endpoint.recycle.capacity()+7)/8;
    return bytes;
}

bool LindbladEvolution::wants_propagator(const Action& action, std::size_t columns, const Clock& clock) {
    const auto d = kernel.dimension();
    if (!d)
        return false;
    for (const auto& endpoint : endpoints)
        if (endpoint.mode == action.mode && endpoint.duration == clock.duration && endpoint.recycle == action.recycle)
            return true;
    if (action.recycles()) {
        // A dense recycling generator acts on d squared coordinates. Amortize
        // its construction only when propagating a full basis of operators.
        return columns / d >= d && fits_dense_exponential(kernel.rt(), d * d, 2);
    }
    if (!fits_dense_exponential(kernel.rt(), d, 2 * kernel.channel_count() + 3))
        return false;
    const auto* drift = action.proven_drift();
    if (!drift || action.density || columns >= d)
        return true;
    // Forming a propagator costs square products, the polynomial only
    // actions on the requested columns. The contraction remainder controls
    // how many of these actions the actual duration would require.
    const double span = drift->norm_bound() * clock.duration;
    const auto polynomial = contractive_scale(span, clock.rtol, kernel.rt().fp32);
    const double products = polynomial.steps ? double(polynomial.steps) * polynomial.degree
                                             : std::numeric_limits<double>::infinity();
    const double squarings = std::max(0.0, std::log2(span));
    const double direct = products * (drift->row_work() + 2);
    if (direct <= d)
        return false;  // Sparse actions still beat even an already computed dense GEMV.
    auto& recent = action.mode == GeneratorMode::coherent ? coherent_durations : waiting_durations;
    return direct * columns > (6 + squarings) * double(d) * d || recent.repeated(clock.duration);
}

Array LindbladEvolution::propagator(Action& action, double duration, bool remember) {
    for (std::size_t i = 0; i < endpoints.size(); ++i) {
        const auto& entry = endpoints[i];
        if (entry.duration == duration && entry.mode == action.mode && entry.recycle == action.recycle) {
            auto result = entry.exponential;
            std::rotate(endpoints.begin() + i, endpoints.begin() + i + 1, endpoints.end());
            return result;
        }
    }
    const auto& g = action.prepare_matrix(0);
    auto result = exponential(kernel.rt(), action.recycles() ? action.liouvillian(g) : g, duration);
    if (remember) {
        const std::size_t bytes = result.size() * (kernel.rt().fp32 ? sizeof(std::complex<float>) : sizeof(Complex));
        constexpr std::size_t cache_bytes = 8 * 1024 * 1024;
        if (bytes <= cache_bytes) {
            while (!endpoints.empty() && (endpoints.size() == endpoint_limit || retained_bytes > cache_bytes - bytes)) {
                retained_bytes -= endpoints.front().bytes;
                endpoints.erase(endpoints.begin());
            }
            endpoints.push_back({action.mode, duration, action.recycle, result, bytes});
            retained_bytes += bytes;
        }
    }
    return result;
}

void LindbladEvolution::apply_exponential(Array& out, const Array& in, Action& action, double duration, bool remember) {
    auto p = propagator(action, duration, remember);
    if (action.recycles())
        kernel.rt().gemm(out, p, in, false, false, 1, 0);
    else
        action.sandwich(out, in, p);
}

Array LindbladEvolution::constant_action(const Array& state, Action& action, const Clock& clock) {
    auto& rt = kernel.rt();
    const double duration = clock.duration;
    if (!action.recycles()) {
        if (const auto* rates = kernel.stationary_rates(action.mode != GeneratorMode::coherent, 0)) {
            auto out = rt.empty(state.rows, state.cols);
            if (action.density) {
                Array scratch;
                apply_diagonal_sandwich(rt, out, state, *rates, duration, scratch);
            } else {
                rt.diagonal_exp(out, *rates, state, duration);
            }
            return out;
        }
    }
    if (wants_propagator(action, state.cols, clock)) {
        auto out = rt.empty(state.rows, state.cols);
        apply_exponential(out, state, action, duration, true);
        return out;
    }
    if (!action.density) {
        if (const auto* drift = action.proven_drift(); drift && std::isfinite(drift->norm_bound())) {
            kernel.require_h(clock.left);
            return propagate_sparse_drift(rt, *drift, state, 0, clock, 0, -1).state;
        }
    }
    const auto field = action.recycles() ? FieldExtents::trace_contraction(kernel.dimension())
                                          : FieldExtents::contraction();
    if (kernel.materializes_groups()) {
        const auto& g = action.prepare_matrix(clock.left);
        const auto bound = action.dense_bound(g);
        return exponential_action(rt, state, bound, duration, [&](Array& out, const Array& in, double scale) {
            action.with_matrix(out, in, g);
            rt.linear(out, {out}, {scale});
        }, clock.rtol, clock.atol, -1, field);
    }
    // A rejected preparation still leaves the constant linear action. Its
    // Krylov projection needs neither dense coordinates nor diagonalizability.
    return exponential_action(rt, state, std::numeric_limits<double>::infinity(), duration,
        [&](Array& out, const Array& in, double scale) {
            action(out, in, clock.left);
            if (scale != 1)
                rt.linear(out, {out}, {scale});
        }, clock.rtol, clock.atol, -1, field);
}

Array LindbladEvolution::deterministic(const Array& state, const Clock& clock, GeneratorMode mode,
                                      const std::vector<bool>& recycle) {
    auto& rt = kernel.rt();
    implicit_statistics={};
    if (!state.size() || clock.duration == 0 || !kernel.dimension() ||
        (mode == GeneratorMode::coherent && kernel.empty_hamiltonian()))
        return rt.copy(state);
    Action action(kernel, mode, mode == GeneratorMode::density, recycle);
    Array result;
    if (action.constant())
        result = constant_action(state, action, clock);
    // Existing constant/harmonic/independent-factor routes have already had
    // their opportunity. This bounded dense endpoint path targets strong
    // real stiffness, not rapid coherent oscillation. The norm comparison is
    // only a cost heuristic; dissipativity comes from the complete model.
    if(!result.storage && mode==GeneratorMode::no_jump && !clock.event_search &&
       rt.device<0 && kernel.materializes_groups() && kernel.has_losses() && certify_dissipation &&
       kernel.dimension()<=128 &&
       clock.atol>=32*runtime_ops::storage_epsilon(rt)*rt.max_abs(state)){
        const auto& initial=action.prepare_matrix(clock.left);
        auto dual=runtime_ops::transform(rt,initial,true,true);
        auto hermitian=runtime_ops::combination(rt,{initial,dual},{.5,.5});
        auto skew=runtime_ops::combination(rt,{initial,dual},{.5,-.5});
        const double decay=rt.one_norm(hermitian),oscillation=rt.one_norm(skew);
        // A second-order implicit method can need far more accuracy-driven
        // steps than DOPRI. Price its rtol^(-1/3) local-error work and dense
        // factorization dimension, not just the explicit stability limit.
        // This conservative crossover is calibrated by paired true-error
        // measurements; it is neither a stiffness nor an error certificate.
        const double crossover=std::max(8192.,10*kernel.dimension()*std::pow(clock.rtol,-1./3));
        if(decay*clock.duration>=crossover && decay>=16*oscillation && certify_dissipation()){
            try{
                result=implicit_endpoint(rt,state,clock,[&](double time)->const Array&{
                    return action.prepare_matrix(time);
                },implicit_statistics);
            }catch(const ImplicitPrecisionFailure&){
                // Re-execute the ORIGINAL endpoint with the established
                // explicit method. No stage component is clipped to zero.
                implicit_statistics.used=false;implicit_statistics.declined=true;
            }
        }
    }
    if (!result.storage) {
        Integrator integrator(rt, state);
        result = integrator.run(state, 0, clock, std::ref(action), [](const Array&) { return 0.0; }).state;
    }
    check_finite(rt, result);
    return result;
}

Generator::Generator(std::shared_ptr<Runtime> runtime, std::vector<Instruction> code,
                     std::vector<std::vector<OperatorTerm>> groups, std::vector<ScalarCallback> callbacks,
                     bool verified_hamiltonian, std::optional<OperatorAction> static_drift,
                     std::function<bool()> certify_dissipation)
    : evolution_(std::make_unique<LindbladEvolution>(LindbladKernel(
          std::move(runtime), std::move(code), std::move(groups), std::move(callbacks),
          verified_hamiltonian, std::move(static_drift)), std::move(certify_dissipation))) {}

Generator::~Generator() = default;

std::size_t Generator::storage_bytes() const noexcept {return sizeof(*this)+evolution_->storage_bytes();}
void Generator::observe_storage(std::function<void(std::size_t)> observer){
    storage_observer_=std::move(observer);observed_bytes_=0;storage_updated();
}
void Generator::storage_updated() const noexcept {
    if(!storage_observer_)return;
    const auto bytes=storage_bytes();
    if(bytes!=observed_bytes_){observed_bytes_=bytes;storage_observer_(bytes);}
}

Array Generator::coherent(const Array& state, const Options& options) const {
    auto& impl = *evolution_;
    auto& kernel = impl.kernel;
    const Clock clock(options, kernel.rt());
    if (!state.rows || (kernel.dimension() && state.rows != kernel.dimension()))
        throw std::invalid_argument("coherent propagation requires d-by-columns input");
    std::lock_guard lock(kernel.rt().mutex);
    StorageUpdate storage{*this};
    kernel.begin_operation();
    check_finite(kernel.rt(), state);
    return impl.deterministic(state, clock, GeneratorMode::coherent, {});
}

Array Generator::amplitude(const Array& state, const Options& options) const {
    auto& impl = *evolution_;
    auto& kernel = impl.kernel;
    const Clock clock(options, kernel.rt());
    if (!state.rows || (kernel.dimension() && state.rows != kernel.dimension()))
        throw std::invalid_argument("amplitude propagation requires d-by-columns input");
    std::lock_guard lock(kernel.rt().mutex);
    StorageUpdate storage{*this};
    kernel.begin_operation();
    check_finite(kernel.rt(), state);
    return impl.deterministic(state, clock, GeneratorMode::no_jump, {});
}

ImplicitStatistics Generator::implicit_statistics() const {
    std::lock_guard lock(evolution_->kernel.rt().mutex);
    return evolution_->implicit_statistics;
}

bool Generator::matches(const Runtime& runtime, std::size_t dimension) const noexcept {
    const auto& kernel = evolution_->kernel;
    return &kernel.rt() == &runtime && (!kernel.dimension() || kernel.dimension() == dimension);
}

Array Generator::density(const Array& state, const Options& options, const std::vector<Index>& silent) const {
    auto& impl = *evolution_;
    auto& kernel = impl.kernel;
    const Clock clock(options, kernel.rt());
    const auto d = square_dimension(state.rows);
    if (kernel.dimension() && d != kernel.dimension())
        throw std::invalid_argument("density propagation requires d*d-by-columns input");
    const auto recycle = recycle_mask(kernel.channel_count(), silent);
    std::lock_guard lock(kernel.rt().mutex);
    StorageUpdate storage{*this};
    kernel.begin_operation();
    check_finite(kernel.rt(), state);
    return impl.deterministic(state, clock, GeneratorMode::density, recycle);
}

std::optional<Array> Generator::density_matrix(const Options& options, const std::vector<Index>& silent) const {
    auto& kernel = evolution_->kernel;
    auto& rt = kernel.rt();
    const Clock clock(options, rt);
    const auto recycle = recycle_mask(kernel.channel_count(), silent);
    std::lock_guard lock(rt.mutex);
    StorageUpdate storage{*this};
    kernel.begin_operation();
    LindbladKernel::Action action(kernel, GeneratorMode::density, true, recycle);
    if (!kernel.dimension() || !action.constant())
        return std::nullopt;
    const auto d = kernel.dimension();
    if (!clock.duration)
        return runtime_ops::identity(rt, d * d);
    Array result;
    if (action.recycles()) {
        const auto& g = action.prepare_matrix(clock.left);
        const auto order = d * d;
        if (!fits_dense_exponential(rt, order, 1, explicit_exponential_workspace))
            return std::nullopt;
        const double span = action.dense_bound(g) * clock.duration;
        const auto action_scale = contractive_scale(span, clock.rtol, rt.fp32);
        // Factored application uses two d-by-d products for the drift and
        // each recycling channel, for each of d² columns. A dense polynomial
        // uses products of order d² plus squarings as its span grows.
        const auto channels = std::count(recycle.begin(), recycle.end(), true);
        const double factored = 2.0 * (1 + channels) * action_scale.steps * action_scale.degree;
        const double direct = d * (4 + std::log2(1 + span));
        if (factored && factored < direct)
            return std::nullopt;
        result = exponential(rt, action.liouvillian(g), clock.duration);
    } else {
        const auto amplitude = evolution_->propagator(action, clock.duration, true);
        result = runtime_ops::kron(rt, runtime_ops::transform(rt, amplitude, false, true), amplitude);
    }
    check_finite(rt, result);
    return result;
}

Array Generator::density_projected(const Array& state, const Options& options,
                                   const std::vector<Index>& active, const std::vector<Index>& silent,
                                   bool invariant) const {
    auto& impl = *evolution_;
    auto& kernel = impl.kernel;
    auto& rt = kernel.rt();
    const Clock clock(options, rt);
    const auto recycle = recycle_mask(kernel.channel_count(), silent);
    const std::size_t size = active.size(), full_size = kernel.dimension() * kernel.dimension();
    if (!size || state.rows != size)
        throw std::invalid_argument("projected density requires one row per active coordinate");
    auto ordered = active;
    std::sort(ordered.begin(), ordered.end());
    if (ordered.front() < 0 || (full_size && static_cast<std::size_t>(ordered.back()) >= full_size) ||
        std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
        throw std::invalid_argument("active indices must be distinct full density coordinates");

    std::lock_guard lock(rt.mutex);
    StorageUpdate storage{*this};
    kernel.begin_operation();
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || !kernel.dimension())
        return rt.copy(state);
    if (size == full_size && active == ordered)
        return impl.deterministic(state, clock, GeneratorMode::density, recycle);

    constexpr std::size_t column_limit = 8;
    const bool restricted = size < full_size;
    const bool verify = restricted && !invariant;
    LindbladKernel::Action action(kernel, GeneratorMode::density, true, recycle);
    const bool constant = action.constant();
    // Proving a restricted layout already visits every retained basis
    // column. Saving their images costs no additional generator actions.
    const bool assemble = constant && (restricted || state.cols >= size) && fits_dense_exponential(rt, size, 1);
    const std::size_t width = std::min(column_limit, (verify || assemble) ? std::max(state.cols, size) : state.cols);
    auto index = rt.indices(active);
    auto lifted = rt.empty(full_size, width), image = rt.empty(full_size, width);

    std::vector<Indices> basis;
    Array ones, zeros;
    if (verify || assemble) {
        if (full_size > static_cast<std::size_t>(std::numeric_limits<Index>::max()) / width)
            throw std::invalid_argument("projected density basis exceeds runtime index range");
        ones = rt.empty(width, 1);
        rt.fill(ones, 1);
        if (verify)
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
                if (verify)
                    rt.scatter(column, zeros, index);
            }
            if (verify && rt.max_abs(output) != 0)
                throw std::invalid_argument("density coordinate layout is not invariant: generator leakage");
            first += count;
        }
    };

    if (assemble) {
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
        if (verify && (!std::isfinite(checked_time) || (!constant && time != checked_time))) {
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
    if (constant) {
        if (verify) {
            prove(clock.left, nullptr);
            checked_time = clock.left;
        }
        const auto field = action.recycles() ? FieldExtents::trace_contraction(kernel.dimension())
                                             : FieldExtents::contraction();
        auto result = exponential_action(rt, state, std::numeric_limits<double>::infinity(), clock.duration,
            [&](Array& out, const Array& in, double scale) {
                restricted_action(out, in, clock.left);
                if (scale != 1)
                    rt.linear(out, {out}, {scale});
            }, clock.rtol, clock.atol, -1, field);
        check_finite(rt, result);
        return result;
    }
    Integrator integrator(rt, state);
    auto result = integrator.run(state, 0, clock, restricted_action, [](const Array&) { return 0.0; }).state;
    check_finite(rt, result);
    return result;
}

} // namespace hb
