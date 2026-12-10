#include "linear_flow.hpp"
#include "harmonic_flow.hpp"
#include "exponential.hpp"
#include "integration.hpp"
#include "periodic.hpp"

#include <functional>
#include <numeric>

namespace hb {

using runtime_ops::check_finite;
using runtime_ops::identity;

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, Array>> modes, double period)
    : runtime_(std::move(runtime)) {
    if (!runtime_)
        throw std::invalid_argument("linear flow requires a runtime");
    std::lock_guard lock(runtime_->mutex);
    flow_ = std::make_unique<HarmonicFlow>(*runtime_, modes, period);
}

LinearFlow::LinearFlow(std::shared_ptr<Runtime> runtime, Array base,
                       std::vector<std::tuple<double, double, Array>> feed,
                       std::vector<Index> source, std::vector<Index> target)
    : runtime_(std::move(runtime)) {
    if (!runtime_)
        throw std::invalid_argument("feed-forward flow requires a runtime");
    std::lock_guard lock(runtime_->mutex);
    flow_ = std::make_unique<HarmonicFlow>(*runtime_, std::move(base), std::move(feed), source, target);
}

LinearFlow::~LinearFlow() = default;
std::size_t LinearFlow::storage_bytes() const { return sizeof(*this)+flow_->storage_bytes(); }

std::optional<Array> LinearFlow::matrix(const Options& options) const {
    if (!flow_->has_exact_action())
        return std::nullopt;
    auto& rt = *runtime_;
    const Clock clock(options, rt);
    std::lock_guard lock(rt.mutex);
    const auto n = flow_->dimension();
    if (!clock.duration || flow_->empty())
        return identity(rt, n);
    // A constant dense generator already has the representation required by
    // the explicit request. Avoid propagating successive identity batches.
    if (!flow_->has_feed()) {
        if (!fits_dense_exponential(rt, n, 1, explicit_exponential_workspace))
            return std::nullopt;
        return flow_->exact_matrix({}, clock.start, clock.duration, true);
    }
    return flow_->exact_matrix(identity(rt, n), clock.start, clock.duration, true);
}

Array LinearFlow::apply(const Array& state, const Options& options) const {
    auto& rt = *runtime_;
    const Clock clock(options, rt);
    if (!state.rows || (flow_->dimension() && state.rows != flow_->dimension()))
        throw std::invalid_argument("linear flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || flow_->empty())
        return rt.copy(state);
    auto out = flow_->advance(state, clock);
    check_finite(rt, out);
    return out;
}

struct SparseFlow::Impl {
    std::shared_ptr<Runtime> runtime;
    std::size_t dim = 0;
    double fastest = 0, norm_bound, entries = 0, period;
    FieldExtents field;
    Array component_phases;
    std::vector<double> frequencies;
    std::optional<CyclePair> cycle_pair;
    std::vector<std::pair<double, SparseArray>> modes;

    Impl(std::shared_ptr<Runtime> rt, std::vector<std::pair<double, SparseArray>> input, double bound, double p)
        : runtime(std::move(rt)), norm_bound(bound), period(p) {
        if (!runtime)
            throw std::invalid_argument("sparse flow requires a runtime");
        if (!(period > 0))
            throw std::invalid_argument("sparse flow requires a positive period or infinity");
        if (!(bound >= 0))
            throw std::invalid_argument("a sparse exponential needs a nonnegative norm bound");
        modes.reserve(input.size());
        for (auto& [frequency, matrix] : input) {
            if (!std::isfinite(frequency) ||
                !(matrix.rows && matrix.rows == matrix.cols) || (dim && dim != matrix.rows) ||
                (matrix.entries && !matrix.storage))
                throw std::invalid_argument("sparse modes require finite frequencies and square CSR matrices");
            dim = matrix.rows;
            if (!matrix.entries)
                continue;
            frequencies.push_back(frequency);
            entries += matrix.entries;
            modes.emplace_back(frequency, std::move(matrix));
            fastest = std::max(fastest, std::abs(frequency));
        }
    }

    double work_per_column(const ActionPolynomial& plan) const {
        // One CSR product and one vector combination per recurrence degree.
        // Arnoldi can finish earlier on an invariant subspace of the RHS.
        return plan.steps ? double(plan.steps) * plan.degree * (entries + (plan.chebyshev_width ? 3 : 2) * dim)
                          : std::numeric_limits<double>::infinity();
    }

    bool sparse_matrix_action(double column_work) const {
        return !fits_dense_exponential(*runtime, dim, 1, explicit_exponential_workspace)
            || column_work <= double(dim) * dim;
    }

    void restore_phases(Array& result, double duration) const {
        if (component_phases.storage)
            runtime->diagonal_exp(result, component_phases, result, duration);
    }

    void action(Array& out, const Array& in, double time, double scale,
                const std::vector<Complex>& anchors = {}) const {
        for (std::size_t i = 0; i < modes.size(); ++i) {
            const auto& [frequency, matrix] = modes[i];
            Complex weight = frequency == 0 ? Complex(scale) : scale * phase(frequency, time);
            if (!anchors.empty())
                weight *= anchors[i];
            runtime->spmm(out, matrix, in, weight, i ? 1 : 0);
        }
    }
};

SparseFlow::SparseFlow(std::shared_ptr<Runtime> runtime, std::vector<std::pair<double, SparseArray>> modes,
                       double one_norm_bound, double period)
    : impl_(std::make_unique<Impl>(std::move(runtime), std::move(modes), one_norm_bound, period)) {
    if (!impl_->fastest) {
        double bound = 0;
        for (const auto& mode : impl_->modes)
            bound += mode.second.one_norm_bound;
        impl_->norm_bound = std::min(impl_->norm_bound, bound);
    }
}

namespace {

// Solver coordinates are normally already unique. Sort noncanonical rows
// and assemble duplicates before centering or converting to Runtime precision,
// so the bounds and both backends operate on the very same coefficients.
struct CsrRows {
    std::vector<Index> offsets, columns;
    std::vector<Complex> values;
};

std::optional<CsrRows> order_rows(std::size_t n, const std::vector<Index>& offsets,
                                  const std::vector<Index>& columns, const std::vector<Complex>& values) {
    if (offsets.size() != n + 1 || offsets.front() != 0 || columns.size() != values.size() ||
        offsets.back() != static_cast<Index>(values.size()) || !std::is_sorted(offsets.begin(), offsets.end()))
        throw std::invalid_argument("invalid constant CSR coordinates");
    bool ordered = true;
    for (std::size_t row = 0; row < n && ordered; ++row) {
        const auto first = columns.begin() + offsets[row], end = columns.begin() + offsets[row + 1];
        ordered = std::adjacent_find(first, end, std::greater_equal<Index>{}) == end;
    }
    if (ordered)
        return std::nullopt;

    CsrRows result;
    result.offsets.reserve(n + 1);
    result.columns.reserve(columns.size());
    result.values.reserve(values.size());
    std::vector<std::pair<Index, Complex>> entries;
    for (std::size_t row = 0; row < n; ++row) {
        const auto first = result.columns.size();
        result.offsets.push_back(static_cast<Index>(first));
        entries.clear();
        for (auto k = offsets[row]; k < offsets[row + 1]; ++k)
            entries.emplace_back(columns[k], values[k]);
        std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [column, value] : entries) {
            if (result.columns.size() > first && result.columns.back() == column) {
                result.values.back() += value;
            } else {
                result.columns.push_back(column);
                result.values.push_back(value);
            }
        }
    }
    result.offsets.push_back(static_cast<Index>(result.values.size()));
    return result;
}

// |(a+b)/2|. Handle sum overflow and half-subnormal radii without
// rounding a nonzero contribution to zero. Ordinary rounding in the
// normal range is covered by the inflation after the complete row sums.
double pair_radius(Complex a, Complex b) {
    const double magnitude = std::abs(a + b);
    if (!std::isfinite(magnitude))
        return std::abs(0.5 * a + 0.5 * b);
    if (magnitude > 0 && magnitude < 2 * std::numeric_limits<double>::min())
        return 0.5 * magnitude + 2 * std::numeric_limits<double>::denorm_min();
    return 0.5 * magnitude;
}

// For A_ij != 0, a diagonal D commutes with A if D_ii = D_jj. Choose
// one imaginary origin on each undirected component before casting to FP32.
// Only a narrow, one-sided band is shifted: every residual frequency is
// smaller than its original one. A missing diagonal thus needs no fill.
Array center_components(Runtime& rt, std::size_t size, const std::vector<Index>& offsets,
                        const std::vector<Index>& columns, const std::vector<Complex>& values,
                        std::vector<Complex>& reduced) {
    if (!rt.fp32 || offsets.size() != size + 1 || offsets.front() != 0 ||
        columns.size() != values.size() || offsets.back() != static_cast<Index>(values.size()))
        return {}; // The ordinary upload validates malformed input.
    std::vector<std::size_t> parent(size), diagonal(size, values.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (std::size_t row = 0; row < size; ++row) {
        if (offsets[row] > offsets[row + 1] || offsets[row + 1] > offsets.back())
            return {};
        for (auto k = offsets[row]; k < offsets[row + 1]; ++k) {
            const auto col = static_cast<std::size_t>(columns[k]);
            if (col >= size)
                return {};
            if (col == row) {
                if (diagonal[row] != values.size() || !std::isfinite(values[k].imag()))
                    return {};
                diagonal[row] = k;
            } else if (values[k] != Complex{}) {
                parent[root(row)] = root(col);
            }
        }
    }
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lo(size, inf), hi(size, -inf);
    for (std::size_t row = 0; row < size; ++row) {
        const auto bin = root(row);
        parent[row] = bin; // Flatten the full path for the restoration pass.
        const double omega = diagonal[row] == values.size() ? 0 : values[diagonal[row]].imag();
        lo[bin] = std::min(lo[bin], omega);
        hi[bin] = std::max(hi[bin], omega);
    }
    std::vector<Complex> phases(size);
    for (std::size_t row = 0; row < size; ++row) {
        const auto bin = parent[row];
        if (lo[bin] <= 0 && hi[bin] >= 0)
            continue;
        const double width = hi[bin] - lo[bin];
        if (width > std::min(std::abs(lo[bin]), std::abs(hi[bin])))
            continue;
        const double center = lo[bin] + 0.5 * width;
        if (reduced.empty())
            reduced = values;
        phases[row] = Complex(0, center);
        reduced[diagonal[row]] -= phases[row];
    }
    return reduced.empty() ? Array{} : rt.registers(size, phases.data());
}

} // namespace

SparseFlow::SparseFlow(std::shared_ptr<Runtime> runtime, std::size_t size,
                       const std::vector<Index>& raw_offsets, const std::vector<Index>& raw_columns,
                       const std::vector<Complex>& raw_values)
    : SparseFlow(runtime, {}) {
    if (!size)
        throw std::invalid_argument("constant sparse flow requires nonempty coordinates");
    std::lock_guard lock(runtime->mutex);
    const auto ordered = order_rows(size, raw_offsets, raw_columns, raw_values);
    const auto& offsets = ordered ? ordered->offsets : raw_offsets;
    const auto& columns = ordered ? ordered->columns : raw_columns;
    const auto& values = ordered ? ordered->values : raw_values;
    std::vector<Complex> reduced;
    impl_->component_phases = center_components(*runtime, size, offsets, columns, values, reduced);
    const auto& coefficients = reduced.empty() ? values : reduced;
    auto matrix = runtime->sparse(size, size, offsets, columns, coefficients);
    const auto stored = [&](Index k) {
        return runtime->fp32 ? Complex(static_cast<std::complex<float>>(coefficients[k])) : coefficients[k];
    };
    std::vector<double> column_sums(size), real_radii(size), imag_radii(size);
    std::vector<Complex> diagonal(size);
    for (std::size_t row = 0; row < size; ++row) {
        for (auto k = offsets[row]; k < offsets[row + 1]; ++k) {
            const auto column = static_cast<std::size_t>(columns[k]);
            const auto z = stored(k);
            const double magnitude = std::abs(z);
            if (!std::isfinite(magnitude))
                throw std::invalid_argument("nonfinite stored sparse coefficient");
            column_sums[column] += magnitude > 0 && magnitude < std::numeric_limits<double>::min()
                ? magnitude + std::numeric_limits<double>::denorm_min() : magnitude;
            if (column == row) {
                diagonal[row] = z;
                continue;
            }
            // Gershgorin on (A+A*)/2 and (A-A*)/(2i) separately.
            // Pair once, including entries whose transposed position is absent.
            const auto first = columns.begin() + offsets[column], end = columns.begin() + offsets[column + 1];
            const auto it = std::lower_bound(first, end, static_cast<Index>(row));
            const bool paired = it != end && *it == static_cast<Index>(row);
            if (paired && column < row)
                continue;
            const auto opposite = paired ? std::conj(stored(it - columns.begin())) : Complex{};
            const double h = pair_radius(z, opposite), kappa = pair_radius(z, -opposite);
            real_radii[row] += h;
            real_radii[column] += h;
            imag_radii[row] += kappa;
            imag_radii[column] += kappa;
        }
    }
    auto& impl = *impl_;
    impl.dim = size;
    impl.entries = matrix.entries;
    impl.norm_bound = *std::max_element(column_sums.begin(), column_sums.end());
    impl.field.log_norm = 0;
    for (std::size_t i = 0; i < size; ++i) {
        impl.field.log_norm = std::max(impl.field.log_norm, diagonal[i].real() + real_radii[i]);
        impl.field.real = std::max(impl.field.real, std::abs(diagonal[i].real()) + real_radii[i]);
        impl.field.imag = std::max(impl.field.imag, std::abs(diagonal[i].imag()) + imag_radii[i]);
    }
    // Cover rounding in the pair magnitudes, radius sums and final bounds.
    const double inflate = 1 + 4 * (1. + values.size()) * std::numeric_limits<double>::epsilon();
    impl.norm_bound *= inflate;
    impl.field.log_norm += (inflate - 1) * impl.field.real;
    impl.field.real *= inflate;
    impl.field.imag *= inflate;
    impl.modes.emplace_back(0., std::move(matrix));
}

std::optional<SparseArray> SparseFlow::constant_mode() const {
    if (impl_->modes.size() == 1 && impl_->fastest == 0 && !impl_->component_phases.storage)
        return impl_->modes.front().second;
    return std::nullopt;
}

SparseFlow::~SparseFlow() = default;
std::size_t SparseFlow::storage_bytes() const {
    const auto& impl=*impl_;const auto item=impl.runtime->fp32?8:16;
    return sizeof(*this)+sizeof(Impl)+impl.modes.capacity()*sizeof(decltype(impl.modes)::value_type)
        +impl.frequencies.capacity()*sizeof(double)+std::size_t(impl.entries)*(item+sizeof(Index))
        +(impl.dim+1)*impl.modes.size()*sizeof(Index)+impl.component_phases.size()*item
        +(impl.cycle_pair?(impl.cycle_pair->coarse.size()+impl.cycle_pair->fine.size())*item:0);
}

double SparseFlow::action_work(const Options& options) const {
    const auto& impl = *impl_;
    const Clock clock(options, *impl.runtime);
    if (!clock.duration || !impl.entries)
        return 0;
    const auto plan = action_polynomial(impl.norm_bound, impl.field, clock.duration, clock.rtol,
                                        runtime_ops::storage_epsilon(*impl.runtime));
    return impl.work_per_column(plan);
}

std::pair<double, double> SparseFlow::matrix_work(const Options& options) const {
    const auto& impl = *impl_;
    const double work = action_work(options);
    if (!work || impl.sparse_matrix_action(work))
        return {impl.dim * work, 0};
    // Materializing A costs one CSR product on the identity. The polynomial
    // and squarings are dense BLAS products, separately priced by the caller.
    const double log_norm = std::log2(impl.norm_bound) + std::log2(options.duration);
    if (!std::isfinite(log_norm))
        return {std::numeric_limits<double>::infinity(), 0};
    return {impl.entries * impl.dim, double(dense_exponential_products(impl.runtime->fp32, log_norm))};
}

std::optional<Array> SparseFlow::matrix(const Options& options) const {
    const auto& impl = *impl_;
    auto& rt = *impl.runtime;
    const Clock clock(options, rt);
    if (impl.fastest)
        return std::nullopt;
    std::lock_guard lock(rt.mutex);
    const auto n = impl.dim;
    if (!n || !clock.duration || impl.modes.empty())
        return identity(rt, n);
    if (!impl.norm_bound) {
        auto result = identity(rt, n);
        impl.restore_phases(result, clock.duration);
        check_finite(rt, result);
        return result;
    }
    const auto plan = action_polynomial(impl.norm_bound, impl.field, clock.duration, clock.rtol,
                                        runtime_ops::storage_epsilon(rt));
    // Sparse products for all basis columns versus a single dense GEMM.
    // This conservatively favors blocked dense BLAS, whose scaling/squaring
    // actually needs several GEMMs. Both routes have the same requested output.
    const bool use_actions = impl.sparse_matrix_action(impl.work_per_column(plan));
    if (use_actions && !plan.steps)
        return std::nullopt;
    // Assemble either the endpoint or the dense generator in place. Never
    // keep a second whole identity or a list of all finished batches.
    constexpr std::size_t batch_workspace = 8 * 1024 * 1024;
    const std::size_t element_bytes = rt.fp32 ? sizeof(std::complex<float>) : sizeof(Complex);
    const auto width = std::min(n, std::max<std::size_t>(1, batch_workspace / element_bytes / 6 / n));
    auto result = rt.empty(n, n), basis = rt.empty(n, width);
    auto ones = rt.empty(width, 1);
    rt.fill(ones, 1);
    const auto action = [&](Array& out, const Array& in, double scale) { impl.action(out, in, 0, scale); };
    for (std::size_t first = 0; first < n; first += width) {
        const auto count = std::min(width, n - first);
        auto in = basis.view(n, count);
        rt.fill(in, 0);
        std::vector<Index> indices(count);
        for (std::size_t j = 0; j < count; ++j)
            indices[j] = static_cast<Index>(first + j * (n + 1));
        rt.scatter(in, ones.view(count, 1), rt.indices(indices));
        auto out = result.view(n, count, first * n);
        if (use_actions) {
            // One polynomial for the entire space; its bound applies to all
            // linear combinations of the returned columns.
            const auto advanced = polynomial_action(rt, in, clock.duration, action, plan);
            if (!advanced.storage)
                return std::nullopt; // A columnwise retry cannot certify a reusable operator.
            runtime_ops::copy_to(rt, out, advanced);
        } else {
            action(out, in, 1);
        }
    }
    if (!use_actions)
        result = exponential(rt, result, clock.duration);
    impl.restore_phases(result, clock.duration);
    check_finite(rt, result);
    return result;
}

Array SparseFlow::apply(const Array& state, const Options& options) const {
    auto& impl = *impl_;
    auto& rt = *impl.runtime;
    Clock clock(options, rt);
    if (!state.rows || (impl.dim && state.rows != impl.dim))
        throw std::invalid_argument("sparse flow input must have one row per generator coordinate");
    std::lock_guard lock(rt.mutex);
    check_finite(rt, state);
    if (!state.cols || clock.duration == 0 || impl.modes.empty())
        return rt.copy(state);

    Array result;
    if (!impl.fastest) {
        const auto action = [&](Array& out, const Array& in, double scale) {
            impl.action(out, in, 0, scale);
        };
        result = exponential_action(rt, state, impl.norm_bound, clock.duration, action,
                                    clock.rtol, clock.atol, impl.entries / impl.dim, impl.field);
    } else {
        clock.max_step = std::min(clock.max_step, harmonic_step_phase / impl.fastest);
        const auto adaptive = [&](const Array& in, Clock interval, const std::vector<Complex>& anchors) {
            if (interval.duration == 0)
                return rt.copy(in);
            const auto action = [&](Array& out, const Array& columns, double time) {
                impl.action(out, columns, time, 1, anchors);
            };
            Integrator integrator(rt, in);
            return integrator.run(in, 0, interval, action, [](const Array&) { return 0.0; }).state;
        };
        result = checked_period_power(rt, state, clock, impl.period, impl.frequencies,
                                      impl.entries + impl.dim, impl.cycle_pair, adaptive);
        if (!result.storage)
            result = adaptive(state, clock, {});
    }
    impl.restore_phases(result, clock.duration);
    check_finite(rt, result);
    return result;
}

} // namespace hb
