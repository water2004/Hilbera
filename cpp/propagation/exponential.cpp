#include "exponential.hpp"
#include "sparse_exponential.hpp"
#include "chebyshev.hpp"
#include "integration.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <tuple>
#include <cmath>

namespace hb {
using runtime_ops::check_finite;
using runtime_ops::copy_to;
using runtime_ops::identity;

namespace {

// Runtime coefficients are complex<double> at the interface but are cast to
// the selected storage before multiplication. A finite product can need a
// scale outside FP32's range (a subnormal rate on a long interval).
double representable_scale(bool fp32, double x) {
    if (!fp32 || x == 0)
        return x;
    if (std::abs(x) > std::numeric_limits<float>::max())
        return std::copysign(std::ldexp(1., 127), x);
    if (std::abs(x) < std::numeric_limits<float>::min())
        return std::copysign(double(std::numeric_limits<float>::min()), x);
    return x;
}

void scaled_copy(Runtime& rt, Array& out, const Array& in, double scale) {
    if (!std::isfinite(scale))
        throw std::runtime_error("nonfinite exponential scaling factor");
    const Array* source = &in;
    for (;;) {
        const double part = representable_scale(rt.fp32, scale);
        rt.linear(out, {*source}, {part});
        if (part == scale)
            return;
        scale /= part;
        source = &out;
    }
}

// exp(z)-1 without losing the real part near the origin. Complex expm1 is
// absent from C++17; this identity uses the standard real expm1 and sin.
Complex complex_expm1(Complex z) {
    const double sine=std::sin(z.imag()/2);
    return {std::expm1(z.real())*std::cos(z.imag())-2*sine*sine,
            std::exp(z.real())*std::sin(z.imag())};
}

double log_magnitude(Complex value) {
    const double scale=std::max(std::abs(value.real()),std::abs(value.imag()));
    return std::log(scale)+std::log(std::hypot(value.real()/scale,value.imag()/scale));
}

Complex scaled_exponential(Complex exponent,double scale,Complex coupling,Complex shape) {
    if(scale==0||coupling==Complex{}||shape==Complex{})return 0.;
    const auto weighted=scale*coupling;
    const auto base=std::exp(exponent)*weighted;
    const auto ordinary=base*shape;
    const auto normal=[](Complex value){
        return std::max(std::abs(value.real()),std::abs(value.imag()))>=std::numeric_limits<double>::min();
    };
    if(normal(weighted)&&normal(base)&&exponent.real()>=std::log(std::numeric_limits<double>::min())&&
       std::isfinite(ordinary.real())&&std::isfinite(ordinary.imag())&&ordinary!=Complex{})return ordinary;
    // A tiny scalar exponential and a large coupling can have a perfectly
    // representable product. Combine their logarithms only on that extreme
    // path, without clipping a mathematically nonzero superdiagonal.
    const double logarithm=exponent.real()+std::log(std::abs(scale))+
                            log_magnitude(coupling)+log_magnitude(shape);
    // Keep small factor phases separate from a huge carrier frequency.
    // Adding them to that angle could round away a physically real rotation.
    auto phase=std::polar(1.,exponent.imag())*std::polar(1.,std::arg(coupling))*
               std::polar(1.,std::arg(shape));
    if(scale<0)phase=-phase;
    const double magnitude=std::exp(logarithm);
    if(std::isfinite(magnitude))return magnitude*phase;
    const auto component=[&](double part){
        return part==0?0.:std::copysign(std::exp(logarithm+std::log(std::abs(part))),part);
    };
    return {component(phase.real()),component(phase.imag())};
}

Complex exponential_superdiagonal(Complex a,Complex b,double scale,Complex coupling) {
    const auto half=(a-b)*.5;
    if(std::abs(half)<.25){
        // sinh(z)/z is entire at repeated eigenvalues. The numerical choice
        // of a local series is not an exact spectral-degeneracy proof.
        Complex term=1,sum=1;
        for(int k=1;k<=12;++k){
            term*=half*half/double((2*k)*(2*k+1));sum+=term;
            if(std::abs(term)<=std::numeric_limits<double>::epsilon()*std::abs(sum))break;
        }
        // The midpoint must not overflow for equal, very large carriers.
        return scaled_exponential(a-half,scale,coupling,sum);
    }
    // Anchor at the larger real part to avoid exp(mid)*sinh(half) overflow
    // when both final scalar exponentials are representable.
    if(a.real()<b.real())std::swap(a,b);
    return scaled_exponential(a,scale,coupling,(-complex_expm1(b-a))/(a-b));
}

struct TriangularCorrection {
    Runtime& rt;
    std::size_t n;
    std::vector<Complex> band,values;
    Indices positions;
    TriangularCorrection(Runtime& runtime,std::size_t dimension,std::vector<Complex> input)
        :rt(runtime),n(dimension),band(std::move(input)),values(band.size()) {
        std::vector<Index> indices;indices.reserve(values.size());
        for(std::size_t i=0;i<n;++i)indices.push_back(static_cast<Index>(i+i*n));
        for(std::size_t i=0;i+1<n;++i)indices.push_back(static_cast<Index>(i+(i+1)*n));
        positions=rt.indices(indices);
    }
    void apply(Array& result,double scale){
        for(std::size_t i=0;i<n;++i)values[i]=std::exp(scale*band[i]);
        for(std::size_t i=0;i+1<n;++i)
            values[n+i]=exponential_superdiagonal(scale*band[i],scale*band[i+1],scale,band[n+i]);
        auto resident=rt.upload(values.size(),1,values.data());rt.scatter(result,resident,positions);
    }
};

} // namespace

bool RecentDurations::repeated(double duration) {
    if (std::find(durations_.begin(), durations_.end(), duration) != durations_.end())
        return true;
    durations_[next_] = duration;
    next_ = (next_ + 1) % durations_.size();
    return false;
}

ActionPolynomial contractive_scale(double span, double rtol, bool fp32) {
    if (!std::isfinite(span) || span <= 0)
        return {};
    const double budget = std::min(0.01, std::log1p(rtol / 8));
    const double max_scaled_norm = fp32 ? 1.5 : 3.0;
    const auto log_span = std::log(span);
    const auto log_budget = std::log(budget);
    ActionPolynomial result;
    double cost = std::numeric_limits<double>::infinity();
    for (const int degree : {8, 12, 16, 20, 24, 28, 32}) {
        // Contractivity bounds the integral remainder of exp(h A) by
        // (h ||A||)^(degree+1)/(degree+1)!. Allocate this across all steps.
        const double log_steps = ((degree + 1) * log_span - std::lgamma(degree + 2) - log_budget) / degree;
        const double steps = std::ceil(std::max({1.0, span / max_scaled_norm, std::exp(log_steps)}));
        if (steps <= double(max_integration_steps) && steps * degree < cost) {
            result = {static_cast<std::size_t>(steps), degree};
            cost = steps * degree;
        }
    }
    return result;
}

TaylorStep::TaylorStep(Runtime& runtime, const Array& state)
    : runtime_(runtime), term_(runtime.empty(state.rows, state.cols)),
      work_(runtime.empty(state.rows, state.cols)) {}

void TaylorStep::apply(Array& out, const Array& in, double duration, int degree, const ScaledAction& action) {
    copy_to(runtime_, out, in);
    const auto* previous = &in;
    for (int k = 1; k <= degree; ++k) {
        const double factor = duration / k;
        const double part = representable_scale(runtime_.fp32, factor);
        action(work_, *previous, part);
        if (part != factor)
            scaled_copy(runtime_, work_, work_, factor / part);
        runtime_.linear(out, {out, work_}, {1, 1});
        std::swap(term_, work_);
        previous = &term_;
    }
}

ActionPolynomial action_scale(double span, double rtol, double epsilon) {
    if (!std::isfinite(span) || !(span > 0))
        return {};
    const double log_budget = std::log(std::log1p(std::min(0.01, rtol / 8)));
    // Keep cancellation inside each Taylor sum small relative to the
    // requested accuracy. This also bounds the relative truncation defect.
    const double radius = std::max(0.5, 0.5 * std::log(rtol / (8 * epsilon)));
    ActionPolynomial polynomial;
    double products = std::numeric_limits<double>::infinity();
    for (const int degree : {4, 8, 12, 18, 24, 32, 40, 48}) {
        // E = exp(-hA)T_m(hA)-I commutes with A. For s steps, relative
        // endpoint error in the induced norm is <= exp(s*||E||)-1, with
        // ||E|| <= exp(2*radius) (span/s)^(m+1)/(m+1)!.
        const double log_steps = ((degree + 1) * std::log(span) + 2 * radius -
                                  std::lgamma(degree + 2) - log_budget) / degree;
        const double steps = std::ceil(std::max({1.0, span / radius, std::exp(log_steps)}));
        if (steps <= double(max_integration_steps) && steps * degree < products) {
            polynomial = {static_cast<std::size_t>(steps), degree};
            products = steps * degree;
        }
    }

    return polynomial;
}

KrylovPlan krylov_plan(std::size_t rows, double entries_per_row, double rtol, double products) {
    // Compare work per RHS in scalar multiply-adds. A CSR action visits its
    // entries once; two Gram-Schmidt passes visit four growing basis panels.
    // Unknown matrix-free actions are charged as dense rows. The projected
    // exponential also costs O(k^3). A finite subspace keeps its full basis
    // if it fits; the candidate cap bounds per-call Krylov storage.
    const double row_cost = entries_per_row >= 0 ? entries_per_row : double(rows);
    const double log_budget = std::log(std::log1p(std::min(0.01, rtol / 8)));
    std::size_t basis = 1;
    double cycle_work = 0, best = std::numeric_limits<double>::infinity();
    for (const std::size_t candidate : {12, 20, 32, 48, 64}) {
        const auto k = std::min(candidate, rows);
        const double m = double(k);
        const double work = m * (row_cost + 2 * (m + 1) + m * m / rows);
        // The first omitted term suggests the span covered by one basis.
        // A residual-accepted step below replaces this estimate at execution.
        const double cover = std::exp((std::lgamma(m + 1) + log_budget) / m);
        const double cost = k == rows ? work : work / cover;
        if (cost < best || k == rows) {
            basis = k;
            best = cost;
            cycle_work = work;
        }
        if (k == rows)
            break;
    }
    return {basis, products * (row_cost + 2) / cycle_work};
}

std::pair<Array, std::size_t> krylov_action(Runtime& rt, const Array& state, double bound, double duration,
                                           const ScaledAction& apply, double rtol, double atol, KrylovPlan plan,
                                           FieldExtents field) {
    // Normalize the time variable when a tiny FP32 rate could produce
    // an unrepresentable reciprocal during Arnoldi normalization.
    const bool rescale = rt.fp32 && (representable_scale(true, duration) != duration ||
                                     (bound < std::numeric_limits<float>::min() && duration > 1));
    const double factor = rescale ? duration : 1.;
    const double part = representable_scale(rt.fp32, factor);
    const auto action = [&](Array& out, const Array& in) {
        apply(out, in, part);
        if (part != factor)
            scaled_copy(rt, out, out, factor / part);
    };
    // Legacy matrix actions can supply an induced one-norm alone:
    // mu_2(A) <= ||A||_2 <= sqrt(n) ||A||_1.
    const double log_norm = std::min(field.log_norm, std::sqrt(double(state.rows)) * bound);
    return detail::sparse_exponential_action(rt, state, rescale ? 1. : duration, rtol, atol, action,
        plan.basis, plan.cycles, log_norm * factor, field.semigroup_cap);
}

Array exponential_action(Runtime& rt, const Array& state, double bound, double duration,
                         const ScaledAction& apply, double rtol, double atol, double entries_per_row,
                         FieldExtents field) {
    if (bound == 0 || duration == 0)
        return rt.copy(state);
    const auto polynomial = action_polynomial(bound, field, duration, rtol, runtime_ops::storage_epsilon(rt));
    const double products = polynomial.steps ? double(polynomial.steps) * polynomial.degree
                                             : std::numeric_limits<double>::infinity();
    const auto plan = krylov_plan(state.rows, entries_per_row, rtol, products);
    Array output;
    std::size_t completed = 0;
    if (!polynomial.steps || plan.cycles > 1) {
        std::tie(output, completed) = krylov_action(rt, state, bound, duration, apply, rtol, atol, plan, field);
        if (completed == state.cols)
            return output;
    }
    const auto offset = completed * state.rows;
    const auto pending = state.view(state.rows, state.cols - completed, offset);
    auto tail = polynomial_action(rt, pending, duration, apply, polynomial);
    if (!tail.storage) {
        // A finite endpoint can have unrepresentable polynomial intermediates.
        // The one-norm plan can use scaled Arnoldi on these state columns.
        field.imag = 0; // Keep the growth certificate on the fallback.
        tail = exponential_action(rt, pending, bound, duration, apply, rtol, atol, entries_per_row, field);
    }
    if (!completed)
        return tail;
    auto destination = output.view(tail.rows, tail.cols, offset);
    copy_to(rt, destination, tail);
    return output;
}

Array polynomial_action(Runtime& rt, const Array& state, double duration, const ScaledAction& apply,
                        ActionPolynomial polynomial) {
    if (!polynomial.steps || polynomial.degree <= 0)
        throw std::invalid_argument("an exponential polynomial requires a finite step plan");
    if (polynomial.chebyshev_width) {
        auto result = chebyshev_action(rt, state, duration, apply, polynomial);
        return result.storage && std::isfinite(rt.max_abs(result)) ? result : Array{};
    }
    const double step = duration / polynomial.steps;
    auto current = rt.copy(state), next = rt.empty(state.rows, state.cols);
    TaylorStep evaluator(rt, state);
    for (std::size_t j = 0; j < polynomial.steps; ++j) {
        evaluator.apply(next, current, step, polynomial.degree, apply);
        std::swap(current, next);
    }
    return current;
}

namespace {

// T_m(X) is the Taylor polynomial at zero. For x = ||X||_1,
// ||exp(-X)T_m(X) - I|| <= exp(2x) x^(m+1)/(m+1)!.
// Below this radius, log(exp(-X)T_m(X)) exists and has norm <= eps*x.
// Scaling back therefore preserves a normwise backward error O(eps),
// without requiring a normal matrix or an eigenbasis.
double taylor_radius(int degree, double epsilon) {
    const double target = std::log(epsilon / 4) + std::lgamma(degree + 2);
    double lo = 0, hi = degree;
    for (int j = 0; j < 64; ++j) {
        const double x = (hi + lo) * 0.5;
        if (2 * x + degree * std::log(x) <= target)
            lo = x;
        else
            hi = x;
    }
    return lo;
}

struct Polynomial {
    int degree, stride;
    double log_radius;
};

auto dense_polynomials(double epsilon) {
    std::array<Polynomial, 5> plans{{{2, 1, 0}, {4, 2, 0}, {8, 2, 0}, {12, 3, 0}, {18, 3, 0}}};
    for (auto& p : plans)
        p.log_radius = std::log2(taylor_radius(p.degree, epsilon));
    return plans;
}

struct DensePlan {
    Polynomial polynomial;
    int squares, products;
};

DensePlan dense_plan(bool fp32, double log_norm) {
    static const auto single = dense_polynomials(std::numeric_limits<float>::epsilon());
    static const auto dbl = dense_polynomials(std::numeric_limits<double>::epsilon());
    const auto& candidates = fp32 ? single : dbl;
    auto best = candidates.back();
    int squares = 0, cost = std::numeric_limits<int>::max();
    for (const auto& p : candidates) {
        const int s = std::max(0, int(std::ceil(log_norm - p.log_radius)));
        const int products = p.stride - 1 + p.degree / p.stride - 1 + s;
        if (products < cost || (products == cost && s < squares)) {
            best = p;
            squares = s;
            cost = products;
        }
    }
    return {best, squares, cost};
}

} // namespace

int dense_exponential_products(bool fp32, double log_norm) {
    return dense_plan(fp32, log_norm).products;
}

bool fits_dense_exponential(const Runtime& rt, std::size_t order, std::size_t extra_matrices,
                            std::size_t workspace) {
    const auto entries = workspace / (rt.fp32 ? sizeof(std::complex<float>) : sizeof(Complex));
    // Up to four powers (including I), polynomial result and GEMM destination;
    // allow one extra square for Runtime staging.
    return order && extra_matrices <= entries && order <= entries / (7 + extra_matrices) / order;
}

Array exponential(Runtime& rt, const Array& generator, double scale) {
    if (generator.rows != generator.cols || !std::isfinite(scale))
        throw std::invalid_argument("matrix exponential requires a square matrix and finite scale");
    const auto n = generator.rows;
    if (!n)
        return rt.empty(0, 0);
    double bound = rt.one_norm(generator);
    if (!std::isfinite(bound))
        throw std::runtime_error("nonfinite constant generator");
    auto id = identity(rt, n);
    if (scale == 0 || bound == 0)
        return id;

    if (n == 1) {
        auto result = rt.empty(1, 1);
        rt.diagonal_exp(result, generator, id, scale);
        check_finite(rt, result);
        return result;
    }

    auto triangular=rt.upper_triangle_band(generator);
    if(triangular&&n==2){
        TriangularCorrection correction(rt,n,std::move(*triangular));
        correction.apply(id,scale);check_finite(rt,id);return id;
    }

    // A common rotation commutes exactly with every matrix. If it dominates
    // the one-norm, repeated squaring needlessly amplifies a tiny phase or
    // amplitude error. Center only when it saves a factor two in scaling.
    Array operand = generator;
    Complex carrier = 1;
    if (std::log2(bound) + std::log2(std::abs(scale)) > 0) {
        double frequency = rt.trace(generator).imag() / double(n);
        if (rt.fp32)
            frequency = static_cast<float>(frequency);
        if (std::isfinite(frequency) && std::abs(frequency) > 0.5 * bound) {
            auto centered = rt.empty(n, n);
            rt.linear(centered, {generator, id}, {1, Complex(0, -frequency)});
            const double reduced = rt.one_norm(centered);
            if (reduced <= 0.5 * bound) {
                const double angle = frequency * scale;
                if (!std::isfinite(angle))
                    throw std::runtime_error("nonfinite exponential phase");
                carrier = {std::cos(angle), std::sin(angle)};
                if (!reduced) {
                    rt.linear(id, {id}, {carrier});
                    return id;
                }
                operand = std::move(centered);
                bound = reduced;
                if(triangular)for(std::size_t i=0;i<n;++i)(*triangular)[i]-=Complex(0,frequency);
            }
        }
    }
    const auto [best, squares, products] = dense_plan(rt.fp32, std::log2(bound) + std::log2(std::abs(scale)));
    std::optional<TriangularCorrection> correction;
    if(triangular)correction.emplace(rt,n,std::move(*triangular));
    const auto multiply=[&](Array& out,const Array& a,const Array& b,Complex beta){
        if(correction)rt.upper_product(out,a,b,1,beta);
        else rt.gemm(out,a,b,false,false,1,beta);
    };

    // Paterson–Stockmeyer: form I, X, ..., X^stride, then evaluate blocks
    // of coefficients in powers of X^stride. No LU solve or eigenbasis.
    std::vector<Array> powers{std::move(id), rt.empty(n, n)};
    scaled_copy(rt, powers[1], operand, std::ldexp(scale, -squares));
    operand = {};
    for (int k = 2; k <= best.stride; ++k) {
        powers.push_back(rt.empty(n, n));
        multiply(powers[k],powers[1],powers[k-1],0);
    }
    std::array<double, 19> coefficients{1};
    for (int k = 1; k <= best.degree; ++k)
        coefficients[k] = coefficients[k - 1] / k;

    int offset = best.degree - best.stride;
    std::vector<Complex> weights(coefficients.begin() + offset, coefficients.begin() + best.degree + 1);
    auto result = rt.empty(n, n), work = rt.empty(n, n);
    rt.linear(result, powers, weights);
    auto block_power = powers.back();
    powers.pop_back();
    for (offset -= best.stride; offset >= 0; offset -= best.stride) {
        weights.assign(coefficients.begin() + offset, coefficients.begin() + offset + best.stride);
        rt.linear(work, powers, weights);
        multiply(work,block_power,result,1);
        std::swap(result, work);
    }
    // Al-Mohy/Higham's triangular correction applies after the base
    // approximation and EACH squaring. Higher diagonals still use the shared
    // bounded polynomial; no unstable Parlett divisions or spectral clusters.
    if(correction)correction->apply(result,std::ldexp(scale,-squares));
    for (int k = 0; k < squares; ++k) {
        multiply(work,result,result,0);
        std::swap(result, work);
        if(correction)correction->apply(result,std::ldexp(scale,k+1-squares));
    }
    if (carrier != Complex(1))
        rt.linear(result, {result}, {carrier});
    check_finite(rt, result);
    return result;
}

} // namespace hb
