#include "runtime.hpp"
#include "propagation.hpp"
#include "measurement.hpp"
#include "spectral.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>

namespace nb = nanobind;
using namespace nb::literals;

namespace hb {

Array product(Runtime& runtime, const Array& a, const Array& b, bool ad = false, bool bd = false) {
    if ((ad ? a.rows : a.cols) != (bd ? b.cols : b.rows))
        throw std::invalid_argument("incompatible matrix product");
    auto out = runtime.empty(ad ? a.cols : a.rows, bd ? b.rows : b.cols);
    runtime.gemm(out, a, b, ad, bd, 1, 0);
    return out;
}

Array combination(Runtime& runtime, const std::vector<Array>& values, const std::vector<Complex>& weights) {
    if (values.empty() || weights.size() != values.size())
        throw std::invalid_argument("one weight is required for each array");
    auto out = runtime.empty(values[0].rows, values[0].cols);
    for (const auto& a : values)
        if (a.rows != out.rows || a.cols != out.cols)
            throw std::invalid_argument("array shapes do not agree");
    runtime.linear(out, values, weights);
    return out;
}

Array placed(Runtime& runtime, const std::vector<Array>& arrays, const std::vector<Indices>& indices,
             std::size_t rows, std::size_t cols) {
    if (arrays.size() != indices.size())
        throw std::invalid_argument("one index set is required for each block");
    auto out = runtime.zeros(rows, cols);
    for (std::size_t i = 0; i < arrays.size(); ++i) {
        if (arrays[i].size() != indices[i].size)
            throw std::invalid_argument("scatter index count must match the input size");
        runtime.scatter(out, arrays[i], indices[i]);
    }
    return out;
}

Array kraus_action(Runtime& runtime, const std::vector<Array>& kraus, const Array& rho) {
    if (kraus.empty())
        throw std::invalid_argument("a Kraus group cannot be empty");
    if (rho.rows != rho.cols)
        throw std::invalid_argument("Kraus input must be an endomorphism");
    const auto d = kraus[0].rows;
    return kraus_columns(runtime, kraus, rho.view(rho.size(), 1)).view(d, d);
}

Array adjoint(Runtime& r, const Array& a) {
    auto out = r.empty(a.cols, a.rows);
    r.transform(out, a, true, true);
    return out;
}

Array normalized(Runtime& r, const Array& a, bool pure, double budget) {
    if (pure) {
        const double weight = r.dot(a, a).real();
        if (!std::isfinite(weight) || weight <= 0 || std::abs(weight - 1) > budget)
            throw std::runtime_error("integration lost ket normalization; tighten solver tolerances");
        return combination(r, {a}, {1 / std::sqrt(weight)});
    }
    const auto mass = r.trace(a);
    const auto dual = adjoint(r, a);
    if (!std::isfinite(std::abs(mass)) || mass.real() <= 0 || std::abs(mass - 1.0) > budget ||
        r.max_abs(combination(r, {a, dual}, {1, -1})) > budget)
        throw std::runtime_error("integration lost density normalization or Hermiticity; tighten solver tolerances");
    const double s = 0.5 / mass.real();
    return combination(r, {a, dual}, {s, s});
}

void validate(Runtime& r, const Array& a, bool pure, bool positivity, double tol) {
    if (pure) {
        const double weight = r.dot(a, a).real();
        if (!std::isfinite(weight) || std::abs(weight - 1) > tol)
            throw std::invalid_argument("state ket must have unit norm");
    } else {
        const auto dual = adjoint(r, a);
        if (r.max_abs(combination(r, {a, dual}, {1, -1})) > tol)
            throw std::invalid_argument("density must be Hermitian");
        const auto mass = r.trace(a);
        if (!std::isfinite(std::abs(mass)) || std::abs(mass - 1.0) > tol)
            throw std::invalid_argument("density must have trace one");
        if (positivity && r.lowest_eigenvalue(combination(r, {a, dual}, {0.5, 0.5})) < -tol)
            throw std::invalid_argument("density must be positive semidefinite");
    }
}

} // namespace hb

NB_MODULE(_core, module) {
    using namespace hb;
    using nogil = nb::call_guard<nb::gil_scoped_release>;
    static_assert(sizeof(Complex) == 2 * sizeof(double));
    using Single = std::complex<float>;
    static_assert(sizeof(Single) == 2 * sizeof(float));

    nb::class_<Array>(module, "Array", nb::is_weak_referenceable())
        .def_prop_ro("rows", [](const Array& a) { return a.rows; })
        .def_prop_ro("cols", [](const Array& a) { return a.cols; })
        .def_prop_ro("size", &Array::size)
        .def("view", &Array::view, "rows"_a, "cols"_a, "first"_a = 0);
    nb::class_<Indices>(module, "Indices");
    nb::class_<Factorization>(module, "Factorization");
    nb::class_<SparseArray>(module, "SparseArray");
    nb::class_<Instruction>(module, "Instruction")
        .def(nb::new_([](std::int32_t op, std::int32_t a, std::int32_t b, Complex c) {
            return Instruction{static_cast<Op>(op), a, b, c.real(), c.imag()};
        }));
    nb::class_<Term>(module, "Term")
        .def(nb::new_([](const Array& array, Index coefficient) { return Term{array, coefficient}; }));
    nb::class_<Options>(module, "Options")
        .def(nb::new_([](double start, double stop, double rtol, double atol, double max_step) {
            return Options{start, stop, rtol, atol, max_step};
        }))
        .def_ro("start", &Options::start)
        .def_ro("stop", &Options::stop)
        .def_ro("rtol", &Options::rtol);
    nb::class_<Runtime>(module, "Runtime")
        .def_ro("fp32", &Runtime::fp32)
        .def_ro("device", &Runtime::device)
        .def_prop_ro("eigenbasis_limit", &Runtime::eigenbasis_limit)
        .def("upload", [](Runtime& r, std::size_t rows, std::size_t cols, nb::bytes host) {
            const std::size_t count = rows * cols;
            if (host.size() != count * sizeof(Complex))
                throw std::invalid_argument("expected complex128 column-major input bytes");
            const char* src = host.c_str();
            nb::gil_scoped_release release;
            std::vector<Complex> aligned(count);
            std::memcpy(aligned.data(), src, count * sizeof(Complex));
            std::lock_guard lock(r.mutex);
            return r.upload(rows, cols, aligned.data());
        })
        .def("download", [](Runtime& r, const Array& a) {
            std::vector<Complex> values;
            {
                nb::gil_scoped_release release;
                std::lock_guard lock(r.mutex);
                values = r.download(a);
            }
            if (r.fp32) {
                std::vector<Single> single(values.begin(), values.end());
                return nb::bytes(single.data(), single.size() * sizeof(Single));
            }
            return nb::bytes(values.data(), values.size() * sizeof(Complex));
        })
        .def("indices", [](Runtime& r, const std::vector<Index>& ix) {
            std::lock_guard lock(r.mutex); return r.indices(ix);
        }, nogil())
        .def("full", [](Runtime& r, std::size_t rows, std::size_t cols, Complex value) {
            std::lock_guard lock(r.mutex); auto out = r.empty(rows, cols); r.fill(out, value); return out;
        }, nogil())
        .def("matmul", [](Runtime& r, const Array& a, const Array& b, bool ad, bool bd) {
            std::lock_guard lock(r.mutex); return product(r, a, b, ad, bd);
        }, "a"_a, "b"_a, "adjoint_a"_a = false, "adjoint_b"_a = false, nogil())
        .def("linear", [](Runtime& r, const std::vector<Array>& a, const std::vector<Complex>& c) {
            std::lock_guard lock(r.mutex); return combination(r, a, c);
        }, nogil())
        .def("transform", [](Runtime& r, const Array& a, bool transpose, bool conjugate) {
            std::lock_guard lock(r.mutex);
            auto out = r.empty(transpose ? a.cols : a.rows, transpose ? a.rows : a.cols);
            r.transform(out, a, transpose, conjugate); return out;
        }, nogil())
        .def("kron", [](Runtime& r, const Array& a, const Array& b) {
            std::lock_guard lock(r.mutex);
            auto out = r.empty(a.rows * b.rows, a.cols * b.cols); r.kron(out, a, b); return out;
        }, nogil())
        .def("place", [](Runtime& r, const std::vector<Array>& a, const std::vector<Indices>& ix,
                         std::size_t rows, std::size_t cols) {
            std::lock_guard lock(r.mutex); return placed(r, a, ix, rows, cols);
        }, nogil())
        .def("join_columns", [](Runtime& r, std::size_t rows, const std::vector<Array>& values) {
            if (values.size() == 1 && values[0].rows == rows)
                return values[0];
            std::size_t columns = 0;
            for (const auto& a : values) {
                if (a.rows != rows) throw std::invalid_argument("column batches have different row counts");
                columns += a.cols;
            }
            std::lock_guard lock(r.mutex);
            auto out = r.empty(rows, columns);
            std::size_t first = 0;
            for (const auto& a : values) {
                auto part = out.view(rows, a.cols, first);
                r.linear(part, {a}, {1});
                first += a.size();
            }
            return out;
        }, nogil())
        .def("gather", [](Runtime& r, const Array& a, const Indices& ix, std::size_t rows, std::size_t cols) {
            if (ix.size != rows * cols)
                throw std::invalid_argument("gather result shape does not match index count");
            std::lock_guard lock(r.mutex); auto out = r.empty(rows, cols); r.gather(out, a, ix, false); return out;
        }, nogil())
        .def("partial_sum", [](Runtime& r, const Array& a, const Indices& ix, std::size_t rows,
                               std::size_t cols, std::size_t terms) {
            if (ix.size != rows * cols * terms)
                throw std::invalid_argument("contraction shape does not match indices");
            std::lock_guard lock(r.mutex); auto out = r.empty(rows, cols); r.partial_sum(out, a, ix, terms); return out;
        }, nogil())
        .def("sparse", [](Runtime& r, std::size_t rows, std::size_t cols, const std::vector<Index>& offsets,
                          const std::vector<Index>& columns, const std::vector<Complex>& values) {
            std::lock_guard lock(r.mutex); return r.sparse(rows, cols, offsets, columns, values);
        }, nogil())
        .def("spmm", [](Runtime& r, const SparseArray& a, const Array& b) {
            if (a.cols != b.rows)
                throw std::invalid_argument("incompatible sparse matrix product");
            std::lock_guard lock(r.mutex);
            auto out = r.empty(a.rows, b.cols);
            r.spmm(out, a, b, 1, 0);
            return out;
        }, nogil())
        .def("diagonal_exp", [](Runtime& r, const Array& rates, const Array& state, double duration) {
            if (rates.cols != 1 || rates.rows != state.rows || !std::isfinite(duration))
                throw std::invalid_argument("diagonal generator and state shapes do not match");
            std::lock_guard lock(r.mutex);
            auto out = r.empty(state.rows, state.cols);
            r.diagonal_exp(out, rates, state, duration);
            return out;
        }, nogil())
        .def("dot", [](Runtime& r, const Array& a, const Array& b) {
            if (a.size() != b.size()) throw std::invalid_argument("inner product shape mismatch");
            std::lock_guard lock(r.mutex); return r.dot(a, b);
        }, nogil())
        .def("trace", [](Runtime& r, const Array& a) {
            if (a.rows != a.cols) throw std::invalid_argument("trace requires a square operator");
            std::lock_guard lock(r.mutex); return r.trace(a);
        }, nogil())
        .def("max_abs", [](Runtime& r, const Array& a) {
            std::lock_guard lock(r.mutex); return r.max_abs(a);
        }, nogil())
        .def("lowest_eigenvalue", [](Runtime& r, const Array& a) {
            std::lock_guard lock(r.mutex); return r.lowest_eigenvalue(a);
        }, nogil())
        .def("factor", [](Runtime& r, const Array& a) {
            std::lock_guard lock(r.mutex); return r.factor(a);
        }, nogil())
        .def("solve", [](Runtime& r, const Factorization& lu, const Array& b) {
            std::lock_guard lock(r.mutex); return r.solve(lu, b);
        }, nogil())
        .def("expm", [](Runtime& r, const Array& a, double scale) {
            std::lock_guard lock(r.mutex); return exponential(r, a, scale);
        }, nogil())
        .def("kraus", [](Runtime& r, const std::vector<Array>& ops, const Array& rho) {
            std::lock_guard lock(r.mutex); return kraus_action(r, ops, rho);
        }, nogil())
        .def("kraus_columns", [](Runtime& r, const std::vector<Array>& ops, const Array& rho) {
            std::lock_guard lock(r.mutex); return kraus_columns(r, ops, rho);
        }, nogil())
        .def("normalized", [](Runtime& r, const Array& a, bool pure, double budget) {
            std::lock_guard lock(r.mutex); return normalized(r, a, pure, budget);
        }, nogil())
        .def("validate", [](Runtime& r, const Array& a, bool pure, bool positivity, double tol) {
            std::lock_guard lock(r.mutex); validate(r, a, pure, positivity, tol);
        }, nogil())
        .def("seed", [](Runtime& r, std::uint64_t seed) {
            std::lock_guard lock(r.mutex); r.seed(seed);
        }, nogil())
        .def("uniform", [](Runtime& r) {
            std::lock_guard lock(r.mutex); return r.uniform();
        }, nogil())
        .def("synchronize", [](Runtime& r) {
            std::lock_guard lock(r.mutex); r.synchronize();
        }, nogil());

    nb::class_<Measurement>(module, "Measurement")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::vector<Array>>, double, std::size_t>(), nogil())
        .def("outcomes", &Measurement::outcomes, nogil())
        .def("sample", &Measurement::sample, nogil());
    nb::class_<NoJumpFlow>(module, "NoJumpFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::pair<double, Array>>, double>(), nogil());
    nb::class_<Generator>(module, "Generator")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<Instruction>,
                      std::vector<std::vector<Term>>, std::vector<ScalarCallback>, bool>(), nogil())
        .def_prop_ro("is_static", &Generator::is_static)
        .def("verify_hamiltonian", &Generator::verify_hamiltonian, nogil())
        .def("coherent", &Generator::coherent, nogil())
        .def("density", &Generator::density, nogil())
        .def("density_action", &Generator::density_action, nogil())
        .def("density_projected", &Generator::density_projected, nogil())
        .def("once", &Generator::once, "state"_a, "options"_a, "mixed"_a, "uniform"_a.none() = nb::none(),
             "waiting_flow"_a.none() = nb::none(), nogil());
    nb::class_<LinearFlow>(module, "LinearFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::pair<double, Array>>, double>(), nogil())
        .def("apply", &LinearFlow::apply, nogil());
    nb::class_<SparseFlow>(module, "SparseFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::tuple<double, SparseArray, double>>>(), nogil())
        .def("apply", &SparseFlow::apply, nogil());
    nb::class_<SpectralDensity>(module, "SpectralDensity")
        .def(nb::init<std::shared_ptr<Runtime>, const SparseArray&>(), nogil())
        .def("apply", &SpectralDensity::apply, nogil());
    module.def("cpu_runtime", &cpu_runtime, nogil());
    module.def("device_runtime", [](nb::capsule capsule) {
        return *static_cast<std::shared_ptr<Runtime>*>(capsule.data("hilbera.Runtime"));
    });
}
