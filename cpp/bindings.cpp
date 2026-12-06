#include "runtime.hpp"
#include "propagation.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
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
    auto out = runtime.zeros(kraus[0].rows, kraus[0].rows);
    for (const auto& k : kraus) {
        auto left = product(runtime, k, rho);
        runtime.gemm(out, left, k, false, true, 1, 1);
    }
    return out;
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

struct Branch {
    double probability;
    Array value;
    bool pure;
};

class Measurement {
public:
    Measurement(std::shared_ptr<Runtime> engine, std::vector<std::vector<Array>> groups, double tol)
        : runtime_(std::move(engine)), groups_(std::move(groups)), tol_(tol) {
        std::lock_guard lock(runtime_->mutex);
        const auto n = groups_.at(0).at(0).cols;
        auto defect = runtime_->zeros(n, n);
        std::vector<Index> diagonal(n);
        for (std::size_t i = 0; i < n; ++i)
            diagonal[i] = static_cast<Index>(i * (n + 1));
        auto negative_identity = runtime_->empty(n, 1);
        runtime_->fill(negative_identity, -1);
        runtime_->scatter(defect, negative_identity, runtime_->indices(diagonal));
        for (const auto& group : groups_)
            for (const auto& k : group)
                runtime_->gemm(defect, k, k, true, false, 1, 1);
        if (runtime_->max_abs(defect) > tol_)
            throw std::invalid_argument("incomplete instrument: the sum of K^dagger K must equal identity");
    }

    std::vector<std::tuple<double, Array, bool>> outcomes(const Array& state, bool pure) {
        std::lock_guard lock(runtime_->mutex);
        auto branches = probabilities(state, pure);
        std::vector<std::tuple<double, Array, bool>> result;
        for (auto& branch : branches) {
            normalize(branch);
            result.emplace_back(branch.probability, std::move(branch.value), branch.pure);
        }
        return result;
    }

    std::tuple<std::size_t, Array, bool> sample(const Array& state, bool pure, double draw) {
        std::lock_guard lock(runtime_->mutex);
        auto branches = probabilities(state, pure);
        double total = 0;
        for (const auto& branch : branches)
            total += branch.probability;
        const double threshold = (draw < 0 ? runtime_->uniform() : draw) * total;
        double cumulative = 0;
        std::size_t index = 0, last = branches.size();
        for (; index < branches.size(); ++index) {
            if (branches[index].probability > 0)
                last = index;
            cumulative += branches[index].probability;
            if (threshold < cumulative)
                break;
        }
        if (index == branches.size())
            index = last;
        auto& branch = branches.at(index);
        normalize(branch);
        return {index, std::move(branch.value), branch.pure};
    }

private:
    std::vector<Branch> probabilities(const Array& state, bool pure) {
        std::vector<Branch> branches;
        double total = 0;
        for (const auto& group : groups_) {
            Branch branch{0, {}, pure && group.size() == 1};
            if (!pure) {
                branch.value = kraus_action(*runtime_, group, state);
                const auto weight = runtime_->trace(branch.value);
                if (!std::isfinite(weight.real()) || std::abs(weight.imag()) > tol_ || weight.real() < -tol_)
                    throw std::invalid_argument("invalid measurement probability");
                branch.probability = std::max(weight.real(), 0.0);
            } else if (branch.pure) {
                branch.value = product(*runtime_, group.front(), state);
                branch.probability = runtime_->dot(branch.value, branch.value).real();
            } else {
                auto columns = runtime_->empty(group.front().rows, group.size());
                for (std::size_t i = 0; i < group.size(); ++i) {
                    auto column = columns.view(columns.rows, 1, i * columns.rows);
                    runtime_->gemm(column, group[i], state, false, false, 1, 0);
                }
                branch.probability = runtime_->dot(columns, columns).real();
                branch.value = product(*runtime_, columns, columns, false, true);
            }
            if (!std::isfinite(branch.probability) || branch.probability < 0)
                throw std::invalid_argument("invalid measurement probability");
            total += branch.probability;
            branches.push_back(std::move(branch));
        }
        if (std::abs(total - 1) > tol_)
            throw std::invalid_argument("measurement probabilities do not sum to one");
        return branches;
    }

    void normalize(Branch& branch) {
        if (branch.probability > 0) {
            double weight = branch.pure ? std::sqrt(branch.probability) : branch.probability;
            runtime_->linear(branch.value, {branch.value}, {1 / weight});
        }
    }

    std::shared_ptr<Runtime> runtime_;
    std::vector<std::vector<Array>> groups_;
    double tol_;
};

} // namespace hb

NB_MODULE(_core, module) {
    using namespace hb;
    using nogil = nb::call_guard<nb::gil_scoped_release>;
    static_assert(sizeof(Complex) == 2 * sizeof(double));
    using Single = std::complex<float>;
    static_assert(sizeof(Single) == 2 * sizeof(float));

    nb::class_<Array>(module, "Array")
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
        .def_ro("stop", &Options::stop);
    nb::class_<Runtime>(module, "Runtime")
        .def_ro("fp32", &Runtime::fp32)
        .def_ro("device", &Runtime::device)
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
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::vector<Array>>, double>(), nogil())
        .def("outcomes", &Measurement::outcomes, nogil())
        .def("sample", &Measurement::sample, nogil());
    nb::class_<Generator>(module, "Generator")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<Instruction>,
                      std::vector<std::vector<Term>>, std::vector<ScalarCallback>, bool>(), nogil())
        .def_prop_ro("is_static", &Generator::is_static)
        .def("verify_hamiltonian", &Generator::verify_hamiltonian, nogil())
        .def("coherent", &Generator::coherent, nogil())
        .def("density", &Generator::density, nogil())
        .def("density_action", &Generator::density_action, nogil())
        .def("density_projected", &Generator::density_projected, nogil())
        .def("once", &Generator::once, "state"_a, "options"_a, "mixed"_a, "uniform"_a.none() = nb::none(), nogil());
    nb::class_<LinearFlow>(module, "LinearFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::pair<double, Array>>, double>(), nogil())
        .def("apply", &LinearFlow::apply, nogil());
    nb::class_<SparseFlow>(module, "SparseFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::tuple<double, SparseArray, double>>>(), nogil())
        .def("apply", &SparseFlow::apply, nogil());
    module.def("cpu_runtime", &cpu_runtime, nogil());
    module.def("device_runtime", [](nb::capsule capsule) {
        return *static_cast<std::shared_ptr<Runtime>*>(capsule.data("hilbera.Runtime"));
    });
}
