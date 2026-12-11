#include "dynamics/generator.hpp"
#include "dynamics/no_jump.hpp"
#include "operators/density_ops.hpp"
#include "operators/measurement.hpp"
#include "propagation/exponential.hpp"
#include "propagation/linear_flow.hpp"
#include "propagation/spectral.hpp"
#include "runtime/host_blas.hpp"
#include "runtime/runtime.hpp"
#include "runtime/runtime_ops.hpp"
#include "runtime_abi.hpp"
#include "bindings/algebra_spaces.hpp"
#include "bindings/algebra_expressions.hpp"
#include "bindings/execution_leaf.hpp"
#include "bindings/algebra_models.hpp"
#include "bindings/structure.hpp"
#include "bindings/plans.hpp"
#include "bindings/products.hpp"
#include "bindings/density.hpp"
#include "bindings/maps.hpp"
#include "bindings/operations.hpp"
#include "bindings/spectral.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstring>

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_core, module) {
    using namespace hb;
    using nogil = nb::call_guard<nb::gil_scoped_release>;
    module.attr("runtime_abi") = runtime_abi;
    module.def("intel_cpu", &host_blas::intel_cpu);
    module.def("initialize_cpu_blas", &host_blas::initialize, "mkl_path"_a, "threads"_a, nogil());
    module.def("cpu_threads", &host_blas::threads, nogil());
    module.def("set_cpu_threads", &host_blas::set_threads, "requested"_a, nogil());
    static_assert(sizeof(Complex) == 2 * sizeof(double));
    using Single = std::complex<float>;
    static_assert(sizeof(Single) == 2 * sizeof(float));

    nb::class_<Array>(module, "Array", nb::is_weak_referenceable())
        .def_prop_ro("rows", [](const Array& a) { return a.rows; })
        .def_prop_ro("cols", [](const Array& a) { return a.cols; })
        .def_prop_ro("size", &Array::size)
        .def("view", &Array::view, "rows"_a, "cols"_a, "first"_a = 0);
    nb::class_<Indices>(module, "Indices");
    nb::class_<Factorization>(module, "Factorization")
        .def_ro("dimension", &Factorization::dimension)
        .def_ro("bytes", &Factorization::bytes)
        .def_ro("reciprocal_condition_estimate", &Factorization::reciprocal_condition_estimate);
    nb::class_<SparseFactorization>(module, "SparseFactorization")
        .def_ro("dimension", &SparseFactorization::dimension)
        .def_ro("bytes", &SparseFactorization::bytes)
        .def_ro("reciprocal_condition_estimate", &SparseFactorization::reciprocal_condition_estimate);
    nb::class_<QRDecomposition>(module, "QRDecomposition")
        .def_ro("orthogonal", &QRDecomposition::orthogonal)
        .def_ro("triangular", &QRDecomposition::triangular)
        .def_ro("column_permutation", &QRDecomposition::column_permutation)
        .def_ro("rows", &QRDecomposition::rows)
        .def_ro("cols", &QRDecomposition::cols)
        .def_ro("bytes", &QRDecomposition::bytes)
        .def_ro("relative_residual", &QRDecomposition::relative_residual)
        .def_ro("orthogonality_error", &QRDecomposition::orthogonality_error)
        .def_ro("rounding_allowance", &QRDecomposition::rounding_allowance);
    nb::class_<SVDDecomposition>(module, "SVDDecomposition")
        .def_ro("left", &SVDDecomposition::left)
        .def_ro("values", &SVDDecomposition::values)
        .def_ro("right", &SVDDecomposition::right)
        .def_ro("rows", &SVDDecomposition::rows)
        .def_ro("cols", &SVDDecomposition::cols)
        .def_ro("bytes", &SVDDecomposition::bytes)
        .def_ro("numerical_rank", &SVDDecomposition::numerical_rank)
        .def_ro("rank_threshold", &SVDDecomposition::rank_threshold)
        .def_ro("reciprocal_condition_estimate", &SVDDecomposition::reciprocal_condition_estimate)
        .def_ro("relative_residual", &SVDDecomposition::relative_residual)
        .def_ro("orthogonality_error", &SVDDecomposition::orthogonality_error)
        .def_ro("rounding_allowance", &SVDDecomposition::rounding_allowance);
    nb::class_<SchurDecomposition>(module, "SchurDecomposition")
        .def_ro("triangular", &SchurDecomposition::triangular)
        .def_ro("vectors", &SchurDecomposition::vectors)
        .def_ro("dimension", &SchurDecomposition::dimension)
        .def_ro("bytes", &SchurDecomposition::bytes)
        .def_ro("relative_residual", &SchurDecomposition::relative_residual)
        .def_ro("orthogonality_error", &SchurDecomposition::orthogonality_error);
    nb::class_<SylvesterFactorization>(module, "SylvesterFactorization")
        .def_ro("rows", &SylvesterFactorization::rows)
        .def_ro("cols", &SylvesterFactorization::cols)
        .def_ro("bytes", &SylvesterFactorization::bytes)
        .def_ro("reciprocal_condition_estimate", &SylvesterFactorization::reciprocal_condition_estimate);
    nb::class_<SparseArray>(module, "SparseArray");
    nb::enum_<Op>(module, "ScalarOp")
        .value("const", Op::constant)
        .value("time", Op::time)
        .value("callback", Op::callback)
        .value("add", Op::add)
        .value("mul", Op::multiply)
        .value("div", Op::divide)
        .value("neg", Op::negate)
        .value("pow", Op::power)
        .value("conj", Op::conjugate)
        .value("exp", Op::exp)
        .value("sin", Op::sin)
        .value("cos", Op::cos)
        .value("sqrt", Op::sqrt)
        .value("log", Op::log)
        .value("abs", Op::abs)
        .value("select_interval", Op::select_interval);
    nb::class_<Instruction>(module, "Instruction")
        .def(nb::new_([](Op op, std::int32_t a, std::int32_t b, Complex c) {
            return Instruction{op, a, b, c.real(), c.imag()};
        }), "op"_a.noconvert(), "a"_a, "b"_a, "c"_a);
    nb::class_<OperatorAction>(module, "OperatorAction")
        .def(nb::init<Array>(), "matrix"_a)
        .def(nb::init<SparseArray, SparseArray, Array, double>(), "forward"_a, "adjoint"_a,
             "diagonal_rates"_a = Array{}, "norm_bound"_a = std::numeric_limits<double>::infinity())
        .def(nb::init<OperatorAction, std::size_t, Indices, Indices>(),
             "local"_a, "spectators"_a, "gather"_a, "restore"_a)
        .def(nb::init<OperatorAction, std::size_t>(), "local"_a, "spectators"_a)
        .def(nb::init<OperatorAction, OperatorAction>(), "left"_a, "right"_a)
        .def_static("compose", &OperatorAction::compose, "left"_a, "right"_a)
        .def_static("add", &OperatorAction::add, "left"_a, "right"_a)
        .def_static("blocks", &OperatorAction::blocks, "left"_a, "right"_a, "split_rows"_a, "split_cols"_a)
        .def_static("identity", &OperatorAction::identity)
        .def_static("zero", &OperatorAction::zero)
        .def("scaled", &OperatorAction::scaled)
        .def("dual", &OperatorAction::dual)
        .def("apply", [](const OperatorAction& operation, Runtime& runtime, const Array& columns, bool dual) {
            std::lock_guard lock(runtime.mutex);
            auto out = runtime.empty(dual ? operation.cols() : operation.rows(), columns.cols);
            OperatorAction::Scratch scratch;
            operation.apply(runtime, out, columns, dual, scratch);
            return out;
        }, "runtime"_a, "columns"_a, "adjoint"_a = false, nogil())
        .def_prop_ro("rows", &OperatorAction::rows)
        .def_prop_ro("cols", &OperatorAction::cols)
        .def_prop_ro("dimension", &OperatorAction::dimension)
        .def_prop_ro("diagonal", [](const OperatorAction& op) { return op.diagonal_rates() != nullptr; });
    nb::class_<OperatorTerm>(module, "OperatorTerm")
        .def(nb::init<OperatorAction, Index, Index>(), "action"_a, "coefficient"_a, "conjugate_coefficient"_a);
    nb::class_<Options>(module, "Options")
        .def(nb::new_([](double start, double duration, double rtol, double atol, double max_step) {
            return Options{start, duration, rtol, atol, max_step};
        }))
        .def_ro("start", &Options::start)
        .def_ro("duration", &Options::duration)
        .def_ro("rtol", &Options::rtol);
    nb::class_<Runtime>(module, "Runtime")
        .def_prop_ro("host_download_count", [](const Runtime& runtime) {
            return runtime.host_download_count.load(std::memory_order_relaxed);
        })
        .def_prop_ro("coordinate_expansion_count", [](const Runtime& runtime) {
            return runtime.coordinate_expansion_count.load(std::memory_order_relaxed);
        })
        .def_prop_ro("coordinate_expanded_values", [](const Runtime& runtime) {
            return runtime.coordinate_expanded_values.load(std::memory_order_relaxed);
        })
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
        .def("phase_rates", [](Runtime& r, const std::vector<Complex>& rates) {
            nb::gil_scoped_release release;
            std::lock_guard lock(r.mutex);
            return r.registers(rates.size(), rates.data());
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
        .def("copy_from", [](Runtime& r, Runtime& source, const Array& a) {
            if (&r == &source) return a;
            RuntimeTransaction lock({&r.mutex, &source.mutex});
            return r.copy_from(source, a);
        }, nogil())
        .def("indices", [](Runtime& r, const std::vector<Index>& ix) {
            std::lock_guard lock(r.mutex); return r.indices(ix);
        }, nogil())
        .def("full", [](Runtime& r, std::size_t rows, std::size_t cols, Complex value) {
            std::lock_guard lock(r.mutex); return runtime_ops::full(r, rows, cols, value);
        }, nogil())
        .def("matmul", [](Runtime& r, const Array& a, const Array& b, bool ad, bool bd) {
            std::lock_guard lock(r.mutex); return runtime_ops::product(r, a, b, ad, bd);
        }, "a"_a, "b"_a, "adjoint_a"_a = false, "adjoint_b"_a = false, nogil())
        .def("linear", [](Runtime& r, const std::vector<Array>& a, const std::vector<Complex>& c) {
            std::lock_guard lock(r.mutex); return runtime_ops::combination(r, a, c);
        }, nogil())
        .def("transform", [](Runtime& r, const Array& a, bool transpose, bool conjugate) {
            std::lock_guard lock(r.mutex); return runtime_ops::transform(r, a, transpose, conjugate);
        }, nogil())
        .def("kron", [](Runtime& r, const Array& a, const Array& b) {
            std::lock_guard lock(r.mutex); return runtime_ops::kron(r, a, b);
        }, nogil())
        .def("place", [](Runtime& r, const std::vector<Array>& a, const std::vector<Indices>& ix,
                         std::size_t rows, std::size_t cols) {
            std::lock_guard lock(r.mutex); return runtime_ops::placed(r, a, ix, rows, cols);
        }, nogil())
        .def("join_columns", [](Runtime& r, std::size_t rows, const std::vector<Array>& values) {
            std::lock_guard lock(r.mutex); return runtime_ops::join_columns(r, rows, values);
        }, nogil())
        .def("gather", [](Runtime& r, const Array& a, const Indices& ix, std::size_t rows, std::size_t cols) {
            std::lock_guard lock(r.mutex); return runtime_ops::gather(r, a, ix, rows, cols);
        }, nogil())
        .def("partial_sum", [](Runtime& r, const Array& a, const Indices& ix, std::size_t rows,
                               std::size_t cols, std::size_t terms) {
            std::lock_guard lock(r.mutex); return runtime_ops::partial_sum(r, a, ix, rows, cols, terms);
        }, nogil())
        .def("sparse", [](Runtime& r, std::size_t rows, std::size_t cols, const std::vector<Index>& offsets,
                          const std::vector<Index>& columns, const std::vector<Complex>& values) {
            std::lock_guard lock(r.mutex); return r.sparse(rows, cols, offsets, columns, values);
        }, nogil())
        .def("spmm", [](Runtime& r, const SparseArray& a, const Array& b) {
            std::lock_guard lock(r.mutex); return runtime_ops::spmm(r, a, b);
        }, nogil())
        .def("diagonal_exp", [](Runtime& r, const Array& rates, const Array& state, double duration) {
            std::lock_guard lock(r.mutex); return runtime_ops::diagonal_exp(r, rates, state, duration);
        }, nogil())
        .def("dot", [](Runtime& r, const Array& a, const Array& b) {
            std::lock_guard lock(r.mutex); return runtime_ops::dot(r, a, b);
        }, nogil())
        .def("trace", [](Runtime& r, const Array& a) {
            std::lock_guard lock(r.mutex); return runtime_ops::trace(r, a);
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
        .def_prop_ro("supports_qr", &Runtime::supports_qr)
        .def("qr", [](Runtime& r, const Array& a, bool pivoted) {
            std::lock_guard lock(r.mutex); return r.qr(a, pivoted);
        }, "a"_a, "pivoted"_a = false, nogil())
        .def_prop_ro("supports_svd", &Runtime::supports_svd)
        .def("svd", [](Runtime& r, const Array& a, bool full) {
            std::lock_guard lock(r.mutex); return r.svd(a, full);
        }, "a"_a, "full"_a = false, nogil())
        .def_prop_ro("factorization_workspace_bytes", &Runtime::factorization_workspace_bytes)
        .def_prop_ro("supports_schur", &Runtime::supports_schur)
        .def("schur", [](Runtime& r, const Array& a) {
            std::lock_guard lock(r.mutex); return r.schur(a);
        }, nogil())
        .def_prop_ro("supports_sylvester", &Runtime::supports_sylvester)
        .def("sylvester_factor", [](Runtime& r, const Array& a, const Array& b) {
            std::lock_guard lock(r.mutex); return r.sylvester_factor(a, b);
        }, nogil())
        .def("sylvester_solve", [](Runtime& r, const SylvesterFactorization& factor, const Array& rhs) {
            std::lock_guard lock(r.mutex); return r.sylvester_solve(factor, rhs);
        }, nogil())
        .def_prop_ro("supports_sparse_factor", &Runtime::supports_sparse_factor)
        .def("sparse_factor", [](Runtime& r, std::size_t rows, const std::vector<Index>& offsets,
                                  const std::vector<Index>& columns, const std::vector<Complex>& values,
                                  std::size_t byte_budget) {
            std::lock_guard lock(r.mutex);return r.sparse_factor(rows,offsets,columns,values,byte_budget);
        }, "rows"_a, "offsets"_a, "columns"_a, "values"_a, "byte_budget"_a=256u<<20, nogil())
        .def("sparse_solve", [](Runtime& r, const SparseFactorization& lu, const Array& b) {
            std::lock_guard lock(r.mutex);return r.sparse_solve(lu,b);
        }, nogil())
        .def("expm", [](Runtime& r, const Array& a, double scale) {
            std::lock_guard lock(r.mutex); return exponential(r, a, scale);
        }, nogil())
        .def("kraus", [](Runtime& r, const std::vector<OperatorAction>& ops, const Array& rho) {
            std::lock_guard lock(r.mutex); return kraus_action(r, ops, rho);
        }, nogil())
        .def("kraus_columns", [](Runtime& r, const std::vector<OperatorAction>& ops, const Array& rho) {
            std::lock_guard lock(r.mutex); return kraus_columns(r, ops, rho);
        }, nogil())
        .def("normalized", [](Runtime& r, const Array& a, bool pure, double budget) {
            std::lock_guard lock(r.mutex); return normalized_state(r, a, pure, budget);
        }, nogil())
        .def("validate", [](Runtime& r, const Array& a, bool pure, bool positivity, double tol) {
            std::lock_guard lock(r.mutex); validate_state(r, a, pure, positivity, tol);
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
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::vector<OperatorAction>>,
                      double, std::size_t, bool>(),
             "runtime"_a, "groups"_a, "tolerance"_a, "spectators"_a = 1, "verified_complete"_a = false, nogil())
        .def("outcomes", &Measurement::outcomes, nogil())
        .def("sample", &Measurement::sample, nogil())
        .def("validate_mixed", &Measurement::validate_mixed, nogil());
    module.def("sample_outcome", [](Runtime& runtime, const std::vector<double>& weights,
                                     double draw, double tolerance) {
        std::lock_guard lock(runtime.mutex);
        return sample_outcome(runtime, weights, draw, tolerance);
    }, nogil());
    nb::class_<NoJumpFlow>(module, "NoJumpFlow", nb::dynamic_attr())
        .def(nb::new_([](std::shared_ptr<Runtime> rt,std::vector<std::pair<double,Array>> modes,double period){
            return std::make_shared<NoJumpFlow>(std::move(rt),std::move(modes),period);
        }),nogil())
        .def(nb::new_([](std::shared_ptr<Runtime> rt,std::size_t n,std::vector<NoJumpFlow::LocalDrift> factors){
            return std::make_shared<NoJumpFlow>(std::move(rt),n,std::move(factors));
        }),nogil())
        .def(nb::new_([](std::shared_ptr<Runtime> rt,std::size_t n,std::vector<NoJumpFlow::LocalFlow> factors){
            return std::make_shared<NoJumpFlow>(std::move(rt),n,std::move(factors));
        }),nogil())
        .def(nb::new_([](std::shared_ptr<Runtime> rt,std::size_t n,std::shared_ptr<Generator> generator){
            return std::make_shared<NoJumpFlow>(std::move(rt),n,std::move(generator));
        }),nogil())
        .def("propagate", &NoJumpFlow::propagate, nogil())
        .def_static("fits", &NoJumpFlow::fits);
    nb::class_<ImplicitStatistics>(module, "ImplicitStatistics")
        .def_ro("used", &ImplicitStatistics::used)
        .def_ro("declined", &ImplicitStatistics::declined)
        .def_ro("accepted", &ImplicitStatistics::accepted)
        .def_ro("rejected", &ImplicitStatistics::rejected)
        .def_ro("matrices", &ImplicitStatistics::matrices)
        .def_ro("actions", &ImplicitStatistics::actions)
        .def_ro("factorizations", &ImplicitStatistics::factorizations)
        .def_ro("solves", &ImplicitStatistics::solves)
        .def_ro("corrections", &ImplicitStatistics::corrections)
        .def_ro("refactorizations", &ImplicitStatistics::refactorizations)
        .def_ro("workspace_bytes", &ImplicitStatistics::workspace_bytes)
        .def_ro("largest_stage_residual", &ImplicitStatistics::largest_stage_residual)
        .def_ro("largest_stage_budget_ratio", &ImplicitStatistics::largest_stage_budget_ratio);
    nb::class_<Generator>(module, "Generator", nb::dynamic_attr())
        .def(nb::new_([](std::shared_ptr<Runtime> rt,std::vector<Instruction> code,
                      std::vector<std::vector<OperatorTerm>> groups,std::vector<ScalarCallback> callbacks,
                      bool verified,std::optional<OperatorAction> drift,bool dissipative_proof){
            return std::make_shared<Generator>(std::move(rt),std::move(code),std::move(groups),std::move(callbacks),
                verified,std::move(drift),[dissipative_proof]{return dissipative_proof;});
        }), "runtime"_a, "code"_a, "groups"_a,
             "callbacks"_a, "verified_hamiltonian"_a, "static_drift"_a.none() = nb::none(),
             "dissipative_proof"_a = false, nogil())
        .def("coherent", &Generator::coherent, nogil())
        .def("amplitude", &Generator::amplitude, nogil())
        .def_prop_ro("implicit_statistics", &Generator::implicit_statistics)
        .def("density", &Generator::density, nogil())
        .def("density_matrix", &Generator::density_matrix, nogil())
        .def("density_projected", &Generator::density_projected, "state"_a, "options"_a,
             "active"_a, "silent"_a, "invariant"_a = false, nogil())
        .def("once", &Generator::once, "state"_a, "options"_a, "mixed"_a, "uniform"_a.none() = nb::none(),
             "waiting_flow"_a.none() = nb::none(), "observe"_a.none() = nb::none(), nogil())
        .def("once_factored", &Generator::once_factored, "coefficients"_a, "terms"_a, "options"_a,
             "local_flows"_a, "restore"_a, "jump_code"_a, "jump_channels"_a, "callbacks"_a,
             "uniform"_a.none() = nb::none(), "waiting_flow"_a.none() = nb::none(),
             "observe"_a.none() = nb::none(), nogil());
    nb::class_<LinearFlow>(module, "LinearFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::pair<double, Array>>, double>(), nogil())
        .def(nb::init<std::shared_ptr<Runtime>, Array, std::vector<std::tuple<double, double, Array>>,
                      std::vector<Index>, std::vector<Index>>(), nogil())
        .def("apply", &LinearFlow::apply, nogil())
        .def("matrix", &LinearFlow::matrix, nogil());
    nb::class_<SparseFlow>(module, "SparseFlow")
        .def(nb::init<std::shared_ptr<Runtime>, std::vector<std::pair<double, SparseArray>>, double, double>(),
             "runtime"_a, "modes"_a, "one_norm_bound"_a = std::numeric_limits<double>::infinity(),
             "period"_a = std::numeric_limits<double>::infinity(), nogil())
        .def(nb::init<std::shared_ptr<Runtime>, std::size_t, const std::vector<Index>&,
                      const std::vector<Index>&, const std::vector<Complex>&>(), nogil())
        .def_prop_ro("constant_mode", &SparseFlow::constant_mode)
        .def("apply", &SparseFlow::apply, nogil())
        .def("matrix", &SparseFlow::matrix, nogil())
        .def("action_work", &SparseFlow::action_work)
        .def("matrix_work", &SparseFlow::matrix_work);
    nb::class_<SpectralDensity>(module, "SpectralDensity")
        .def(nb::init<std::shared_ptr<Runtime>, const SparseArray&, std::size_t>(),
             "runtime"_a, "generator"_a, "hilbert_dimension"_a = 0, nogil())
        .def_prop_ro("storage_bytes", &SpectralDensity::storage_bytes)
        .def("apply", &SpectralDensity::apply, nogil())
        .def("matrix", &SpectralDensity::matrix, nogil());
    module.def("cpu_runtime", &cpu_runtime, nogil());
    module.def("device_runtime", [](nb::capsule capsule) {
        return *static_cast<std::shared_ptr<Runtime>*>(capsule.data(runtime_abi));
    });
    bind_algebra_spaces(module);
    hb::bindings::bind_algebra_expressions(module);
    hb::bindings::bind_algebra_models(module);
    hb::bindings::bind_structure(module);
    hb::bindings::bind_execution(module);
    hb::bindings::bind_plans(module);
    hb::bindings::bind_products(module);
    hb::bindings::bind_density(module);
    hb::bindings::bind_maps(module);
    hb::bindings::bind_operations(module);
    hb::bindings::bind_spectral(module);
}
