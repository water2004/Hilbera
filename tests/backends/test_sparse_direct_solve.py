"""Complete-domain sparse LU, numerical rank and reusable multi-RHS solves."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera import _core


@pytest.fixture(params=["fp64", "fp32"])
def precision(request):
    hb.configure(backend="native", precision=request.param, cpu_threads=1)
    context = execution("native", precision=request.param)._native
    context.clear()
    yield request.param, context
    hb.configure(backend="native", precision="fp64")


def system(dimension):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dimension)))


def test_irreducible_sparse_map_beyond_dense_budget(precision):
    dtype, context = precision
    # The 6400 x 6400 complete map exceeds 256 MiB even in FP32. The
    # nonnormal K connects every coordinate and 2*K(.)K^dag has norm > 1,
    # so neither SCC splitting nor a contraction certificate solves it.
    space = system(80)
    k = sparse.diags([np.full(79, .125j), np.full(80, 2.), np.full(79, .25)],
                     [-1, 0, 1], format="csr")
    mapping = hb.identity_map(space) - 2 * hb.kraus_map(hb.operator(k, source=space))
    rng = np.random.default_rng(13)
    expected = rng.normal(size=(80, 80)) + 1j * rng.normal(size=(80, 80))
    data = expected - 2 * (k @ expected @ k.conj().T)
    rhs = hb.operator(data, source=space)
    for _ in range(2):
        result = hb.solve(mapping, rhs)
        assert result.source == result.target == space
        assert_allclose(hb.matrix(result), expected, rtol=3e-5 if dtype == "fp32" else 2e-12,
                        atol=2e-6 if dtype == "fp32" else 2e-13)
    info = context.map_cache_info
    assert info["factorizations"] == 1
    assert not info["materializations"]
    assert info["bytes"] < 64 * 1024**2


def test_singular_unpopulated_sparse_component_and_zero_rhs(precision):
    _, context = precision
    space = system(10)
    # The first coordinate is invertible. The remaining strongly connected
    # cycle has a constant null vector, even when the RHS never touches it.
    cycle = np.eye(99) - np.roll(np.eye(99), 1, axis=0)
    matrix = np.zeros((100, 100))
    matrix[0, 0] = 2
    matrix[1:, 1:] = cycle
    mapping = hb.operator_map(matrix, source=space)
    for weight in [0., 1.]:
        rhs = weight * hb.density(space.basis[0])
        with pytest.raises(RuntimeError, match="singular"):
            hb.solve(mapping, rhs)
    assert not context.map_cache_info["materializations"]


def test_near_singular_sparse_inverse_is_checked_before_zero_rhs(precision):
    dtype, _ = precision
    space = system(10)
    epsilon = np.finfo(np.float32 if dtype == "fp32" else np.float64).eps
    # A complete inverse condition estimate detects the poorly determined
    # constant mode. Zero RHS convergence cannot certify this matrix.
    matrix = np.eye(100) - (1 - epsilon / 2) * np.roll(np.eye(100), 1, axis=0)
    mapping = hb.operator_map(matrix, source=space)
    with pytest.raises(RuntimeError, match="singular"):
        hb.solve(mapping, 0 * hb.density(space.basis[0]))


@pytest.mark.parametrize("exponent", [-80, 80])
def test_sparse_global_scale_preserves_solution(precision, exponent):
    dtype, _ = precision
    space = system(10)
    matrix = np.eye(100) + .25j * np.roll(np.eye(100), 1, axis=0)
    expected = (np.arange(100) + 1j * np.arange(100)[::-1]).reshape((10, 10), order="F") / 100
    factor = 2.**exponent
    data = (factor * (matrix @ expected.reshape(-1, order="F"))).reshape((10, 10), order="F")
    result = hb.solve(hb.operator_map(factor * matrix, source=space), hb.operator(data, source=space))
    assert_allclose(hb.matrix(result), expected, rtol=5e-6 if dtype == "fp32" else 3e-13,
                    atol=3e-8 if dtype == "fp32" else 3e-15)


def test_sparse_factor_reused_for_complex_spectator_columns(precision):
    dtype, context = precision
    a, b = system(10), system(3)
    matrix = np.eye(100) + .125j * np.roll(np.eye(100), 1, axis=0)
    mapping = hb.operator_map(matrix, source=a)
    rng = np.random.default_rng(15)
    local = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
    spectator = np.array([[1., .25j, 2.**-40], [.125, 2.**-60, -.125j],
                          [2.**-80, .25, -.5j]])
    expected = np.kron(local, spectator)
    transformed = (matrix @ local.reshape(-1, order="F")).reshape((10, 10), order="F")
    # Opaque imported joint storage prevents a product-state-only shortcut.
    rhs = hb.operator(np.kron(transformed, spectator), source=a & b)
    for _ in range(2):
        result = hb.solve(mapping, rhs)
        assert_allclose(hb.matrix(result), expected,
                        rtol=2e-5 if dtype == "fp32" else 3e-13, atol=0)
    assert context.map_cache_info["factorizations"] == 1
    # The original action check reuses the caller-supplied local coordinate
    # matrix. No joint spectator superoperator is materialized.
    assert context.map_cache_info["materializations"] == {"coordinates": 1}


def upload(runtime, values):
    values = np.asarray(values, dtype=np.complex128)
    return runtime.upload(*values.shape, values.tobytes(order="F"))


def download(runtime, values):
    dtype = np.complex64 if runtime.fp32 else np.complex128
    return np.frombuffer(runtime.download(values), dtype=dtype).reshape((values.rows, values.cols), order="F")


def sparse_factor(runtime, matrix, budget=256 * 1024**2):
    csr = sparse.csr_matrix(matrix)
    return runtime.sparse_factor(csr.shape[0], csr.indptr.tolist(), csr.indices.tolist(), csr.data.tolist(), budget)


def test_sparse_runtime_independently_scales_rhs_columns(precision):
    dtype, _ = precision
    runtime = _core.cpu_runtime(dtype == "fp32", 17)
    matrix = np.array([[1., .125j], [.25, 2.]])
    factor = sparse_factor(runtime, matrix)
    exponent = 100 if dtype == "fp32" else 900
    scales = np.array([2.**-exponent, 1., 2.**exponent])
    expected = np.array([[.25 + .125j], [-.125 + .25j]]) * scales
    result = download(runtime, runtime.sparse_solve(factor, upload(runtime, matrix @ expected)))
    assert_allclose(result / scales, expected / scales,
                    rtol=2e-6 if dtype == "fp32" else 3e-14, atol=0)
    assert factor.dimension == 2
    assert 0 < factor.reciprocal_condition_estimate <= 1
    assert factor.bytes > 0


@pytest.mark.parametrize("large_coefficients", [False, True])
def test_sparse_runtime_finite_complex_components_do_not_need_finite_modulus(precision, large_coefficients):
    dtype, _ = precision
    runtime = _core.cpu_runtime(dtype == "fp32", 17)
    maximum = float(np.finfo(np.float32 if dtype == "fp32" else np.float64).max)
    if large_coefficients:
        matrix = np.array([[(.8 + .8j) * maximum]])
        rhs = np.array([[(.4 + .4j) * maximum]])
        expected = np.array([[.5]])
    else:
        matrix = np.array([[.5]])
        rhs = np.array([[(.4 + .4j) * maximum]])
        expected = np.array([[.8 + .8j]])
    factor = sparse_factor(runtime, matrix)
    result = download(runtime, runtime.sparse_solve(factor, upload(runtime, rhs)))
    if not large_coefficients:
        result = result / maximum
    assert_allclose(result, expected, rtol=3e-6 if dtype == "fp32" else 4e-14)


def test_sparse_runtime_rejects_factor_from_another_precision(precision):
    dtype, _ = precision
    runtime = _core.cpu_runtime(dtype == "fp32", 17)
    other = _core.cpu_runtime(dtype != "fp32", 17)
    factor = sparse_factor(runtime, np.eye(3))
    with pytest.raises(ValueError, match="another Runtime precision or provider"):
        other.sparse_solve(factor, upload(other, np.ones((3, 1))))


def test_sparse_runtime_declines_insufficient_admission_budget(precision):
    dtype, _ = precision
    runtime = _core.cpu_runtime(dtype == "fp32", 17)
    factor = sparse_factor(runtime, np.eye(3), budget=16)
    assert factor.dimension == factor.bytes == 0
