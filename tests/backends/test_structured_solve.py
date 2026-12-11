"""Full-domain inverses, including unpopulated and coupled coordinates."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.linalg import eigh

import hilbera as hb
from hilbera.numerics.execution import execution


@pytest.fixture(params=["fp64", "fp32"])
def precision(request):
    hb.configure(backend="native", precision=request.param, cpu_threads=1)
    context = execution("native", precision=request.param)._native
    context.clear()
    yield request.param, context
    hb.configure(backend="native", precision="fp64")


def system(dimension):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dimension)))


def test_large_diagonal_inverse_keeps_complete_domain_without_supermatrix(precision):
    dtype, context = precision
    space = system(72)
    diagonal = np.linspace(.2, .8, space.dim)
    k = hb.operator(sparse.diags(diagonal, format="csr"), source=space)
    mapping = hb.identity_map(space) - hb.kraus_map(k)
    rng = np.random.default_rng(5)
    data = rng.standard_normal((space.dim, space.dim)) + 1j * rng.standard_normal((space.dim, space.dim))
    expected = data / (1 - diagonal[:, None] * diagonal[None, :])
    rhs = hb.operator(data, source=space)
    for _ in range(2):
        result = hb.solve(mapping, rhs)
        assert result.source == result.target == space
        assert_allclose(hb.matrix(result), expected, rtol=5e-6 if dtype == "fp32" else 2e-13)
        residual = np.max(np.abs(hb.matrix(mapping @ result) - data)) / np.max(np.abs(data))
        assert residual <= (3e-5 if dtype == "fp32" else 1e-9)
    tiny = hb.solve(mapping, 1e-30 * rhs)
    assert_allclose(hb.matrix(tiny) / 1e-30, expected, rtol=5e-6 if dtype == "fp32" else 2e-13)
    info = context.map_cache_info
    assert info["factorizations"] == 1
    assert not info["materializations"]
    assert info["bytes"] < 4 * 1024**2


@pytest.mark.parametrize("mode", ["plain", "compose", "local", "product"])
def test_original_action_residual_rejects_selected_precision_cancellation(precision, mode):
    dtype, _ = precision
    a, b = system(8), system(3)
    identity = hb.identity_map(a)
    mapping = identity - (1 - 2**-30) * identity
    if mode == "compose":
        mapping = mapping @ identity
    if mode == "local":
        full = a & b
        rhs = hb.operator(np.ones((full.dim, full.dim)), source=full)
    elif mode == "product":
        rhs = hb.joint(hb.density(a.basis[0]), hb.density(b.basis[0]))
    else:
        rhs = hb.density(a.basis[0])
    # The assembled FP32 coefficient 2**-30 is representable, but the
    # original staged scale rounds q to one. Check fresh and cached solves,
    # including a tiny branch which must not pass an absolute floor.
    for weight in [1., 2.**-100]:
        if dtype == "fp32":
            # A proved scalar spectator factor may expose numerical singularity
            # already at its 1x1 LU, before the original-action residual check.
            with pytest.raises(RuntimeError, match="original map residual.*selected precision|numerically singular"):
                hb.solve(mapping, weight * rhs)
        else:
            result = hb.solve(mapping, weight * rhs)
            assert_allclose(hb.matrix(result) / weight, 2**30 * hb.matrix(rhs), rtol=3e-13)
            assert_allclose(hb.matrix(mapping @ result) / weight, hb.matrix(rhs), rtol=3e-13)


def test_hidden_nullspace_is_rejected_for_diagonal_rhs(precision):
    _, context = precision
    space = system(12)
    diagonal = np.ones(space.dim)
    diagonal[0] = .5
    mapping = hb.identity_map(space) - hb.kraus_map(hb.operator(sparse.diags(diagonal), source=space))
    rhs = hb.operator(sparse.csr_matrix(([1.], ([0], [0])), shape=(space.dim, space.dim)), source=space)
    with pytest.raises(RuntimeError, match="singular"):
        hb.solve(mapping, rhs)
    assert not context.map_cache_info["materializations"]


def test_population_cycle_and_one_way_coupling_use_all_blocks(precision):
    dtype, context = precision
    space = system(12)
    amplitudes = []
    reference = np.eye(space.dim**2, dtype=complex)
    for destination, origin, amplitude in [(1, 0, .5), (0, 1, .4), (2, 1, .3), (3, 2, .7), (5, 4, .2)]:
        data = sparse.csr_matrix(([amplitude], ([destination], [origin])), shape=(space.dim, space.dim))
        amplitudes.append(hb.operator(data, source=space))
        reference[destination * (space.dim + 1), origin * (space.dim + 1)] -= amplitude**2
    mapping = hb.identity_map(space) - hb.kraus_map(amplitudes)
    data = np.arange(space.dim**2).reshape(space.dim, space.dim) / 17 + .1j
    rhs = hb.operator(data, source=space)
    result = hb.matrix(hb.solve(mapping, rhs))
    expected = np.linalg.solve(reference, data.reshape(-1, order="F")).reshape(data.shape, order="F")
    assert_allclose(result, expected, rtol=3e-6 if dtype == "fp32" else 2e-13)
    assert_allclose(hb.matrix(mapping @ hb.operator(result, source=space)), data,
                    rtol=3e-6 if dtype == "fp32" else 2e-13)
    assert not context.map_cache_info["materializations"]


def test_local_inverse_preserves_entangled_rhs_and_batches_spectator_columns(precision):
    dtype, context = precision
    a, b = system(3), system(12)
    full = a & b
    diagonal = np.array([.4, .8, 1.1])
    k = hb.operator(np.diag(diagonal), source=a)
    local = hb.kraus_map(k)
    rng = np.random.default_rng(11)
    data = rng.standard_normal((full.dim, full.dim)) + 1j * rng.standard_normal((full.dim, full.dim))
    rhs = hb.operator(data, source=full)
    result = hb.solve(local, rhs)
    assert result.source == result.target == full
    assert_allclose(hb.matrix(local @ result), data,
                    rtol=4e-6 if dtype == "fp32" else 3e-13, atol=2e-6 if dtype == "fp32" else 1e-13)
    info = context.map_cache_info
    assert info["factorizations"] == 1
    assert info["bytes"] < 10000


def test_singular_coherence_block_is_checked_even_for_zero_rhs(precision):
    _, _ = precision
    space = system(10)
    projectors = [hb.operator(sparse.csr_matrix(([1.], ([i], [i])), shape=(10, 10)), source=space) for i in range(10)]
    mapping = hb.kraus_map(projectors)
    with pytest.raises(RuntimeError, match="singular"):
        hb.solve(mapping, 0 * hb.identity(space))


def test_compact_solution_follows_support_only_after_full_inverse_check(precision):
    _, context = precision
    space = system(24)
    k = hb.operator(sparse.diags(np.linspace(.2, .8, space.dim)), source=space)
    mapping = hb.identity_map(space) - hb.kraus_map(k)
    result = hb.solve(mapping, hb.density(space.basis[7]))
    info = hb._core.state_storage_info(result._native_expression)
    assert info["resident_elements"] == 1
    assert not context.map_cache_info["materializations"]
    assert hb.trace(result) == pytest.approx(1 / (1 - np.linspace(.2, .8, 24)[7]**2), rel=4e-6)


@pytest.mark.parametrize("q", [.8, .9999])
def test_certified_evolution_inverse_is_matrix_free_and_keeps_weight(precision, q):
    dtype, context = precision
    if dtype == "fp32" and q > .9:
        pytest.skip("near-singular FP64 conditioning case")
    space = system(18)
    v = np.linspace(.2, 1.2, space.dim)
    v /= np.linalg.norm(v)
    h = np.outer(v, v)
    model = hb.coherent(hb.operator(h, source=space))
    channel = hb.evolution_map(model, .43, space=space)
    mapping = hb.identity_map(space) - q * channel
    rhs = hb.density(space.basis[0])
    result = hb.solve(mapping, rhs)
    assert isinstance(result, hb.DensityOperator)
    values, vectors = eigh(h)
    b = np.zeros((space.dim, space.dim)); b[0, 0] = 1
    transformed = vectors.conj().T @ b @ vectors
    expected = vectors @ (transformed / (1 - q * np.exp(-.43j * (values[:, None] - values[None, :])))) @ vectors.conj().T
    assert_allclose(hb.matrix(result), expected,
                    rtol=2e-4 if dtype == "fp32" else 3e-8, atol=2e-6 if dtype == "fp32" else 3e-9)
    assert hb.trace(result).real == pytest.approx(1 / (1 - q), rel=2e-5 if dtype == "fp32" else 2e-9)
    assert not context.map_cache_info["materializations"]
    tiny = hb.solve(mapping, 1e-30 * rhs)
    assert_allclose(hb.matrix(tiny) / 1e-30, hb.matrix(result),
                    rtol=3e-4 if dtype == "fp32" else 4e-8, atol=1e-5 if dtype == "fp32" else 3e-9)


def test_certified_dense_kraus_effect_uses_a_conservative_exact_bound(precision):
    dtype, context = precision
    space = system(12)
    rng = np.random.default_rng(73)
    k, _ = np.linalg.qr(rng.standard_normal((space.dim, space.dim)) + 1j * rng.standard_normal((space.dim, space.dim)))
    mapping = hb.identity_map(space) - .3 * hb.kraus_map(hb.operator(k, source=space))
    b = rng.standard_normal((space.dim, space.dim)) + 1j * rng.standard_normal((space.dim, space.dim))
    result = hb.solve(mapping, hb.operator(b, source=space))
    expected = np.linalg.solve(np.eye(space.dim**2) - .3 * np.kron(k.conj(), k), b.ravel(order="F"))
    assert_allclose(hb.matrix(result).ravel(order="F"), expected,
                    rtol=2e-5 if dtype == "fp32" else 2e-8, atol=2e-6 if dtype == "fp32" else 2e-9)
    assert not context.map_cache_info["materializations"]


def test_invertible_signed_map_does_not_acquire_density_semantics(precision):
    _, _ = precision
    space = system(8)
    dephase = hb.kraus_map([state @ hb.dag(state) for state in space.basis])
    mapping = hb.identity_map(space) + .3 * dephase
    rhs = hb.density(hb.ket(np.ones(8) / np.sqrt(8), space=space))
    result = hb.solve(mapping, rhs)
    assert not isinstance(result, hb.DensityOperator)
    assert np.linalg.eigvalsh(hb.matrix(result)).min() < -.01


@pytest.mark.parametrize("kwargs", [{"rtol": -1}, {"atol": float("nan")}, {"rtol": 0, "atol": 0}])
def test_invalid_solve_tolerances_fail_before_execution(kwargs):
    space = system(2)
    with pytest.raises(ValueError, match="tolerances"):
        hb.solve(hb.identity_map(space), hb.identity(space), **kwargs)
