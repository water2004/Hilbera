"""Full-domain inverses, including unpopulated and coupled coordinates."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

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
    info = context.map_cache_info
    assert info["factorizations"] == 1
    assert not info["materializations"]
    assert info["bytes"] < 4 * 1024**2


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
