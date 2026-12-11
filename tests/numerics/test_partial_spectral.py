"""Partial extrema retain physical Kets and verify the full spectral count."""

import itertools

import numpy as np
import pytest
from scipy import sparse

import hilbera as hb
from hilbera import _core
from hilbera.numerics.lowering import execution_for


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def _detail(op, k, *, space=None, precision="fp64", highest=False):
    exe = execution_for(op._native_expression, precision=precision)
    result = _core.eigendecomposition(
        exe._native, op._native_expression,
        _core.MathSpace() if space is None else space._native,
        True, k, highest,
    )
    return exe, result


@pytest.mark.parametrize("precision,tol", [("fp32", 6e-6), ("fp64", 4e-12)])
@pytest.mark.parametrize("which", ["lowest", "highest"])
def test_sparse_complex_chain_extrema_without_dense_materialization(precision, tol, which):
    n, k = 192, 4
    space = _space(n)
    phase = np.exp(.37j)
    matrix = sparse.diags([-phase * np.ones(n - 1), 2 * np.ones(n),
                           -phase.conjugate() * np.ones(n - 1)], [-1, 0, 1], format="csr")
    op = hb.operator(matrix, source=space)
    exe = execution_for(op._native_expression, precision=precision)
    before = exe._native.materializations.get((n, n), 0)
    _, detail = _detail(op, k, precision=precision, highest=which == "highest")
    assert detail.partial and 0 < detail.max_krylov_dimension < n
    assert detail.numerical_elements == n * k
    assert exe._native.materializations.get((n, n), 0) == before
    values, states = hb.eigh(op, k=k, which=which, precision=precision)
    exact = 2 - 2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))
    np.testing.assert_allclose(values, exact[:k] if which == "lowest" else exact[-k:], atol=tol, rtol=0)
    vectors = np.column_stack([hb.matrix(state).ravel() for state in states])
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(k), atol=tol, rtol=0)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=tol, rtol=0)
    assert all(state.space == space for state in states)
    _, hot = _detail(op, k, precision=precision, highest=which == "highest")
    assert hot.cache_hit
    # A different mathematical request cannot reuse the wrong cached subset.
    other, _ = hb.eigh(op, k=k + 1, which=which, precision=precision)
    assert len(other) == k + 1


def test_product_sum_only_combines_requested_lowest_states():
    spaces = [_space(n) for n in (13, 17, 19)]
    diagonals = [np.arange(n) * scale for n, scale in zip((13, 17, 19), (.7, 1.1, 1.3))]
    pieces = [hb.operator(sparse.diags(d, format="csr"), source=s) for s, d in zip(spaces, diagonals)]
    op = pieces[0] + pieces[1] + pieces[2]
    space = spaces[0] & spaces[1] & spaces[2]
    exe, detail = _detail(op, 7, space=space)
    assert detail.product_factors == 3 and len(detail.states) == 7
    assert exe._native.materializations.get((4199, 4199), 0) == 0
    expected = sorted(sum(values) for values in itertools.product(*diagonals))
    for which, reference in [("lowest", expected[:7]), ("highest", expected[-7:])]:
        energies, states = hb.eigh(op, k=7, which=which, space=space)
        np.testing.assert_allclose(energies, reference, atol=1e-13, rtol=0)
        for state in states:
            assert state.space == space
            terms = _core.product_terms(state._native_expression)
            assert terms is not None and len(terms.terms) == 1
            assert _core.state_storage_info(state._native_expression)["resident_elements"] <= 49


def test_reducing_blocks_are_all_accounted_for_but_irrelevant_blocks_are_not_solved():
    n = 96
    first = sparse.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr")
    second = first + 50 * sparse.eye(n)
    matrix = sparse.block_diag([second, first], format="csr")
    space = _space(2 * n)
    op = hb.operator(matrix, source=space)
    _, detail = _detail(op, 3)
    assert detail.blocks == 1 and detail.largest_block == n
    energies, states = hb.eigh(op, k=3)
    np.testing.assert_allclose(energies, 2 - 2 * np.cos(np.pi * np.arange(1, 4) / (n + 1)), atol=1e-12)
    for state in states:
        vector = hb.matrix(state).ravel()
        assert np.count_nonzero(vector[:n]) == 0
        # Columns share one compact n-by-k allocation. The existing storage
        # diagnostic charges that complete shared owner once.
        assert _core.state_storage_info(state._native_expression)["resident_elements"] <= n * 3


def test_degenerate_boundary_requires_coverage_and_returns_orthogonal_subset():
    n = 180
    matrix = sparse.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="lil")
    matrix[0, n - 1] = matrix[n - 1, 0] = -1
    matrix = matrix.tocsr()
    space = _space(n)
    op = hb.operator(matrix, source=space)
    values, states = hb.eigh(op, k=2)
    vectors = np.column_stack([hb.matrix(state).ravel() for state in states])
    np.testing.assert_allclose(values, [0, 2 - 2 * np.cos(2 * np.pi / n)], atol=1e-12)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-12)


@pytest.mark.parametrize("precision,tol", [("fp32", 4e-6), ("fp64", 4e-13)])
def test_partial_tensor_global_residual_survives_large_cancelling_identity_shifts(precision, tol):
    a, b = _space(3), _space(4)
    left = np.array([[.5, .25j, .125], [-.25j, .25, .375], [.125, .375, -.5]])
    right = np.diag([-.75, -.25, .25, .75])
    shift = 2.**30
    op = hb.operator(left + shift * np.eye(3), source=a) + hb.operator(right - shift * np.eye(4), source=b)
    values, states = hb.eigh(op, k=3, space=a & b, precision=precision)
    expected = np.kron(left, np.eye(4)) + np.kron(np.eye(3), right)
    vectors = np.column_stack([hb.matrix(state).ravel() for state in states])
    np.testing.assert_allclose(values, np.linalg.eigvalsh(expected)[:3], atol=tol, rtol=0)
    np.testing.assert_allclose(expected @ vectors, vectors * values, atol=tol, rtol=0)
    with pytest.raises(RuntimeError, match="residual tolerance"):
        hb.eigh(op, k=3, space=a & b, precision=precision, rtol=1e-30)


def test_diagonal_partial_avoids_full_state_list_and_rejects_unselected_nonhermitian_block():
    n = 1024
    space = _space(n)
    op = hb.operator(sparse.diags(np.arange(n, dtype=float), format="csr"), source=space)
    _, detail = _detail(op, 3)
    assert detail.blocks == 3 and detail.numerical_elements == 1
    np.testing.assert_array_equal(hb.eigh(op, k=3)[0], [0, 1, 2])
    values = np.arange(n).astype(complex)
    values[-1] += 1j
    bad = hb.operator(sparse.diags(values, format="csr"), source=space)
    with pytest.raises(ValueError, match="Hermitian"):
        hb.eigh(bad, k=3)


def test_partial_request_validation_and_unattainable_accuracy():
    space = _space(3)
    op = hb.operator([[1, .3j, .2], [-.3j, 2, .4j], [.2, -.4j, 3]], source=space)
    assert len(hb.eigh(op)[0]) == 3
    for k in (0, -1, 4):
        with pytest.raises(ValueError):
            hb.eigh(op, k=k)
    with pytest.raises(TypeError):
        hb.eigh(op, k=True)
    with pytest.raises(ValueError, match="which"):
        hb.eigh(op, k=1, which="interior")
    with pytest.raises(ValueError, match="which"):
        hb.eigh(op, which="highest")
    with pytest.raises(ValueError, match="partial"):
        hb.eigh(op, rtol=1e-6)
    with pytest.raises(ValueError, match="tolerance"):
        hb.eigh(op, k=1, rtol=0)
    with pytest.raises(RuntimeError, match="residual tolerance"):
        hb.eigh(op, k=1, rtol=1e-30)
