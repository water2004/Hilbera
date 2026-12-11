"""Eigenpairs keep mathematical endpoints and certified structural support."""

import numpy as np
import pytest
from scipy import linalg, sparse

import hilbera as hb
from hilbera import _core
from hilbera.numerics.lowering import execution_for, storage_info


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def _native(op, space=None, precision="fp64", hermitian=True):
    exe = execution_for(op._native_expression, precision=precision)
    result = _core.eigendecomposition(exe._native, op._native_expression,
                                     _core.MathSpace() if space is None else space._native,
                                     hermitian)
    return exe, result


@pytest.mark.parametrize("precision,tol", [("fp32", 3e-6), ("fp64", 3e-13)])
def test_dense_hermitian_eigenpairs_and_projector(precision, tol):
    space = _space(7)
    rng = np.random.default_rng(120)
    q, _ = np.linalg.qr(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)))
    exact = np.array([-3., -1., -1., 0., 2., 2., 4.])
    values = (q * exact) @ q.conj().T
    op = hb.operator(values, source=space)
    energies, states = hb.eigh(op, precision=precision)
    assert all(isinstance(state, hb.Ket) and state.space == space for state in states)
    columns = np.column_stack([hb.matrix(state).ravel() for state in states])
    np.testing.assert_allclose(energies, exact, atol=tol * 10)
    np.testing.assert_allclose(values @ columns, columns * energies, atol=tol * 10)
    np.testing.assert_allclose(columns.conj().T @ columns, np.eye(7), atol=tol)
    for state in states:
        assert {owner.precision for owner in storage_info(state._native_expression)[0]} == {precision}
    continued = hb.evolve(states[4], hb.coherent(op), .07, precision=precision)
    np.testing.assert_allclose(hb.matrix(continued).ravel(),
                               columns[:, 4] * np.exp(-.07j * energies[4]), atol=tol * 10)
    # A degenerate subspace has a unique projector despite its arbitrary basis.
    projector = states[1] @ hb.dag(states[1]) + states[2] @ hb.dag(states[2])
    np.testing.assert_allclose(hb.matrix(projector), q[:, 1:3] @ q[:, 1:3].conj().T, atol=tol * 4)


@pytest.mark.parametrize("precision,tol", [("fp32", 2e-5), ("fp64", 2e-12)])
def test_general_and_defective_operators(precision, tol):
    space = _space(4)
    value = np.array([[1, 3, 0, 0], [0, 1, 0, 0], [0, 0, 2j, 1], [0, 0, 0, -1j]], complex)
    op = hb.operator(value, source=space)
    energies, states = hb.eig(op, precision=precision)
    columns = np.column_stack([hb.matrix(state).ravel() for state in states])
    np.testing.assert_allclose(value @ columns, columns * energies, atol=tol)
    np.testing.assert_allclose(np.linalg.norm(columns, axis=0), 1, atol=tol)
    np.testing.assert_allclose(sorted(energies, key=lambda z: (z.real, z.imag)),
                               sorted(linalg.eigvals(value), key=lambda z: (z.real, z.imag)), atol=tol)
    # eig does not claim these right eigenvectors form an invertible basis.
    assert np.linalg.cond(columns) > 1 / tol
    with pytest.raises(ValueError, match="Hermitian"):
        hb.eigh(op, precision=precision)


def test_open_endpoints_and_product_eigenstates():
    a, b = _space(6), _space(7)
    rng = np.random.default_rng(7)
    ha = rng.normal(size=(6, 6)); ha += ha.T.copy()
    hb_ = rng.normal(size=(7, 7)); hb_ += hb_.T.copy()
    op = hb.operator(ha, source=a) + hb.operator(hb_, source=b)
    with pytest.raises(hb.SpaceError):
        hb.eigh(op)
    exe = execution_for(op._native_expression, precision="fp64")
    materializations = exe._native.materializations.get((42, 42), 0)
    exe, detail = _native(op, a & b)
    assert detail.product_factors == 2
    assert detail.largest_block == 7
    assert detail.numerical_elements == 6**2 + 7**2
    assert exe._native.materializations.get((42, 42), 0) == materializations
    energies, states = hb.eigh(op, space=a & b)
    exact = sorted(x + y for x in linalg.eigvalsh(ha) for y in linalg.eigvalsh(hb_))
    np.testing.assert_allclose(energies, exact, atol=2e-13)
    for state in states[::7]:
        products = _core.product_terms(state._native_expression)
        assert products is not None and len(products.terms) == 1
        assert state.space == a & b
        # Local eigenvectors share the complete 6x6 and 7x7 basis allocations.
        # Storage diagnostics include the complete owner of each column view;
        # a mathematical product still has only two local vector factors.
        assert _core.state_storage_info(state._native_expression)["resident_elements"] <= 6**2 + 7**2
    _, again = _native(op, a & b)
    assert again.cache_hit
    # Explicit direct sum context is a different mathematical spectrum.
    energies_sum, _ = hb.eigh(op, space=a | b)
    np.testing.assert_allclose(energies_sum, sorted([*linalg.eigvalsh(ha), *linalg.eigvalsh(hb_)]), atol=1e-13)


def test_reducing_blocks_and_tiny_nonzero_couplings():
    space = _space(144)
    block = np.array([[0, .2j, 0], [-.2j, 1, .3], [0, .3, 2]], complex)
    matrix = sparse.block_diag([block + k * np.eye(3) for k in range(48)], format="csr")
    op = hb.operator(matrix, source=space)
    exe = execution_for(op._native_expression, precision="fp64")
    materializations = exe._native.materializations.get((144, 144), 0)
    exe, detail = _native(op)
    assert detail.largest_block == 3 and detail.blocks == 48
    assert detail.numerical_elements <= 48 * 9 + 1
    assert exe._native.materializations.get((144, 144), 0) == materializations
    energies, states = hb.eigh(op)
    for energy, state in zip(energies[::13], states[::13]):
        vector = hb.matrix(state).ravel()
        np.testing.assert_allclose(matrix @ vector, energy * vector, atol=2e-13)
        # Each compact three-coordinate Ket is a view into its block's shared
        # 3x3 basis; counting only the first three values hid retained storage.
        assert np.count_nonzero(vector) <= 3
        assert _core.state_storage_info(state._native_expression)["resident_elements"] <= 9
    small_space = _space(2)
    weak = hb.operator([[0, 1e-30], [1e-30, 1]], source=small_space)
    _, weak_detail = _native(weak)
    assert weak_detail.largest_block == 2


def test_diagonal_near_degeneracy_and_precision():
    space = _space(256)
    diagonal = np.arange(256, dtype=float)
    diagonal[1] = 1e-13
    op = hb.operator(sparse.diags(diagonal, format="csr"), source=space)
    _, detail = _native(op)
    assert detail.largest_block == 1 and detail.numerical_elements == 1
    energies, states = hb.eigh(op)
    assert energies[1] > energies[0]
    np.testing.assert_allclose(energies, diagonal, rtol=0, atol=0)
    assert all(_core.state_storage_info(state._native_expression)["resident_elements"] == 1 for state in states)
    energies32, states32 = hb.eigh(op, precision="fp32")
    assert hb.matrix(states32[3]).dtype == np.complex64
    assert energies32[1] > 0


def test_spectators_shift_cancellation_and_time_boundary():
    a, b, c = _space(2), _space(3), _space(2)
    z = hb.operator(np.diag([-1., 1.]), source=a)
    exe = execution_for(z._native_expression, precision="fp64")
    materializations = exe._native.materializations.get((12, 12), 0)
    exe, detail = _native(z, a & b & c)
    assert detail.product_factors == 3
    assert len(detail.states) == 12
    assert exe._native.materializations.get((12, 12), 0) == materializations
    x = hb.operator([[1j, 1], [1, 1j]], source=a)
    y = hb.operator(np.diag([-1j, 1 - 1j, 2 - 1j]), source=b)
    # Local non-Hermitian identity shifts cancel in the complete operator.
    energies, _ = hb.eigh(x + y, space=a & b)
    np.testing.assert_allclose(energies, [-1, 0, 1, 1, 2, 3], atol=1e-13)
    with pytest.raises(ValueError, match="at_time"):
        hb.eigh(hb.cos(hb.t) * z)
    np.testing.assert_allclose(hb.eigh(hb.at_time(hb.cos(hb.t) * z, 0))[0], [-1, 1])
    with pytest.raises(hb.SpaceError, match="endomorphism"):
        hb.eig(a.basis[0] @ hb.dag(c.basis[0]))


def test_cached_results_are_immutable_and_context_can_release_cache():
    space = _space(3)
    op = hb.operator([[1, .1, 0], [.1, 2, .2], [0, .2, 3]], source=space)
    exe, first = _native(op)
    energies, states = hb.eigh(op)
    original = hb.matrix(states[0])
    doubled = 2 * states[0]
    np.testing.assert_allclose(hb.matrix(doubled), 2 * original)
    _, hot = _native(op)
    assert hot.cache_hit
    np.testing.assert_array_equal(hb.matrix(hb.eigh(op)[1][0]), original)
    exe._native.clear()
    _, after = _native(op)
    assert not after.cache_hit
    np.testing.assert_array_equal(hb.matrix(states[0]), original)
