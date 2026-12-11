"""Linear-map configuration contracts against independent dense references."""

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.space_base import UNIT
from hilbera.dynamics.preparation import prepare_dynamics
from hilbera.numerics.execution import execution


def primitive(dim):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dim)))


def test_common_nuclear_algebra_and_sector_projectors_keep_distinct_scopes():
    G, E, N, F = (primitive(n) for n in (2, 1, 2, 3))
    source = ((G & N) | (E & N)) & F
    z = hb.operator([[.3, .2j], [-.2j, -.6]], source=N)
    x = hb.operator([[0, 1], [1, 0]], source=N)
    nz, nx = hb.matrix(z), hb.matrix(x)
    whole = np.kron(np.eye(3), np.kron(nz, np.eye(3)))
    ground = np.kron(np.diag([1, 1, 0]), np.kron(nz, np.eye(3)))
    assert_allclose(hb.matrix(z, space=source), whole)
    assert_allclose(hb.matrix(hb.identity(G) @ z, space=source), ground)
    h = 2 * (hb.identity(G) @ z**2) + 3 * (hb.identity(E) @ z**2)
    assert_allclose(hb.matrix(h, space=source), np.kron(np.diag([2, 2, 3]), np.kron(nz @ nz, np.eye(3))))
    assert_allclose(hb.matrix(x @ z, space=source), np.kron(np.eye(3), np.kron(nx @ nz, np.eye(3))))
    assert_allclose(hb.matrix(hb.dag(x @ z), space=source), np.kron(np.eye(3), np.kron(nz @ nx, np.eye(3))))
    local = hb.identity(G) @ z
    complete = hb.identity(source) @ local @ hb.identity(source)
    assert_allclose(hb.matrix(complete**0), np.eye(source.dim))
    # An explicit local G&N map keeps its endpoint when extended elsewhere.
    restricted = hb.operator(np.kron(np.eye(2), nz), source=G & N)
    assert_allclose(hb.matrix(restricted**0, space=source), np.kron(np.diag([1, 1, 0]), np.eye(6)))


def test_rectangular_contexts_are_exact_and_do_not_pair_different_spectators():
    E, G, N, F = (primitive(n) for n in (1, 1, 2, 3))
    source = (E & N) | (G & N) | (E & F)
    d = (2j * G.basis[0]) @ hb.dag(E.basis[0])
    # The F context has no destination G&F in this explicitly declared system.
    # Only the full common N context contributes, in both adjoint directions.
    j_e, j_g = source.inclusion(E & N), source.inclusion(G & N)
    expected = 2j * hb.matrix(j_g) @ hb.matrix(j_e).conj().T
    assert_allclose(hb.matrix(d, space=source), expected)
    assert_allclose(hb.matrix(hb.dag(d), space=source), expected.conj().T)
    with pytest.raises(hb.SpaceError):
        hb.matrix(d, space=(E & N) | (G & F))
    with pytest.raises(hb.SpaceError):
        hb.matrix(d, space=E & G)


def test_complete_composite_endpoints_cannot_be_implicitly_compressed():
    A, B, C, N, F = (primitive(n) for n in (1, 2, 1, 2, 3))
    local = hb.operator(np.eye(3), source=A | B)
    for source in (A | C, (A & N) | (B & F), ((A | B) & N) | (A & F)):
        with pytest.raises(hb.SpaceError):
            hb.matrix(local, space=source)
    with pytest.raises(hb.SpaceError):
        hb.matrix(hb.identity(A), space=B | C)
    # Numerical zeros cannot authorize truncating a declared endpoint either.
    sparse_scope = hb.operator(np.diag([1, 0, 0]), source=A | B)
    with pytest.raises(hb.SpaceError):
        hb.matrix(sparse_scope, space=A)


def test_partial_unit_occupancy_needs_explicit_input_and_output_endpoints():
    F, M = primitive(2), primitive(2)
    f0, f1 = F.basis
    optional = UNIT | F
    source = M | (F & M)
    state = hb.ket(np.arange(1, source.dim + 1), space=source)
    with pytest.raises(hb.SpaceError):
        f0 @ state
    with pytest.raises(hb.SpaceError):
        hb.dag(f0) @ state
    create = hb.identity(source) @ f1 @ hb.identity(source)
    erase = hb.identity(source) @ hb.dag(f1) @ hb.identity(source)
    empty = source.inclusion(M)
    occupied = source.inclusion(F & M)
    local = np.kron([[0], [1]], np.eye(M.dim))
    expected = hb.matrix(occupied) @ local @ hb.matrix(empty).conj().T
    assert_allclose(hb.matrix(create), expected)
    assert_allclose(hb.matrix(hb.identity(source) @ (f1 @ hb.identity(source))), expected)
    assert_allclose(hb.matrix(erase), expected.conj().T)
    assert source == optional & M
    # One Bra on a complete two-sector domain coherently merges both branches.
    vacuum = optional.inclusion(UNIT)
    one = optional.inclusion(F) @ f1
    merge = hb.dag(vacuum + 1j * one)
    merged = merge @ state
    expected_merge = np.kron([[1, 0, -1j]], np.eye(M.dim))
    assert merged.space == M
    assert_allclose(hb.matrix(merged), expected_merge @ hb.matrix(state))


def test_distributed_states_basis_roundtrip_and_serialization_share_coordinates():
    N, G, E = (primitive(n) for n in (2, 1, 2))
    g, = G.basis
    e0, e1 = E.basis
    n0, n1 = N.basis
    nuclear = (n0 + 2j*n1) / np.sqrt(5)
    left = hb.joint(g | (e0 + 3j*e1), nuclear)
    right = (hb.joint(g, nuclear)) | (hb.joint(e0 + 3j*e1, nuclear))
    assert left.space == right.space
    assert_allclose(hb.matrix(left), hb.matrix(right))
    electronic = G | E
    vectors = (electronic.inclusion(G) @ g, electronic.inclusion(E) @ e0, electronic.inclusion(E) @ e1)
    alternate = hb.Basis(*(hb.joint(e, n) for e in vectors for n in N.basis))
    amplitudes = np.kron([1, 1, 3j], [1, 2j]) / np.sqrt(5)
    assert_allclose(hb.matrix(right, target_basis=alternate).ravel(), amplitudes)
    restored = hb.ket(amplitudes, space=right.space, basis=alternate)
    assert_allclose(hb.matrix(restored), hb.matrix(left))
    a, b, basis = pickle.loads(pickle.dumps((left, right, alternate)))
    assert a.space == b.space == left.space
    assert_allclose(hb.matrix(a), hb.matrix(b))
    assert_allclose(hb.matrix(b, target_basis=basis).ravel(), amplitudes)


def test_equivalent_configurations_reuse_model_and_operator_map_preparation():
    G, E, N = (primitive(n) for n in (1, 2, 2))
    left, right = (G | E) & N, (G & N) | (E & N)
    h = hb.operator([[1, .3j], [-.3j, 2]], source=N)
    model = hb.coherent(h)
    exe = execution("native", precision="fp64")
    first, second = prepare_dynamics(model, left, exe), prepare_dynamics(model, right, exe)
    assert first.generator._native is second.generator._native
    channel = hb.evolution_map(model, .1)
    assert channel._bind(channel._input_layout(left)) is channel._bind(channel._input_layout(right))
