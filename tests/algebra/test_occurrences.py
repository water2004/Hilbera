"""Local endpoints in exclusive sectors and labeled tensor factors."""

from hilbera import joint as joint_state
from functools import reduce

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import HilbertSpace, Ket, SpaceError, dag, identity, matrix, operator


def test_map_from_a_sector_to_the_whole_sum_and_its_adjoint():
    a, b, c = Ket(), Ket(), Ket()
    A, B = HilbertSpace(a), HilbertSpace(b, c)
    joint = A | B
    column = np.array([[1j], [2], [-3j]])
    promote = operator(column, source=A, target=joint)
    expected = np.column_stack((column, np.zeros((3, 2))))
    assert_allclose(matrix(promote, space=joint), expected)
    assert_allclose(matrix(identity(joint) @ dag(promote) @ identity(joint)), expected.conj().T)
    assert (promote @ identity(A)).target == joint


def test_destructive_sector_contraction_keeps_the_surviving_spectator():
    a, b, f0, f1, n0, n1 = (Ket() for _ in range(6))
    A, B, F, N = HilbertSpace(a), HilbertSpace(b), HilbertSpace(f0, f1), HilbertSpace(n0, n1)
    space = (A | (B & F)) & N
    # A partial contraction has an explicit surviving endpoint; no automatic
    # disappearance of the A sector is inferred from a bare Bra.
    with pytest.raises(SpaceError):
        matrix(dag(joint_state(b, f0 + 1j*f1)) @ identity(space))
    erase = identity(N) @ dag(joint_state(b, f0 + 1j*f1)) @ identity(space)
    expected = np.kron([[0, 1, -1j]], np.eye(2))
    assert erase.target == N
    assert_allclose(matrix(erase), expected)
    assert_allclose(matrix(dag(erase)), expected.conj().T)


def test_rectangular_replacement_preserves_labeled_spectators():
    a, u, f, v, n0, n1 = (Ket() for _ in range(6))
    A, U, F, V = (HilbertSpace(x) for x in (a, u, f, v))
    N = HilbertSpace(n0, n1)
    source = A & (N & F)
    target = U & (N & V)
    pair = (2j * (joint_state(u, v))) @ dag(joint_state(a, f))
    result = pair @ identity(source)
    assert result.target == target
    assert_allclose(matrix(result), 2j * np.eye(2))
    assert_allclose(matrix(identity(target) @ pair @ identity(source)), matrix(result))


def test_shared_factor_in_exclusive_configurations_has_one_complete_action():
    a, b, r = Ket(), Ket(), Ket()
    A, B, R = HilbertSpace(a), HilbertSpace(b), HilbertSpace(r)
    repeated = A | (B & A)
    assert_allclose(matrix(identity(A), space=repeated & R), np.eye(2))
    selected = repeated.inclusion(B & A)
    projected = selected @ dag(selected)
    assert_allclose(matrix(projected, space=repeated & R), np.diag([0, 1]))


def test_public_operations_use_the_same_nested_sector_on_an_entangled_input():
    from scipy.linalg import block_diag, expm
    from hilbera import coherent, density, evolve, expectation, ket, kraus_map

    unused, spin, nucleus, field = (HilbertSpace(*(Ket() for _ in range(n))) for n in (1, 2, 3, 2))
    joint = (unused | (spin & nucleus)) & field
    h = np.array([[.2, 1 + .3j], [1 - .3j, -.7]])
    local = operator(h, source=spin, target=spin)
    reference = np.kron(block_diag(np.zeros((1, 1)), np.kron(h, np.eye(3))), np.eye(2))
    rng = np.random.default_rng(23)
    amplitudes = rng.normal(size=joint.dim) + 1j * rng.normal(size=joint.dim)
    amplitudes /= np.linalg.norm(amplitudes)
    state = ket(amplitudes, space=joint)
    acted = reference @ amplitudes
    assert_allclose(matrix(local, space=joint), reference)
    assert_allclose(matrix(local @ identity(joint)), reference)
    assert_allclose(matrix(local @ state).ravel(), acted)
    assert_allclose(expectation(state, local), np.vdot(amplitudes, acted))
    assert_allclose(matrix(evolve(state, coherent(local), .17)).ravel(),
                    expm(-.17j * reference) @ amplitudes, atol=2e-12)
    expected = np.outer(acted, acted.conj())
    assert_allclose(matrix(kraus_map((local,)) @ density(state)), expected, atol=2e-14)
    assert_allclose(matrix(local @ density(state) @ dag(local)), expected, atol=2e-14)


def test_many_independent_factors_determine_replacement_without_axis_search():
    spaces = [HilbertSpace(Ket()) for _ in range(18)]
    output = HilbertSpace(Ket())
    joint = reduce(lambda a, b: a & b, spaces)
    source = reduce(lambda a, b: a & b, spaces[::2])
    local_target = reduce(lambda a, b: a & b, [output, *spaces[2::2]])
    change = operator([[2j]], source=source, target=local_target)
    selected = change @ identity(joint)
    expected_space = reduce(lambda a, b: a & b, [output, *spaces[1:]])
    assert selected.target == expected_space
    assert_allclose(matrix(selected), [[2j]])
    alien = HilbertSpace(Ket())
    with pytest.raises(SpaceError):
        matrix(change @ identity(alien))


def test_kraus_arms_use_common_output_to_resolve_exclusive_sector():
    from hilbera import kraus_map

    f = Ket()
    F, A, B = HilbertSpace(f), HilbertSpace(Ket(), Ket()), HilbertSpace(Ket(), Ket())
    source = (F & A) | (F & B)
    read = dag(f)
    contracted = read @ identity(source)
    assert contracted.target == A | B
    assert_allclose(matrix(contracted), np.eye(4))
    second = np.array([[0, 0, 1j, 0], [0, 0, 0, 1]])
    k = operator(second, source=source, target=A)
    channel = kraus_map((read, k), source=source, target=A)
    coordinates = np.arange(16).reshape(4, 4) + 1j * np.eye(4)
    output = channel @ operator(coordinates, source=source, target=source)
    assert output.source == output.target == A
    assert_allclose(matrix(output), coordinates[:2, :2] + second @ coordinates @ second.conj().T)
