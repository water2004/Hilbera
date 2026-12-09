import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import HilbertSpace, Ket, SpaceError, dag, identity, matrix, on, operator


def test_map_from_a_sector_to_the_whole_sum_and_its_adjoint():
    a, b, c = Ket(), Ket(), Ket()
    A, B = HilbertSpace(a), HilbertSpace(b, c)
    joint = A | B
    column = np.array([[1j], [2], [-3j]])
    promote = operator(column, source=A, target=joint)
    expected = np.column_stack((column, np.zeros((3, 2))))
    assert_allclose(matrix(promote, space=joint), expected)
    assert_allclose(matrix(on(dag(promote), joint, target=joint)), expected.conj().T)
    assert on(promote, A).target == joint


def test_destructive_sector_contraction_keeps_the_surviving_spectator():
    a, b, f0, f1, n0, n1 = (Ket() for _ in range(6))
    A, B, F, N = HilbertSpace(a), HilbertSpace(b), HilbertSpace(f0, f1), HilbertSpace(n0, n1)
    space = (A | (B & F)) & N
    erase = on(dag(b & (f0 + 1j*f1)), space)
    expected = np.kron([[0, 1, -1j]], np.eye(2))
    assert erase.target == N
    assert_allclose(matrix(erase), expected)
    assert_allclose(matrix(dag(erase)), expected.conj().T)


def test_noncontiguous_replacement_preserves_input_grouping_and_order():
    a, u, f, v, n0, n1 = (Ket() for _ in range(6))
    A, U, F, V = (HilbertSpace(x) for x in (a, u, f, v))
    N = HilbertSpace(n0, n1)
    source = A & (N & F)
    target = U & (N & V)
    pair = (2j * (u & v)) @ dag(a & f)
    result = on(pair, source)
    assert result.target == target
    assert_allclose(matrix(result), 2j * np.eye(2))
    for restricted in (on(pair, source, target=target), on(pair, source, axes=(0, 2))):
        assert_allclose(matrix(restricted), matrix(result))


def test_distinct_sector_paths_remain_ambiguous_even_with_an_axis_restriction():
    a, r = Ket(), Ket()
    A, R = HilbertSpace(a), HilbertSpace(r)
    repeated = (A | A) & R
    with pytest.raises(SpaceError, match="ambiguous"):
        on(identity(A), repeated, axes=(0,))
    projected = (A | A).inclusion(1) @ dag((A | A).inclusion(1))
    assert_allclose(matrix(projected, space=repeated), np.diag([0, 1]))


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
    assert_allclose(matrix(on(local, joint)), reference)
    assert_allclose(matrix(local @ state).ravel(), acted)
    assert_allclose(expectation(state, local), np.vdot(amplitudes, acted))
    assert_allclose(matrix(evolve(state, coherent(local), .17)).ravel(),
                    expm(-.17j * reference) @ amplitudes, atol=2e-12)
    expected = np.outer(acted, acted.conj())
    assert_allclose(matrix(kraus_map((local,)) @ density(state)), expected, atol=2e-14)
    assert_allclose(matrix(local @ density(state) @ dag(local)), expected, atol=2e-14)


def test_repeated_rectangular_factors_match_the_declared_spectators():
    from functools import reduce
    from operator import and_

    A, B = HilbertSpace(Ket()), HilbertSpace(Ket())
    joint = reduce(and_, [A] * 18)
    output = reduce(and_, [B] + [A] * 17)
    source = reduce(and_, [A] * 9)
    change = operator([[2j]], source=source, target=reduce(and_, [B] + [A] * 8))
    with pytest.raises(SpaceError, match="no placement"):
        on(change, joint, target=output, axes=tuple(range(9, 18)))
    with pytest.raises(SpaceError, match="ambiguous"):
        on(change, joint, target=output)
    selected = on(change, joint, target=output, axes=tuple(range(0, 18, 2)))
    assert_allclose(matrix(selected), [[2j]])
    with pytest.raises(SpaceError, match="no placement"):
        on(change, joint, target=reduce(and_, [B] * 18))


def test_kraus_arms_share_the_output_before_resolving_a_selected_axis():
    from hilbera import kraus_map

    f = Ket()
    F, A, B = HilbertSpace(f), HilbertSpace(Ket(), Ket()), HilbertSpace(Ket(), Ket())
    source = (F & A) | (F & B)
    read = dag(f)
    with pytest.raises(SpaceError, match="ambiguous"):
        on(read, source, axes=(0,))
    second = np.array([[0, 0, 1j, 0], [0, 0, 0, 1]])
    k = operator(second, source=source, target=A)
    channel = on(kraus_map((read, k)), source, axes=(0,))
    coordinates = np.arange(16).reshape(4, 4) + 1j * np.eye(4)
    output = channel @ operator(coordinates, source=source, target=source)
    assert output.source == output.target == A
    assert_allclose(matrix(output), coordinates[:2, :2] + second @ coordinates @ second.conj().T)
