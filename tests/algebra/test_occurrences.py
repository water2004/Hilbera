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
    projected = (A | A).right @ dag((A | A).right)
    assert_allclose(matrix(projected, space=repeated), np.diag([0, 1]))
