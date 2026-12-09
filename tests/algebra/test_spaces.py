from math import sqrt
from weakref import WeakSet

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    Basis, Bra, DensityOperator, HilbertSpace, Ket, Operator, Scalar, SpaceError, dag, density,
    expectation, identity, ket, matrix, on, operator, partial_trace, reorder, scalar_value, swap, trace,
)


def test_ordinary_kets_assemble_a_space_once():
    g, ep, em = Ket(), Ket(), Ket()
    with pytest.raises(SpaceError, match="declare this basis ket"):
        dag(g)
    with pytest.raises(ValueError, match="twice"):
        HilbertSpace(g, g)
    G = HilbertSpace(g)
    with pytest.raises(SpaceError, match="already belongs"):
        HilbertSpace(ep, g)
    E = HilbertSpace(ep, em)
    assert G.basis == (g,)
    ey = (ep - em) / (1j * sqrt(2))
    assert type(ey) is type(ep) is Ket
    assert ey.space is E
    assert type(dag(ey)) is Bra
    assert_allclose(matrix(ep), [[1], [0]])
    assert_allclose(matrix(em), [[0], [1]])


def test_dirac_operator_stays_rectangular_until_given_an_enclosing_space():
    g, ep, em = Ket(), Ket(), Ket()
    G, E = HilbertSpace(g), HilbertSpace(ep, em)
    ey = (ep - em) / (1j * sqrt(2))
    d = ey @ dag(g)
    assert isinstance(d, Operator)
    assert d.source is G and d.target is E
    assert dag(d).source is E and dag(d).target is G
    assert_allclose(matrix(d), matrix(ey))
    assert (d @ g).space is E
    H = d + dag(d)
    with pytest.raises(SpaceError, match="direct sum"):
        matrix(H)
    assert_allclose(matrix(d @ d, space=G | E), np.zeros((3, 3)))
    O = G | E
    T = O.inclusion(1) @ d @ dag(O.inclusion(0))
    assert T.source == T.target == O
    assert_allclose(matrix(H, space=O), matrix(T + dag(T)))
    assert_allclose(matrix(T @ (O.inclusion(0) @ g)), matrix(O.inclusion(1) @ ey))
    assert_allclose(matrix(dag(T) @ (O.inclusion(1) @ ey)), matrix(O.inclusion(0) @ g))


def test_direct_sum_vectors_operators_and_duplicate_summands():
    s, t = Ket(), Ket()
    S = HilbertSpace(s, t)
    O = S | S
    assert_allclose(matrix(O.inclusion(0) @ s), [[1], [0], [0], [0]])
    assert_allclose(matrix(O.inclusion(1) @ s), [[0], [0], [1], [0]])
    v = s | t
    assert v.space == O
    assert_allclose(matrix(v), [[1], [0], [0], [1]])
    assert_allclose(matrix(dag(s) | dag(t)), matrix(dag(v)))
    assert scalar_value(dag(v) @ v) == 2
    z = s @ dag(s) - t @ dag(t)
    assert_allclose(matrix(O.inclusion(0) @ z @ dag(O.inclusion(0)) + O.inclusion(1) @ dag(O.inclusion(1))), np.diag([1, -1, 1, 1]))


def test_composite_children_and_sector_inclusion_have_distinct_types():
    A, B = HilbertSpace(Ket()), HilbertSpace(Ket(), Ket())
    sectors = A | B
    for composite in (A & B, sectors):
        assert composite.left is A and composite.right is B
    for index, child in enumerate((A, B)):
        include = sectors.inclusion(index)
        assert include.source is child and include.target is sectors
        assert_allclose(matrix(dag(include) @ include), np.eye(child.dim))
    for invalid in (True, -1, 2):
        with pytest.raises(ValueError, match="sector index"):
            sectors.inclusion(invalid)


def test_tensor_order_grouping_and_explicit_identities():
    a0, a1, b0, b1, c0, c1 = (Ket() for _ in range(6))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(c0, c1)
    x = a1 @ dag(a0) + a0 @ dag(a1)
    psi = a0 & b1
    assert_allclose(matrix(x @ psi), matrix(a1 & b1))
    with pytest.raises(SpaceError, match="intermediate"):
        on(x, B & A) @ psi
    same = identity(A & (B & C)) @ ((a0 & b1) & c0)
    assert same.space == (A & B) & C
    assert_allclose(matrix(same), matrix((a0 & b1) & c0))
    associate = reorder((A & B) & C, A & (B & C))
    grouped = associate @ (((a0 & b1) & c0) + 1j * ((a1 & b0) & c1))
    assert grouped.space == A & (B & C)
    assert_allclose(matrix(grouped), matrix((a0 & (b1 & c0)) + 1j * (a1 & (b0 & c1))))
    assert_allclose(matrix(on(x, A & B) @ psi), matrix(a1 & b1))
    exchange = swap(A, B)
    assert_allclose(matrix(exchange @ psi), matrix(b1 & a0))
    assert_allclose(matrix(dag(exchange) @ exchange), np.eye(4))


def test_tensor_reorder_moves_heterogeneous_factors_and_keeps_sums_whole():
    a0, a1, b0, b1, b2 = (Ket() for _ in range(5))
    A, B = HilbertSpace(a0, a1), HilbertSpace(b0, b1, b2)
    C = A | A
    c = C.inclusion(1) @ a1
    source, target = (A & B) & C, C & (A & B)
    psi = (a1 & b0) & c
    permute = reorder(source, target, order=(2, 0, 1))
    expected = c & (a1 & b0)
    assert permute.source is source and permute.target is target
    assert_allclose(matrix(permute @ psi), matrix(expected))
    assert_allclose(matrix(swap(A & B, C) @ psi), matrix(expected))
    with pytest.raises(SpaceError, match="factors"):
        reorder(source, target)
    other = HilbertSpace(Ket(), Ket())
    with pytest.raises(SpaceError, match="factors"):
        reorder(source, C & (other & B), order=(2, 0, 1))


def test_tensor_reorder_uses_explicit_positions_for_repeated_factors():
    a, b = Ket(), Ket()
    S = HilbertSpace(a, b)
    pair = S & S
    assert_allclose(matrix(reorder(pair, pair) @ (a & b)), matrix(a & b))
    assert_allclose(matrix(reorder(pair, pair, order=(1, 0)) @ (a & b)), matrix(b & a))
    with pytest.raises(ValueError, match="permutation"):
        reorder(pair, pair, order=(0, 0))


def test_remove_and_insert_a_fixed_ket_without_reordering():
    a0, a1, c0, c1 = (Ket() for _ in range(4))
    A, C = HilbertSpace(a0, a1), HilbertSpace(c0, c1)
    remove = on(dag(c1), A & C)
    assert isinstance(remove, Operator)
    assert remove.source == A & C and remove.target is A
    assert_allclose(matrix(remove), [[0, 1, 0, 0], [0, 0, 0, 1]])
    assert_allclose(matrix(remove @ (a1 & c1)), matrix(a1))
    assert_allclose(matrix(dag(remove) @ a0), matrix(a0 & c1))
    with pytest.raises(SpaceError):
        remove @ (c1 & a1)

    outer = a0 @ dag(c1)
    assert outer.source is C and outer.target is A
    assert_allclose(matrix(outer), [[0, 1], [0, 0]])
    assert_allclose(matrix(dag(a1) & dag(c1)), matrix(dag(a1 & c1)))


def test_equal_dimensions_and_scalar_objects_do_not_imply_compatibility():
    a, b = Ket(), Ket()
    A, B = HilbertSpace(a), HilbertSpace(b)
    with pytest.raises(SpaceError, match="addition"):
        a + b
    with pytest.raises(SpaceError, match="intermediate"):
        dag(a) @ b
    with pytest.raises(TypeError):
        identity(A) + 1
    overlap = dag(a) @ a
    assert isinstance(overlap, Scalar)
    assert scalar_value((1 + overlap) * dag(overlap)) == 2
    with pytest.raises(SpaceError, match="intermediate"):
        identity(A) @ (overlap * b)
    with pytest.raises(SpaceError, match="addition"):
        overlap + identity(A)
    with pytest.raises(TypeError):
        np.array([1, 2]) * identity(A)
    assert_allclose(matrix(np.float64(2) * identity(A)), [[2]])


def test_alternative_coordinates_only_used_for_explicit_inspection():
    ep, em = Ket(), Ket()
    E = HilbertSpace(ep, em)
    ex, ey = (ep + em) / sqrt(2), (ep - em) / (1j * sqrt(2))
    py = ey @ dag(ey)
    alternative = Basis(ex, ey)
    assert_allclose(matrix(py), [[0.5, -0.5], [-0.5, 0.5]])
    assert_allclose(matrix(py, source_basis=alternative, target_basis=alternative), np.diag([0, 1]), atol=1e-12)
    assert_allclose(matrix(py @ em), matrix(ey * (dag(ey) @ em)))
    with pytest.raises(ValueError, match="orthonormal"):
        matrix(py, target_basis=Basis(ep, ep))


def test_explicit_matrix_import_is_copied_and_dimension_checked():
    a, b, c = Ket(), Ket(), Ket()
    S, T = HilbertSpace(a, b), HilbertSpace(c)
    data = np.array([[2, 3]])
    op = operator(data, source=S, target=T)
    data[0, 1] = 4
    matrix(op)[0, 1] = 5
    assert_allclose(matrix(op @ b), [[3]])
    with pytest.raises(ValueError, match="shape"):
        operator(data, source=T, target=S)
    with pytest.raises(TypeError, match="numeric"):
        operator([["2", "3"]], source=S, target=T)


def test_density_construction_defers_trace_and_positivity_checks():
    a, b = Ket(), Ket()
    S = HilbertSpace(a, b)
    Pa, Pb = a @ dag(a), b @ dag(b)
    unnormalized = density(a + b)
    nonpositive = density(1.25 * Pa - 0.25 * Pb)
    assert isinstance(unnormalized, DensityOperator)
    assert unnormalized.space is S
    assert unnormalized._positive_by_construction is True
    assert nonpositive._positive_by_construction is False
    assert unnormalized in WeakSet([unnormalized])
    assert density(unnormalized) is unnormalized
    assert type(unnormalized @ nonpositive) is Operator
    assert trace(unnormalized) == pytest.approx(2)
    assert trace(nonpositive) == pytest.approx(1)
    with pytest.raises(ValueError, match="trace"):
        expectation(unnormalized, Pa)
    with pytest.raises(ValueError, match="positive"):
        expectation(nonpositive, Pa)
    other = HilbertSpace(Ket())
    with pytest.raises(SpaceError):
        density(a @ dag(other.basis[0]))

    psi = ket([1 / sqrt(2), 1j / sqrt(2)], space=S)
    Y = 1j * (b @ dag(a) - a @ dag(b))
    assert expectation(psi, Y) == pytest.approx(1)
    assert expectation(density(psi), Y) == pytest.approx(1)
    with pytest.raises(SpaceError):
        expectation(psi, identity(HilbertSpace(Ket(), Ket())))


def test_partial_trace_discards_group_or_nested_factor_without_flattening_space():
    a0, a1, b0, b1, c0, c1 = (Ket() for _ in range(6))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(c0, c1)
    psi = ((a0 & (b0 & c1)) + 1j * (a1 & (b1 & c1))) / sqrt(2)
    bell = ((a0 & b0) + 1j * (a1 & b1)) / sqrt(2)

    for state in (psi, density(psi)):
        marginal = partial_trace(state, over=B & C)
        assert isinstance(marginal, DensityOperator)
        assert marginal.space is A
        assert_allclose(matrix(marginal), np.eye(2) / 2, atol=1e-12)

        pair = partial_trace(state, over=(1, 1))
        assert pair.space == A & B
        assert_allclose(matrix(pair), matrix(density(bell)), atol=1e-12)


def test_partial_trace_requires_a_path_for_repeated_factors():
    a, b = Ket(), Ket()
    S = HilbertSpace(a, b)
    psi = a & b
    with pytest.raises(SpaceError):
        partial_trace(psi, over=S)
    assert_allclose(matrix(partial_trace(psi, over=(0,))), matrix(density(b)))
    assert_allclose(matrix(partial_trace(psi, over=(1,))), matrix(density(a)))
