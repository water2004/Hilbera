from hilbera import joint as joint_state
from math import sqrt
from weakref import WeakSet

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    Basis, Bra, DensityOperator, HilbertSpace, Ket, Operator, Scalar, SpaceError, dag, density,
    expectation, identity, ket, matrix, operator, partial_trace, scalar_value, trace,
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
    T = O.inclusion(E) @ d @ dag(O.inclusion(G))
    assert T.source == T.target == O
    assert_allclose(matrix(H, space=O), matrix(T + dag(T)))
    assert_allclose(matrix(T @ (O.inclusion(G) @ g)), matrix(O.inclusion(E) @ ey))
    assert_allclose(matrix(dag(T) @ (O.inclusion(E) @ ey)), matrix(O.inclusion(G) @ g))


def test_direct_sum_vectors_operators_and_distinct_summands():
    s, t, u, v = Ket(), Ket(), Ket(), Ket()
    S, T = HilbertSpace(s, t), HilbertSpace(u, v)
    O = S | T
    assert_allclose(matrix(O.inclusion(S) @ s), [[1], [0], [0], [0]])
    assert_allclose(matrix(O.inclusion(T) @ u), [[0], [0], [1], [0]])
    state = s | v
    assert state.space == O
    assert_allclose(matrix(state), [[1], [0], [0], [1]])
    assert_allclose(matrix(dag(s) | dag(v)), matrix(dag(state)))
    assert scalar_value(dag(state) @ state) == 2
    z = s @ dag(s) - t @ dag(t)
    assert_allclose(matrix(O.inclusion(S) @ z @ dag(O.inclusion(S)) + O.inclusion(T) @ dag(O.inclusion(T))), np.diag([1, -1, 1, 1]))
    with pytest.raises(SpaceError):
        S | S


def test_composite_parts_and_sector_inclusion_have_distinct_types():
    A, B = HilbertSpace(Ket()), HilbertSpace(Ket(), Ket())
    sectors = A | B
    for composite in (A & B, sectors):
        assert set(composite.parts) == {A, B}
        assert not hasattr(composite, "left") and not hasattr(composite, "right")
    for child in (A, B):
        include = sectors.inclusion(child)
        assert include.source == child and include.target == sectors
        assert_allclose(matrix(dag(include) @ include), np.eye(child.dim))
    for invalid in (True, -1, 2):
        with pytest.raises((TypeError, ValueError, SpaceError)):
            sectors.inclusion(invalid)


def test_tensor_order_grouping_and_explicit_identities():
    a0, a1, b0, b1, c0, c1 = (Ket() for _ in range(6))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(c0, c1)
    x = a1 @ dag(a0) + a0 @ dag(a1)
    psi = joint_state(a0, b1)
    assert_allclose(matrix(x @ psi), matrix(joint_state(a1, b1)))
    assert_allclose(matrix((x @ identity(B & A)) @ psi), matrix(joint_state(a1, b1)))
    same = identity(A & (B & C)) @ (joint_state(joint_state(a0, b1), c0))
    assert same.space == (A & B) & C
    assert_allclose(matrix(same), matrix(joint_state(joint_state(a0, b1), c0)))
    grouped = (joint_state(joint_state(a0, b1), c0)) + 1j * (joint_state(joint_state(a1, b0), c1))
    assert grouped.space == A & (B & C)
    assert_allclose(matrix(grouped), matrix((joint_state(a0, joint_state(b1, c0))) + 1j * (joint_state(a1, joint_state(b0, c1)))))
    assert_allclose(matrix(joint_state(b1, a0)), matrix(psi))


def test_tensor_permutations_keep_independent_sum_factors_whole():
    A, B, C, D = (HilbertSpace(*(Ket() for _ in range(n))) for n in (2, 3, 2, 1))
    sectors = C | D
    c = sectors.inclusion(C) @ C.basis[1]
    source, target = (A & B) & sectors, sectors & (B & A)
    assert source == target
    psi = joint_state(joint_state(A.basis[1], B.basis[0]), c)
    assert_allclose(matrix(psi), matrix(joint_state(c, joint_state(B.basis[0], A.basis[1]))))
    with pytest.raises(SpaceError):
        (A & B) & (A | D)


def test_repeated_physical_factor_requires_a_distinct_declaration():
    a, b = Ket(), Ket()
    S = HilbertSpace(a, b)
    with pytest.raises(SpaceError):
        S & S
    with pytest.raises(SpaceError):
        joint_state(a, b)
    T = HilbertSpace(Ket(), Ket())
    assert (joint_state(a, T.basis[1])).space == S & T


def test_remove_and_insert_a_fixed_ket_without_reordering():
    a0, a1, c0, c1 = (Ket() for _ in range(4))
    A, C = HilbertSpace(a0, a1), HilbertSpace(c0, c1)
    remove = dag(c1 @ identity(A))
    assert isinstance(remove, Operator)
    assert remove.source == A & C and remove.target is A
    assert_allclose(matrix(remove), [[0, 1, 0, 0], [0, 0, 0, 1]])
    assert_allclose(matrix(remove @ (joint_state(a1, c1))), matrix(a1))
    assert_allclose(matrix(dag(remove) @ a0), matrix(joint_state(a0, c1)))
    assert_allclose(matrix(remove @ (joint_state(c1, a1))), matrix(a1))

    outer = a0 @ dag(c1)
    assert outer.source is C and outer.target is A
    assert_allclose(matrix(outer), [[0, 1], [0, 0]])
    assert_allclose(matrix(joint_state(dag(a1), dag(c1))), matrix(dag(joint_state(a1, c1))))


def test_equal_dimensions_and_scalar_objects_do_not_imply_compatibility():
    a, b = Ket(), Ket()
    A, B = HilbertSpace(a), HilbertSpace(b)
    with pytest.raises(SpaceError, match="addition"):
        a + b
    with pytest.raises(SpaceError):
        dag(a) @ b
    with pytest.raises(TypeError):
        identity(A) + 1
    overlap = dag(a) @ a
    assert isinstance(overlap, Scalar)
    assert scalar_value((1 + overlap) * dag(overlap)) == 2
    with pytest.raises(SpaceError):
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


def test_partial_trace_discards_group_or_factor_by_physical_identity():
    a0, a1, b0, b1, c0, c1 = (Ket() for _ in range(6))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(c0, c1)
    psi = ((joint_state(a0, joint_state(b0, c1))) + 1j * (joint_state(a1, joint_state(b1, c1)))) / sqrt(2)
    bell = ((joint_state(a0, b0)) + 1j * (joint_state(a1, b1))) / sqrt(2)

    for state in (psi, density(psi)):
        marginal = partial_trace(state, over=B & C)
        assert isinstance(marginal, DensityOperator)
        assert marginal.space is A
        assert_allclose(matrix(marginal), np.eye(2) / 2, atol=1e-12)

        pair = partial_trace(state, over=C)
        assert pair.space == A & B
        assert_allclose(matrix(pair), matrix(density(bell)), atol=1e-12)


def test_partial_trace_uses_physical_identity_and_rejects_integer_paths():
    a, b, c, d = Ket(), Ket(), Ket(), Ket()
    S, T = HilbertSpace(a, b), HilbertSpace(c, d)
    psi = joint_state(a, d)
    assert_allclose(matrix(partial_trace(psi, over=S)), matrix(density(d)))
    assert_allclose(matrix(partial_trace(psi, over=T)), matrix(density(a)))
    for invalid in ((0,), (1,)):
        with pytest.raises((TypeError, ValueError, SpaceError)):
            partial_trace(psi, over=invalid)
