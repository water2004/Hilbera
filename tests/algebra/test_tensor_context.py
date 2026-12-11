from hilbera import joint as joint_state
from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    Instrument, HilbertSpace, Ket, SpaceError, dag, density, expectation, harmonic, identity,
    instrument_map, kraus_map, matrix, measurement_outcomes, scalar_value,
)
from hilbera.algebra.placement import place


def test_deferred_sum_and_product_use_the_same_physical_space_for_all_orders():
    a0, a1, b0, b1 = (Ket() for _ in range(4))
    A, B = HilbertSpace(a0, a1), HilbertSpace(b0, b1)
    X = a0 @ dag(a1) + a1 @ dag(a0)
    P = b1 @ dag(b1)
    H = harmonic(2) * (X + P) + dag(X @ P) ** 2
    with pytest.raises(SpaceError, match="tensor space"):
        matrix(H, time=0.3)
    Xab = np.kron(matrix(X), np.eye(2))
    Pab = np.kron(np.eye(2), matrix(P))
    explicit = np.exp(0.6j) * (Xab + Pab) + Pab
    assert_allclose(matrix(H, space=A & B, time=0.3), explicit)
    assert_allclose(matrix(X @ P, space=B & A), np.kron(matrix(X), matrix(P)))

    psi = ((joint_state(a0, b0)) + (joint_state(a1, b1))) / sqrt(2)
    assert expectation(psi, P) == pytest.approx(0.5)
    assert expectation(density(psi), P) == pytest.approx(0.5)
    assert_allclose(matrix(P @ density(psi) @ P), matrix(0.5 * density(joint_state(a1, b1))))


def test_local_composite_support_is_resolved_by_identity():
    a0, a1, b0, c0, c1 = (Ket() for _ in range(5))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0), HilbertSpace(c0, c1)
    op = ((a1 @ dag(a0)) @ (c0 @ dag(c1))) @ identity(A & C)
    psi = joint_state(joint_state(a0, b0), c1)
    assert_allclose(matrix(op @ psi), matrix(joint_state(joint_state(a1, b0), c0)))
    assert (op @ identity(psi.space)).source == psi.space
    with pytest.raises(SpaceError):
        (a1 @ dag(a0)) @ (joint_state(a0, a1))
    assert_allclose(matrix(op @ (joint_state(c1, a0))), matrix(joint_state(a1, c0)))
    O = A | C
    assert_allclose(matrix(identity(A) @ (O.inclusion(A) @ a0)), matrix(O.inclusion(A) @ a0))
    assert_allclose(matrix(a0 @ b0), matrix(joint_state(a0, b0)))
    assert_allclose(matrix(joint_state(a0, c1)), matrix(joint_state(c1, a0)))


def test_destructive_local_measurement_leaves_other_tensor_factors_untouched():
    a0, a1, f0, f1, c0 = (Ket() for _ in range(5))
    A, F, C = HilbertSpace(a0, a1), HilbertSpace(f0, f1), HilbertSpace(c0)
    read = Instrument({0: dag(f0), 1: dag(f1)})
    psi = ((joint_state(joint_state(a0, f0), c0)) + (joint_state(joint_state(a1, f1), c0))) / sqrt(2)
    for state in (psi, density(psi)):
        out = measurement_outcomes(state, read)
        assert out[1].probability == pytest.approx(0.5)
        assert out[1].state.space == A & C
        expected = joint_state(a1, c0) if state is psi else density(joint_state(a1, c0))
        assert_allclose(matrix(out[1].state), matrix(expected))
    assert scalar_value(measurement_outcomes(f0, read)[0].state) == 1
    weighted = instrument_map(read, 1, source=psi.space) @ density(psi)
    assert_allclose(matrix(weighted), matrix(0.5 * density(joint_state(a1, c0))))


def test_linear_superoperator_lift_and_explicit_projection_preserve_declared_action():
    a0, a1, b0, b1, c0, c1 = (Ket() for _ in range(6))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(c0, c1)
    L = (a0 @ dag(a0) + (a1 @ dag(a1)) @ (c0 @ dag(c1))) @ identity(A & C)
    psi = ((joint_state(joint_state(a0, b0), c0)) + (joint_state(joint_state(a1, b1), c1))) / sqrt(2)
    local = kraus_map((L,)) @ density(psi)
    known = L @ identity(psi.space)
    assert_allclose(matrix(local), matrix(known @ density(psi) @ dag(known)))

    d0 = Ket()
    D = HilbertSpace(d0)
    K = d0 @ dag(b1)
    rect = kraus_map((K,)) @ density(psi)
    assert rect.source == (A & D) & C
    assert_allclose(matrix(rect), matrix(0.5 * density(joint_state(joint_state(a1, d0), c1))))

    excited = A | C
    included_a, included_c = excited.inclusion(A), excited.inclusion(C)
    projectors = (included_a @ dag(included_a), included_c @ dag(included_c))
    projection = kraus_map(projectors, source=excited)
    aa, cc = included_a @ a0, included_c @ c0
    before = density((joint_state(aa, b0)) + (joint_state(cc, b1)))
    after = projection @ before
    assert after.source == after.target == excited & B
    assert_allclose(matrix(after), matrix(density(joint_state(aa, b0)) + density(joint_state(cc, b1))))


def test_operator_algebra_uses_the_declared_sum_or_product():
    a, ax, b, bx = (Ket() for _ in range(4))
    A, B = HilbertSpace(a, ax), HilbertSpace(b, bx)
    x, y = a @ dag(ax), bx @ dag(b)
    xmat, ymat = np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]])
    identity2, zeros2 = np.eye(2), np.zeros((2, 2))
    total, interaction = x + y, x @ y
    assert_allclose(matrix(total, space=A & B), np.kron(xmat, identity2) + np.kron(identity2, ymat))
    assert_allclose(matrix(total, space=A | B), np.block([[xmat, zeros2], [zeros2, ymat]]))
    assert_allclose(matrix(interaction, space=A & B), np.kron(xmat, ymat))
    assert_allclose(matrix(interaction, space=A | B), np.zeros((4, 4)))
    assert_allclose(matrix(x @ dag(x) - dag(x) @ x), np.diag([1, -1]))
    assert_allclose(matrix(x**0, space=A | B), np.diag([1, 1, 0, 0]))
    assert_allclose(matrix((x @ identity(A | B))**0), np.eye(4))
    with pytest.raises(TypeError):
        x & y
    with pytest.raises(TypeError):
        x | y
    with pytest.raises(TypeError):
        a & x


def test_density_supplies_both_intermediate_endpoints_of_rectangular_sandwich():
    a, b, c, d, f0, f1 = (Ket() for _ in range(6))
    source, target, record = HilbertSpace(a, b, c), HilbertSpace(d), HilbertSpace(f0, f1)
    k = d @ dag(a + 1j*b)
    psi = (joint_state(a, f0)) + (joint_state(b, f1))
    rho = density(psi)
    joint_k = np.kron([[1, -1j, 0]], np.eye(2))
    reference = joint_k @ matrix(rho)
    k = k @ identity(source)
    left, right = k @ rho, rho @ dag(k)
    assert (left.source, left.target) == (source & record, target & record)
    assert_allclose(matrix(left), reference)
    assert_allclose(matrix(k @ rho @ dag(k)), reference @ joint_k.conj().T)
    assert_allclose(matrix(dag(left)), reference.conj().T)
    assert_allclose(matrix(right), reference.conj().T)
    assert_allclose(matrix(left @ dag(k)), reference @ joint_k.conj().T)


def test_shared_rectangular_subexpression_binds_once():
    a, b, c, d = (Ket() for _ in range(4))
    A, B, C, D = (HilbertSpace(v) for v in (a, b, c, d))
    expression = (b @ dag(a)) @ (d @ dag(c))
    for _ in range(25):
        expression = expression + expression
    node = place(expression._expression, A & C, target=B & D)
    for _ in range(25):
        assert node.args[0] is node.args[1]
        node = node.args[0]


def test_joint_scope_is_checked_against_every_operand_independent_of_grouping():
    from hilbera import at_time

    a, b, c = (HilbertSpace(Ket(), Ket()) for _ in range(3))
    joint = (a & b) & c
    x = a.basis[0] @ dag(a.basis[1])
    y = b.basis[1] @ dag(b.basis[0])
    z = (c.basis[1] @ dag(c.basis[1])) @ identity(joint)
    small = x + y
    with pytest.raises(SpaceError, match="supply"):
        matrix(small)
    expected = (np.kron(np.array([[0, 1], [0, 0]]), np.eye(4))
                + np.kron(np.eye(2), np.kron([[0, 0], [1, 0]], np.eye(2)))
                + np.kron(np.eye(4), np.diag([0, 1])))
    for combination in (small + z, x + (y + z)):
        timed = harmonic(2.5) * combination
        assert_allclose(matrix(at_time(timed, 0.2)), np.exp(0.5j) * expected)
        assert_allclose(matrix(dag(combination) ** 2), expected.conj().T @ expected.conj().T)
    with pytest.raises(SpaceError, match="supply"):
        matrix(small)


def test_adjacent_local_maps_compose_even_across_open_product_parentheses():
    from hilbera import operator

    a, b, c, p, q, r, s, u, v = (HilbertSpace(Ket()) for _ in range(9))
    a_to_b = operator([[2j]], source=a, target=b)
    b_to_c = operator([[-2]], source=b, target=c)
    p_to_q = operator([[1j]], source=p, target=q)
    source, target = (a | r) & (p | u), (c | s) & (q | v)
    # The local intermediate b is known. No ambient b-sector has been declared.
    reference = np.diag([4., 0, 0, 0])
    for product in ((b_to_c @ a_to_b) @ p_to_q, b_to_c @ (a_to_b @ p_to_q),
                    b_to_c @ dag(dag(p_to_q) @ dag(a_to_b)),
                    b_to_c @ (1j * (a_to_b @ p_to_q)) / 1j):
        assert_allclose(matrix(identity(target) @ product @ identity(source)), reference)
        assert_allclose(matrix(identity(source) @ dag(product) @ identity(target)), reference.conj().T)
