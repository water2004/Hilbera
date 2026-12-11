from hilbera import joint as joint_state
from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import HilbertSpace, Ket, SpaceError, dag, identity, matrix


def test_local_identity_in_a_sum_is_the_sector_projector():
    g, ex, ey, s = Ket(), Ket(), Ket(), Ket()
    G, E, S = HilbertSpace(g), HilbertSpace(ex, ey), HilbertSpace(s)
    optical = G | E
    nv = optical | S
    Jg = nv.inclusion(G)
    Je = nv.inclusion(E)
    Pg = Jg @ dag(Jg)
    assert_allclose(matrix(Pg), np.diag([1, 0, 0, 0]))
    assert_allclose(matrix(identity(G) + identity(E), space=optical), np.eye(3))

    D = g @ dag(ey)
    assert (D @ ey).space is G
    drive = D + dag(D)
    H = 3 * identity(G) - 2 * identity(E) + drive + identity(S)
    expected = np.diag([3, -2, -2, 1]).astype(complex)
    expected[0, 2] = expected[2, 0] = 1
    assert_allclose(matrix(H, space=nv), expected)
    assert_allclose(matrix(D @ (Je @ ey)), matrix(Jg @ g))


def test_transition_with_joint_support_selects_sum_sectors_and_tensor_spectators():
    g, orbital, n0, n1, v, photon = (Ket() for _ in range(6))
    G, O, N, F = HilbertSpace(g), HilbertSpace(orbital), HilbertSpace(n0, n1), HilbertSpace(v, photon)
    E = O & G
    nv = G | E
    nuclear = (n0 + 1j * n1) / sqrt(2)
    D = g @ dag(joint_state(orbital, g))
    joint = (nv & N) & F
    initial = joint_state(joint_state(nv.inclusion(E) @ (joint_state(orbital, g)), nuclear), v)
    ground = joint_state(joint_state(nv.inclusion(G) @ g, nuclear), v)
    assert_allclose(matrix(D @ initial), matrix(ground))

    # The optical operator has unequal source/target tensor ranks before
    # placement. The joint term still acts on the optical and photon axes only.
    emitted = (D @ (photon @ dag(v))) @ initial
    assert emitted.space == joint
    assert_allclose(matrix(emitted), matrix(joint_state(joint_state(nv.inclusion(G) @ g, nuclear), photon)))
    assert_allclose(matrix(D @ (joint_state(joint_state(orbital, g), nuclear))), matrix(joint_state(g, nuclear)))

    local_interaction = identity(G) @ (n1 @ dag(n1))
    # G is physically shared by both configurations here: E is O&G.
    for sector, vector in ((G, g), (E, joint_state(orbital, g))):
        state = joint_state(nv.inclusion(sector) @ vector, n1)
        assert_allclose(matrix(local_interaction @ state), matrix(state))
    local_interaction = (nv.inclusion(G) @ dag(nv.inclusion(G))) @ (n1 @ dag(n1))
    expected = joint_state(nv.inclusion(G) @ g, n1)
    assert_allclose(matrix(local_interaction @ expected), matrix(expected))
    assert not np.any(matrix(local_interaction @ (joint_state(nv.inclusion(E) @ (joint_state(orbital, g)), n1))))

    # Distributing the same spectator leaves the physical space and its
    # canonical coordinates unchanged.
    resolved_sectors = (G & N) | (E & N)
    initial = resolved_sectors.inclusion(E & N) @ (joint_state(joint_state(orbital, g), nuclear))
    assert_allclose(matrix(D @ initial), matrix(resolved_sectors.inclusion(G & N) @ (joint_state(g, nuclear))))


def test_resolution_never_guesses_sector_identity_or_ket_embedding():
    a, b, c = Ket(), Ket(), Ket()
    A, B, C = HilbertSpace(a), HilbertSpace(b), HilbertSpace(c)
    D = a @ dag(b)
    with pytest.raises(SpaceError):
        (A | B) | A
    assert_allclose(matrix(identity(A), space=A | (C & A)), np.eye(2))
    with pytest.raises(SpaceError):
        (A | B) & (A | B)
    with pytest.raises(SpaceError):
        matrix(D, space=A | C)
    with pytest.raises(SpaceError):
        matrix(D + dag(D), space=A & B)
    with pytest.raises(SpaceError):
        a + b


def test_shared_ground_factor_and_explicit_sector_preserve_distinct_scopes():
    g, o, f = Ket(), Ket(), Ket()
    G, O, F = HilbertSpace(g), HilbertSpace(o), HilbertSpace(f)
    E = O & G
    nv = G | E
    Hg, He = 2 * identity(G), 3 * identity(E)
    assert_allclose(matrix(Hg + He), [[5]])
    assert_allclose(matrix(Hg + He, space=nv), np.diag([2, 5]))
    grounded = nv.inclusion(G) @ Hg @ dag(nv.inclusion(G))
    energy = (grounded + He) @ identity(nv)
    assert_allclose(matrix(energy, space=F & nv), np.diag([2, 3]))
    with pytest.raises(SpaceError):
        G & G


def test_transition_across_alternating_sum_and_tensor_sectors_keeps_nuclear_coherences():
    a, b, c, n0, n1 = (Ket() for _ in range(5))
    A, B, C, N = HilbertSpace(a), HilbertSpace(b), HilbertSpace(c), HilbertSpace(n0, n1)
    optical = A | B
    system = (optical & N) | (C & N)
    decay = c @ dag(a)
    expected = np.zeros((6, 6))
    expected[4:, :2] = np.eye(2)
    assert_allclose(matrix(decay, space=system), expected)
    nuclear = (n0 + 1j * n1) / sqrt(2)
    initial = system.inclusion(optical & N) @ (joint_state(optical.inclusion(A) @ a, nuclear))
    assert_allclose(matrix(decay @ initial), matrix(system.inclusion(C & N) @ (joint_state(c, nuclear))))


def test_rectangular_local_factors_keep_distinct_spectator_identity():
    a, b, k0, k1, r0, r1 = (Ket() for _ in range(6))
    A, B, K, R = HilbertSpace(a), HilbertSpace(b), HilbertSpace(k0, k1), HilbertSpace(r0, r1)
    transition = (joint_state(b, k1)) @ dag(joint_state(a, k0))
    source, target = (A & R) & K, (B & R) & K
    selected = identity(target) @ transition @ identity(source)
    assert selected.source == source and selected.target == target
    flip = np.array([[0, 0], [1, 0]])
    assert_allclose(matrix(selected), np.kron(flip, np.eye(2)))
    assert_allclose(matrix(selected @ (joint_state(joint_state(k0, r1), a))), matrix(joint_state(joint_state(r1, b), k1)))


@pytest.mark.parametrize("second_has_sectors", [False, True])
def test_explicit_rectangular_product_endpoints_fix_the_same_action_in_either_order(second_has_sectors):
    a, b, c0, c1, d, r, u, v, w = (Ket() for _ in range(9))
    A, B, C, D = HilbertSpace(a), HilbertSpace(b), HilbertSpace(c0, c1), HilbertSpace(d)
    R, U, V, W = (HilbertSpace(x) for x in (r, u, v, w))
    source = (A | R) & ((C | V) if second_has_sectors else C)
    target = (B | U) & ((D | W) if second_has_sectors else D)
    first = (2j * b) @ dag(a)
    second = d @ dag(c0 + 0.5j * c1)
    second_block = np.array([[1, -0.5j]])
    if second_has_sectors:
        second_block = np.pad(second_block, ((0, 1), (0, 1)))
    expected = np.kron(np.diag([2j, 0]), second_block)
    for product in (first @ second, second @ first):
        result = identity(target) @ product @ identity(source)
        assert result.source == source and result.target == target
        assert_allclose(matrix(result), expected)


def test_common_output_can_include_a_concrete_arms_direct_output_as_a_sector():
    from hilbera import operator

    sector, other = HilbertSpace(Ket()), HilbertSpace(Ket())
    total = sector | other
    row = operator([[2, 1j]], source=total, target=sector)
    assert (row @ identity(total)).target == sector
    hermitian = identity(total) @ (row + dag(row)) @ identity(total)
    assert hermitian.target == total
    assert_allclose(matrix(hermitian), [[4, 1j], [-1j, 0]])


def test_product_contracts_a_shared_local_range_and_domain_before_extending():
    from hilbera import operator

    a, d, b, c, e = (HilbertSpace(Ket()) for _ in range(5))
    nuclear = HilbertSpace(Ket(), Ket())
    row = operator([[2]], source=a, target=b) + operator([[3j]], source=d, target=b)
    column = operator([[1j]], source=b, target=c) + operator([[4]], source=b, target=e)
    product = column @ row
    sectors = (a | d) | (c | e)
    # b is the declared internal edge, even when absent or repeated in the ambient sum.
    for ambient in (sectors, sectors | b):
        reference = np.zeros((ambient.dim, ambient.dim), complex)
        offset = 2 if ambient == sectors else 3
        reference[offset:offset+2, :2] = np.array([[1j], [4]]) @ np.array([[2, 3j]])
        expected = np.kron(reference, np.eye(nuclear.dim))
        assert_allclose(matrix(product, space=nuclear & ambient), expected)
        assert_allclose(matrix(dag(product), space=nuclear & ambient), expected.conj().T)
    with pytest.raises(SpaceError):
        sectors | a
