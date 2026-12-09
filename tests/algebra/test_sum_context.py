from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import HilbertSpace, Ket, SpaceError, dag, identity, matrix, on


def test_local_identity_in_a_sum_is_the_sector_projector():
    g, ex, ey, s = Ket(), Ket(), Ket(), Ket()
    G, E, S = HilbertSpace(g), HilbertSpace(ex, ey), HilbertSpace(s)
    optical = G | E
    nv = optical | S
    Jg = nv.inclusion(0) @ optical.inclusion(0)
    Je = nv.inclusion(0) @ optical.inclusion(1)
    Pg = on(identity(G), nv)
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
    D = g @ dag(orbital & g)
    joint = (nv & N) & F
    initial = ((nv.inclusion(1) @ (orbital & g)) & nuclear) & v
    ground = ((nv.inclusion(0) @ g) & nuclear) & v
    assert_allclose(matrix(D @ initial), matrix(ground))

    # The optical operator has unequal source/target tensor ranks before
    # placement. The joint term still acts on the optical and photon axes only.
    emitted = (D @ (photon @ dag(v))) @ initial
    assert emitted.space == joint
    assert_allclose(matrix(emitted), matrix(((nv.inclusion(0) @ g) & nuclear) & photon))
    assert_allclose(matrix(D @ ((orbital & g) & nuclear)), matrix(g & nuclear))

    local_interaction = identity(G) @ (n1 @ dag(n1))
    with pytest.raises(SpaceError, match="ambiguous"):
        local_interaction @ ((nv.inclusion(0) @ g) & n1)
    local_interaction = (nv.inclusion(0) @ dag(nv.inclusion(0))) @ (n1 @ dag(n1))
    expected = (nv.inclusion(0) @ g) & n1
    assert_allclose(matrix(local_interaction @ expected), matrix(expected))
    assert not np.any(matrix(local_interaction @ ((nv.inclusion(1) @ (orbital & g)) & n1)))

    # Here the spectator is declared inside both sectors rather than outside
    # the sum. The transition preserves that same ordered nuclear space.
    resolved_sectors = (G & N) | (E & N)
    initial = resolved_sectors.inclusion(1) @ ((orbital & g) & nuclear)
    assert_allclose(matrix(D @ initial), matrix(resolved_sectors.inclusion(0) @ (g & nuclear)))


def test_resolution_never_guesses_sector_identity_order_or_ket_embedding():
    a, b, c = Ket(), Ket(), Ket()
    A, B, C = HilbertSpace(a), HilbertSpace(b), HilbertSpace(c)
    D = a @ dag(b)
    with pytest.raises(SpaceError, match="ambiguous"):
        on(D, (A | B) | A)
    with pytest.raises(SpaceError, match="ambiguous"):
        on(identity(A), A | (C & A))
    with pytest.raises(SpaceError, match="ambiguous"):
        on(D, (A | B) & (A | B))
    with pytest.raises(SpaceError):
        on(D, A | C)  # Equal dimension does not make C the input sector.
    with pytest.raises(SpaceError):
        on(on(D, B & C), C & (A | B))
    with pytest.raises(SpaceError):
        matrix(D + dag(D), space=A & B)  # Sibling tensor factors are not sectors.
    with pytest.raises(SpaceError):
        a + b


def test_nested_ground_occurrence_requires_a_sector_and_preserves_bound_scope():
    g, o, f = Ket(), Ket(), Ket()
    G, O, F = HilbertSpace(g), HilbertSpace(o), HilbertSpace(f)
    E = O & G
    nv = G | E
    Hg, He = 2 * identity(G), 3 * identity(E)
    with pytest.raises(SpaceError, match="supply"):
        matrix(Hg + He)
    with pytest.raises(SpaceError, match="ambiguous"):
        matrix(Hg + He, space=nv)
    grounded = nv.inclusion(0) @ Hg @ dag(nv.inclusion(0))
    energy = on(grounded + He, nv)
    assert_allclose(matrix(energy, space=F & nv), np.diag([2, 3]))
    repeated = G & G
    with pytest.raises(SpaceError, match="ambiguous"):
        on(Hg, repeated)
    assert_allclose(matrix(on(Hg, repeated, axes=(1,))), [[2]])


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
    initial = system.inclusion(0) @ ((optical.inclusion(0) @ a) & nuclear)
    assert_allclose(matrix(decay @ initial), matrix(system.inclusion(1) @ (c & nuclear)))


def test_rectangular_subtree_and_noncontiguous_occurrence_can_have_the_same_output():
    a, b, k0, k1 = (Ket() for _ in range(4))
    A, B, K = HilbertSpace(a), HilbertSpace(b), HilbertSpace(k0, k1)
    transition = (b & k1) @ dag(a & k0)
    source, target = (A & K) & K, (B & K) & K

    with pytest.raises(SpaceError, match="ambiguous"):
        on(transition, source)
    with pytest.raises(SpaceError, match="ambiguous"):
        on(transition, source, target=target)
    flip = np.array([[0, 0], [1, 0]])
    for axes, reference in (((0, 1), np.kron(flip, np.eye(2))), ((0, 2), np.kron(np.eye(2), flip))):
        selected = on(transition, source, target=target, axes=axes)
        assert selected.source == source and selected.target == target
        assert_allclose(matrix(selected), reference)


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
        result = on(product, source, target=target)
        assert result.source == source and result.target == target
        assert_allclose(matrix(result), expected)


def test_common_output_can_include_a_concrete_arms_direct_output_as_a_sector():
    from hilbera import operator

    sector, other = HilbertSpace(Ket()), HilbertSpace(Ket())
    total = sector | other
    row = operator([[2, 1j]], source=total, target=sector)
    assert on(row, total).target == sector
    hermitian = on(row + dag(row), total)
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
    for ambient in (sectors, (sectors | b) | b):
        reference = np.zeros((ambient.dim, ambient.dim), complex)
        reference[2:4, :2] = np.array([[1j], [4]]) @ np.array([[2, 3j]])
        expected = np.kron(np.eye(nuclear.dim), reference)
        assert_allclose(matrix(product, space=nuclear & ambient), expected)
        assert_allclose(matrix(dag(product), space=nuclear & ambient), expected.conj().T)
    with pytest.raises(SpaceError, match="ambiguous"):
        matrix(product, space=sectors | a)
