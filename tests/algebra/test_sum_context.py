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
    Jg = nv.left @ optical.left
    Je = nv.left @ optical.right
    Pg = on(identity(G), nv)
    assert_allclose(matrix(Pg), np.diag([1, 0, 0, 0]))
    assert_allclose(matrix(identity(G) | identity(E)), np.eye(3))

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
    initial = ((nv.right @ (orbital & g)) & nuclear) & v
    ground = ((nv.left @ g) & nuclear) & v
    assert_allclose(matrix(D @ initial), matrix(ground))

    # The optical operator has unequal source/target tensor ranks before
    # placement. The joint term still acts on the optical and photon axes only.
    emitted = (D & (photon @ dag(v))) @ initial
    assert emitted.space == joint
    assert_allclose(matrix(emitted), matrix(((nv.left @ g) & nuclear) & photon))
    assert_allclose(matrix(D @ ((orbital & g) & nuclear)), matrix(g & nuclear))

    local_interaction = identity(G) & (n1 @ dag(n1))
    with pytest.raises(SpaceError, match="ambiguous"):
        local_interaction @ ((nv.left @ g) & n1)
    local_interaction = (nv.left @ dag(nv.left)) & (n1 @ dag(n1))
    expected = (nv.left @ g) & n1
    assert_allclose(matrix(local_interaction @ expected), matrix(expected))
    assert not np.any(matrix(local_interaction @ ((nv.right @ (orbital & g)) & n1)))

    # Here the spectator is declared inside both sectors rather than outside
    # the sum. The transition preserves that same ordered nuclear space.
    resolved_sectors = (G & N) | (E & N)
    initial = resolved_sectors.right @ ((orbital & g) & nuclear)
    assert_allclose(matrix(D @ initial), matrix(resolved_sectors.left @ (g & nuclear)))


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
        on(D & identity(C), C & (A | B))
    with pytest.raises(SpaceError):
        matrix(D + dag(D), space=A & B)  # Sibling tensor factors are not sectors.
    with pytest.raises(SpaceError):
        a + b
