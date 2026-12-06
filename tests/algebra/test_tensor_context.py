from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    Instrument, HilbertSpace, Ket, SpaceError, dag, density, expectation, harmonic, identity,
    instrument_map, kraus_map, matrix, measurement_outcomes, on, reorder,
)
from hilbera.maps import OperatorSpace


def test_deferred_sum_and_product_preserve_the_order_supplied_by_the_state():
    a0, a1, b0, b1 = (Ket() for _ in range(4))
    A, B = HilbertSpace(a0, a1), HilbertSpace(b0, b1)
    X = a0 @ dag(a1) + a1 @ dag(a0)
    P = b1 @ dag(b1)
    H = harmonic(2) * (X + P) + dag(X @ P) ** 2
    with pytest.raises(SpaceError, match="tensor space"):
        matrix(H, time=0.3)
    Xab, Pab = X & identity(B), identity(A) & P
    explicit = harmonic(2) * (Xab + Pab) + Pab
    assert_allclose(matrix(H, space=A & B, time=0.3), matrix(explicit, time=0.3))
    assert_allclose(matrix(X @ P, space=B & A), matrix(P & X))

    psi = ((a0 & b0) + (a1 & b1)) / sqrt(2)
    assert expectation(psi, P) == pytest.approx(0.5)
    assert expectation(density(psi), P) == pytest.approx(0.5)
    assert_allclose(matrix(P @ density(psi) @ P), matrix(0.5 * density(a1 & b1)))


def test_noncontiguous_placement_and_ambiguous_or_absent_factors():
    a0, a1, b0, c0, c1 = (Ket() for _ in range(5))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0), HilbertSpace(c0, c1)
    op = (a1 @ dag(a0)) & (c0 @ dag(c1))
    psi = (a0 & b0) & c1
    assert_allclose(matrix(op @ psi), matrix((a1 & b0) & c0))
    assert on(op, psi.space).source == psi.space
    with pytest.raises(SpaceError, match="ambiguous"):
        (a1 @ dag(a0)) @ (a0 & a1)
    with pytest.raises(SpaceError, match="intermediate"):
        op @ (c1 & a0)
    O = A | C
    with pytest.raises(SpaceError, match="intermediate"):
        identity(A) @ (O.left @ a0)
    with pytest.raises(TypeError, match="not a state"):
        on(a0, A & B)
    assert_allclose(matrix(reorder(A & C, C & A, order=(1, 0)) @ (a0 & c1)), matrix(c1 & a0))


def test_destructive_local_measurement_leaves_other_tensor_factors_untouched():
    a0, a1, f0, f1, c0 = (Ket() for _ in range(5))
    A, F, C = HilbertSpace(a0, a1), HilbertSpace(f0, f1), HilbertSpace(c0)
    read = Instrument({0: (dag(f0),), 1: (dag(f1),)})
    psi = (((a0 & f0) & c0) + ((a1 & f1) & c0)) / sqrt(2)
    for state in (psi, density(psi)):
        out = measurement_outcomes(state, read)
        assert out[1].probability == pytest.approx(0.5)
        assert out[1].state.space == A & C
        expected = a1 & c0 if state is psi else density(a1 & c0)
        assert_allclose(matrix(out[1].state), matrix(expected))
    assert measurement_outcomes(f0, read)[0].state is None  # no surviving degrees of freedom
    weighted = instrument_map(read, 1, source=OperatorSpace(psi.space)) @ density(psi)
    assert_allclose(matrix(weighted), matrix(0.5 * density(a1 & c0)))


def test_linear_superoperator_lift_preserves_joint_coherences_without_completing_blocks():
    a0, a1, b0, b1, c0, c1 = (Ket() for _ in range(6))
    A, B, C = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(c0, c1)
    L = ((a0 @ dag(a0)) & identity(C)) + ((a1 @ dag(a1)) & (c0 @ dag(c1)))
    psi = (((a0 & b0) & c0) + ((a1 & b1) & c1)) / sqrt(2)
    local = kraus_map((L,)) @ density(psi)
    known = on(L, psi.space)
    assert_allclose(matrix(local), matrix(known @ density(psi) @ dag(known)))

    d0 = Ket()
    D = HilbertSpace(d0)
    K = d0 @ dag(b1)
    rect = kraus_map((K,)) @ density(psi)
    assert rect.source == (A & D) & C
    assert_allclose(matrix(rect), matrix(0.5 * density((a1 & d0) & c1)))

    excited = A | C
    restricted = kraus_map((identity(excited),), source=OperatorSpace(excited, blocks=(A, C)))
    with pytest.raises(SpaceError, match="block-restricted"):
        restricted @ density((excited.left @ a0) & b0)
