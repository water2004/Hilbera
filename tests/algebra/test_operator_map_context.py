from math import sqrt

import pytest
from numpy.testing import assert_allclose

from hilbera import (
    HilbertSpace, Instrument, Ket, Operator, OperatorSpace, SpaceError,
    dag, density, identity, identity_map, instrument_map, kraus_map, matrix, operator, operator_map, scalar_value, solve, trace,
)
from hilbera.numerics import map_execution


def test_destructive_map_composes_on_surviving_space_in_either_tensor_order(monkeypatch):
    a0, a1, f0, f1, c0, d0 = (Ket() for _ in range(6))
    HilbertSpace(a0, a1)
    HilbertSpace(f0, f1)
    HilbertSpace(c0)
    HilbertSpace(d0)
    click = instrument_map(Instrument({0: [dag(f0)], 1: [dag(f1)]}), 1)
    finish = kraus_map([a0 @ dag(a1)])
    replace = kraus_map([d0 @ dag(c0)])
    chain = replace @ (finish @ click)
    regrouped = (replace @ finish) @ click

    def unexpected_matrix(*args):
        pytest.fail("preparing or applying Kraus expressions materialized a superoperator")

    monkeypatch.setattr(map_execution, "coordinates", unexpected_matrix)

    for psi, surviving, expected in (
        (((a0 & f0) & c0) + 2j * ((a1 & f1) & c0), a1 & c0, a0 & d0),
        (((c0 & f0) & a0) + 2j * ((c0 & f1) & a1), c0 & a1, d0 & a0),
    ):
        weighted = click @ density(psi)
        assert type(weighted) is Operator
        assert weighted.source == surviving.space
        assert_allclose(matrix(weighted), matrix(4 * density(surviving)))

        for expr in (chain, regrouped):
            result = expr @ density(psi)
            assert result.source == result.target == expected.space
            assert_allclose(matrix(result), matrix(4 * density(expected)))


def test_destructive_map_requires_matching_identity_and_can_end_in_unit():
    a0, f0, f1 = Ket(), Ket(), Ket()
    HilbertSpace(a0)
    HilbertSpace(f0, f1)
    click = instrument_map(Instrument({1: [dag(f1)]}), 1)
    assert scalar_value(click @ density(f1)) == 1
    with pytest.raises(SpaceError):
        click @ density((a0 & f0) & f1)
    with pytest.raises(SpaceError):
        click @ density(a0)


def test_discarding_outcome_terms_does_not_create_coherence_or_normalize():
    a0, a1, f0, f1 = (Ket() for _ in range(4))
    a, f = HilbertSpace(a0, a1), HilbertSpace(f0, f1)
    click = instrument_map(Instrument({1: [dag(f0), dag(f1)]}), 1)
    plus = (a0 + a1) / sqrt(2)
    x = density(2 * (a0 & f0) + 3j * (plus & f1))
    expected = 4 * density(a0) + 9 * density(plus)
    assert_allclose(matrix(click @ x), matrix(expected))
    assert trace(click @ x) == pytest.approx(13)

    joint = a & f
    entries = [[0, 3, 1j, 0], [2, 0, 0, 5], [0, 0, 0, -4], [1, 0, 1, 0]]
    arbitrary = operator(entries, source=joint, target=joint)
    assert_allclose(matrix((click + click - click) @ arbitrary), [[0, 5 + 1j], [0, 0]])


def test_deferred_sum_uses_context_and_requires_matching_output_spaces():
    a0, b0 = Ket(), Ket()
    a, b = HilbertSpace(a0), HilbertSpace(b0)
    f, g = kraus_map([2 * identity(a)]), kraus_map([3 * identity(b)])
    expr = g @ (f + g)
    with pytest.raises(SpaceError, match="joint source layout"):
        _ = expr.source_layout
    for joint in (a & b, b & a):
        assert trace(expr @ identity(joint)) == 9 * (4 + 9)

    remove_a = kraus_map([dag(a0)])
    remove_b = kraus_map([dag(b0)])
    with pytest.raises(SpaceError, match="addition requires matching target"):
        (remove_a + remove_b) @ density(a0 & b0)


def test_kraus_and_instrument_resolve_cross_sector_terms_in_declared_sum():
    a0, b0, b1 = Ket(), Ket(), Ket()
    a, b = HilbertSpace(a0), HilbertSpace(b0, b1)
    joint = a | b
    transition = b1 @ dag(a0)
    projector = b0 @ dag(b0)
    instrument = Instrument({"jump": [transition], "stay": [projector]})
    assert instrument.source is None
    state = density((joint.inclusion(a) @ a0) + 2j * (joint.inclusion(b) @ b0))
    jump = instrument_map(instrument, "jump")
    stay = instrument_map(instrument, "stay")
    mixed = kraus_map([transition, projector])
    assert_allclose(matrix(jump @ state), matrix(density(joint.inclusion(b) @ b1)))
    assert_allclose(matrix(mixed @ state), matrix((jump + stay) @ state))

    layout = OperatorSpace(joint, blocks=(a, b))
    compiled = instrument_map(instrument, "jump", source=layout, target=layout)
    assert compiled.source_layout is compiled.target_layout is layout
    assert_allclose(matrix(compiled @ layout.decode([1, 4, 0, 0, 0])), matrix(jump @ state))


def test_solve_resolves_the_joint_rhs_instead_of_using_the_local_default():
    a0, a1, f0, f1 = (Ket() for _ in range(4))
    a, f = HilbertSpace(a0, a1), HilbertSpace(f0, f1)
    residual = kraus_map([2 * identity(a)]) - identity_map()
    assert residual.source is a
    weighted = 3j * density((a0 & f0) + (a1 & f1))
    result = solve(residual, weighted)
    assert result.source == result.target == a & f
    assert_allclose(matrix(result), matrix(weighted) / 3)
    rhs = 2 * identity(a) + identity(f)
    assert_allclose(matrix(solve(residual, rhs, space=a & f)), matrix(rhs, space=a & f) / 3)


def test_solve_with_a_bound_rectangular_kraus_map_recovers_the_input_factor():
    a0, a1, b0, b1, f0, f1 = (Ket() for _ in range(6))
    a, b, f = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(f0, f1)
    change = b1 @ dag(a0) + 1j * (b0 @ dag(a1))
    channel = kraus_map(change, source=a)
    rho = density((f0 & a0) + 2j * (f1 & a1))
    rhs = channel @ rho
    assert rhs.source == f & b
    recovered = solve(channel, rhs)
    assert recovered.source == f & a
    assert_allclose(matrix(recovered), matrix(rho))


def test_bound_local_maps_can_compose_after_receiving_a_joint_context():
    a0, a1, b0, b1 = (Ket() for _ in range(4))
    a, b = HilbertSpace(a0, a1), HilbertSpace(b0, b1)
    za = a0 @ dag(a0) - a1 @ dag(a1)
    xb = b1 @ dag(b0) + b0 @ dag(b1)
    flip, phase = kraus_map(xb, source=b), kraus_map(za, source=a)
    chain = flip @ phase
    psi = (a0 & b0) + 2j * (a1 & b1)
    expected = (a0 & b1) - 2j * (a1 & b0)
    assert_allclose(matrix(chain @ density(psi)), matrix(density(expected)))
    summed = (flip + phase) @ density(psi)
    assert_allclose(matrix(summed), matrix(density(za @ psi) + density(xb @ psi)))


def test_destructive_solve_infers_missing_unit_dimension_factor_by_identity():
    a0, a1, f0 = Ket(), Ket(), Ket()
    a, f = HilbertSpace(a0, a1), HilbertSpace(f0)
    discard = kraus_map([dag(f0)])
    rhs = 2 * density(a1)
    inferred = solve(discard, rhs)
    restored = solve(discard, rhs, space=f & a)
    assert_allclose(matrix(inferred), matrix(restored))
    assert restored.source == f & a
    assert_allclose(matrix(restored), matrix(2 * density(f0 & a1)))


def test_block_layouts_are_propagated_but_not_inferred_from_values():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    joint = a | b
    full, blocked = OperatorSpace(joint), OperatorSpace(joint, blocks=(a, b))
    f = kraus_map([identity(joint)])
    x = blocked.decode([2, -3j])
    chain = f @ identity_map(blocked)
    assert chain.source_layout is blocked
    assert chain.target_layout == full
    assert_allclose(matrix(chain @ x), matrix(x))
    keep_layout = identity_map(blocked) @ identity_map()
    assert keep_layout.source_layout is keep_layout.target_layout is blocked
    assert_allclose(matrix(solve(keep_layout, x)), matrix(x))
    with pytest.raises(ValueError, match="off-block"):
        chain @ operator([[2, 1], [0, 3]], source=joint, target=joint)
    with pytest.raises(SpaceError, match="intermediate"):
        (identity_map(blocked) @ f) @ x
    with pytest.raises(SpaceError, match="intermediate"):
        _ = (identity_map(blocked) @ f).target_layout


def test_rectangular_map_resolves_labeled_nonadjacent_factors():
    import numpy as np

    a, k, b, r = (HilbertSpace(Ket(), Ket()) for _ in range(4))
    local_in, local_out = a & k, b & k
    joint, output = (a & r) & k, (b & r) & k
    rng = np.random.default_rng(721)
    coefficients = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    channel = operator_map(coefficients, source=OperatorSpace(local_in), target=OperatorSpace(local_out))
    x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    # Canonical input order is a,k,r; output is k,b,r. The local output's
    # canonical k,b ordering is likewise the order in the coordinate map.
    expected = np.empty_like(x)
    permutation = np.arange(8).reshape(4, 2)
    for p in permutation.T:
        for q in permutation.T:
            block = x[np.ix_(p, q)]
            expected[np.ix_(p, q)] = (coefficients @ block.ravel(order="F")).reshape(4, 4, order="F")
    actual = channel @ operator(x, source=joint, target=joint)
    assert actual.source == actual.target == output
    assert_allclose(matrix(actual), expected)


def test_destructive_kraus_arms_preserve_spectator_coherences():
    import numpy as np

    a, b, c = (HilbertSpace(Ket(), Ket()) for _ in range(3))
    joint = (a & b) & c
    zero, one = (dag(v) for v in a.basis)
    x = np.arange(64).reshape(8, 8) + 2j * np.eye(8)
    rho = operator(x, source=joint, target=joint)
    expected = x[:4, :4] + x[4:, 4:]
    for group in ((zero, one), (one, zero)):
        result = kraus_map(group) @ rho
        assert result.source == result.target == b & c
        assert_allclose(matrix(result), expected)
    read = Instrument({0: zero, 1: one})
    assert_allclose(matrix(instrument_map(read, 0) @ rho), x[:4, :4])
    right_zero, right_one = (dag(v) for v in c.basis)
    for readout in (kraus_map(right_zero), instrument_map(Instrument({0: right_zero, 1: right_one}), 0)):
        result = readout @ rho
        assert result.source == result.target == a & b
        assert_allclose(matrix(result), x[::2, ::2])


def test_coordinate_map_between_sectors_preserves_all_spectator_blocks():
    import numpy as np

    a, b, s, t = (HilbertSpace(Ket(), Ket()) for _ in range(4))
    joint = (s & a) | (s & b)
    rng = np.random.default_rng(1227)
    x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = operator(x, source=joint, target=joint)
    coeff = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    channel = operator_map(coeff, source=OperatorSpace(a), target=OperatorSpace(b))
    expected = np.zeros_like(x)
    for i in range(2):
        for j in range(2):
            p, q = np.arange(i, 4, 2), np.arange(j, 4, 2)
            block = x[np.ix_(p, q)].ravel(order="F")
            expected[np.ix_(4+p, 4+q)] = (coeff @ block).reshape((2, 2), order="F")
    assert_allclose(matrix(channel @ rho), expected, atol=2e-14)
    expanded = joint | (a & t) | (b & t)
    y = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    expected = np.zeros_like(y)
    for i in range(4):
        for j in range(4):
            p, q = np.arange(i, 8, 4), np.arange(j, 8, 4)
            block = y[np.ix_(p, q)].ravel(order="F")
            expected[np.ix_(8+p, 8+q)] = (coeff @ block).reshape((2, 2), order="F")
    # s and t are exclusive spectator configurations, but their coherences
    # belong to the same linear map. All sixteen spectator pairs participate.
    assert_allclose(matrix(channel @ operator(y, source=expanded)), expected, atol=2e-14)
