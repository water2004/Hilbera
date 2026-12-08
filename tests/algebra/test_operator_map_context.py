from math import sqrt

import pytest
from numpy.testing import assert_allclose

from hilbera import (
    HilbertSpace, Instrument, Ket, Operator, OperatorSpace, SpaceError,
    dag, density, identity, identity_map, instrument_map, kraus_map, matrix, operator, trace,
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

        for expr in (chain, regrouped, chain.on(psi.space)):
            result = expr @ density(psi)
            assert result.source == result.target == expected.space
            assert_allclose(matrix(result), matrix(4 * density(expected)))


def test_destructive_map_requires_unique_factor_and_surviving_space():
    a0, f0, f1 = Ket(), Ket(), Ket()
    HilbertSpace(a0)
    HilbertSpace(f0, f1)
    click = instrument_map(Instrument({1: [dag(f1)]}), 1)
    with pytest.raises(SpaceError, match="surviving"):
        click @ density(f1)
    with pytest.raises(SpaceError, match="ambiguous"):
        click @ density((a0 & f0) & f1)
    with pytest.raises(SpaceError, match="input space"):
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
    state = density((joint.left @ a0) + 2j * (joint.right @ b0))
    jump = instrument_map(instrument, "jump")
    stay = instrument_map(instrument, "stay")
    mixed = kraus_map([transition, projector])
    assert_allclose(matrix(jump @ state), matrix(density(joint.right @ b1)))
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
    result = residual.solve(weighted)
    assert result.source == result.target == a & f
    assert_allclose(matrix(result), matrix(weighted) / 3)
    rhs = 2 * identity(a) + identity(f)
    assert_allclose(matrix(residual.solve(rhs, space=a & f)), matrix(rhs, space=a & f) / 3)


def test_solve_with_a_bound_rectangular_kraus_map_recovers_the_input_factor():
    a0, a1, b0, b1, f0, f1 = (Ket() for _ in range(6))
    a, b, f = HilbertSpace(a0, a1), HilbertSpace(b0, b1), HilbertSpace(f0, f1)
    change = b1 @ dag(a0) + 1j * (b0 @ dag(a1))
    channel = kraus_map([change]).on()
    rho = density((f0 & a0) + 2j * (f1 & a1))
    rhs = channel @ rho
    assert rhs.source == f & b
    recovered = channel.solve(rhs)
    assert recovered.source == f & a
    assert_allclose(matrix(recovered), matrix(rho))


def test_bound_local_maps_can_compose_after_receiving_a_joint_context():
    a0, a1, b0, b1 = (Ket() for _ in range(4))
    a, b = HilbertSpace(a0, a1), HilbertSpace(b0, b1)
    za = a0 @ dag(a0) - a1 @ dag(a1)
    xb = b1 @ dag(b0) + b0 @ dag(b1)
    flip, phase = kraus_map([xb]).on(), kraus_map([za]).on()
    chain = flip @ phase
    psi = (a0 & b0) + 2j * (a1 & b1)
    expected = (a0 & b1) - 2j * (a1 & b0)
    assert_allclose(matrix(chain @ density(psi)), matrix(density(expected)))
    assert_allclose(matrix(chain.on(a & b) @ density(psi)), matrix(density(expected)))
    summed = (flip + phase) @ density(psi)
    assert_allclose(matrix(summed), matrix(density(za @ psi) + density(xb @ psi)))


def test_destructive_solve_does_not_guess_the_missing_factor_position():
    a0, a1, f0 = Ket(), Ket(), Ket()
    a, f = HilbertSpace(a0, a1), HilbertSpace(f0)
    discard = kraus_map([dag(f0)])
    rhs = 2 * density(a1)
    with pytest.raises(SpaceError, match="explicit joint source"):
        discard.solve(rhs)
    restored = discard.solve(rhs, space=f & a)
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
    assert_allclose(matrix(keep_layout.solve(x)), matrix(x))
    with pytest.raises(ValueError, match="off-block"):
        chain @ operator([[2, 1], [0, 3]], source=joint, target=joint)
    with pytest.raises(SpaceError, match="intermediate"):
        (identity_map(blocked) @ f) @ x
    with pytest.raises(SpaceError, match="intermediate"):
        _ = (identity_map(blocked) @ f).target_layout


def test_bound_rectangular_map_selects_an_ordered_occurrence():
    import numpy as np
    from hilbera import OperatorMap

    a, k, b = (HilbertSpace(Ket(), Ket()) for _ in range(3))
    local_in, local_out = a & k, b & k
    joint, output = (a & k) & k, (b & k) & k
    rng = np.random.default_rng(721)
    # A general linear map on operators preserves every off-diagonal spectator block.
    coefficients = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    channel = OperatorMap(OperatorSpace(local_in), OperatorSpace(local_out), coefficients)
    x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    with pytest.raises(SpaceError, match="ambiguous"):
        channel.on(joint)
    for axes in ((0, 1), (0, 2)):
        remaining = next(i for i in range(3) if i not in axes)
        permutation = np.arange(8).reshape(2, 2, 2).transpose(*axes, remaining).reshape(4, 2)
        expected = np.empty_like(x)
        for p in permutation.T:
            for q in permutation.T:
                block = x[np.ix_(p, q)]
                expected[np.ix_(p, q)] = (coefficients @ block.ravel(order="F")).reshape(4, 4, order="F")
        actual = channel.on(joint, axes=axes) @ operator(x, source=joint, target=joint)
        assert actual.source == actual.target == output
        assert_allclose(matrix(actual), expected)
