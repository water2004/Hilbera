from math import sqrt

import pytest
from numpy.testing import assert_allclose

import hilbera.maps as maps
from hilbera import (
    HilbertSpace, Instrument, Ket, Operator, OperatorMap, OperatorSpace, SpaceError,
    dag, density, identity, identity_map, instrument_map, kraus_map, matrix, operator, trace,
)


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

    def unexpected_compile(*args):
        pytest.fail("applying a layout-free Kraus expression compiled its superoperator")

    monkeypatch.setattr(maps, "_compile_kraus", unexpected_compile)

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


def test_deferred_callbacks_have_distinct_application_and_numerical_paths():
    a0, f0 = Ket(), Ket()
    a, f = HilbertSpace(a0), HilbertSpace(f0)
    calls = []

    def apply(value):
        calls.append(("apply", value.source))
        return 2 * value

    def prepare(layout):
        calls.append(("prepare", layout))
        return OperatorMap(layout, layout, 2 * identity_map(layout)._coefficients)

    flow = OperatorMap._deferred(a, apply, prepare)
    click = kraus_map([dag(f0)])
    assert trace((flow @ click) @ density(3 * (a0 & f0))) == 18
    assert calls == [("apply", a)]

    residual = flow - kraus_map([identity(a)])
    assert trace(residual.solve(-3j * identity(a))) == -3j
    assert_allclose(residual._coefficients, [[1]])
    assert calls == [("apply", a), ("prepare", OperatorSpace(a))]
    assert trace(residual @ identity(a & f)) == 1
    assert calls[-1] == ("apply", a & f)
    with pytest.raises(ValueError):
        residual._coefficients.setflags(write=True)


def test_compiled_block_layouts_are_propagated_but_not_inferred_from_values():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    joint = a | b
    full, blocked = OperatorSpace(joint), OperatorSpace(joint, blocks=(a, b))
    f = kraus_map([identity(joint)])
    x = blocked.decode([2, -3j])
    chain = f @ identity_map(blocked)
    assert chain.source_layout is blocked
    assert chain.target_layout == full
    assert_allclose(matrix(chain @ x), matrix(x))
    with pytest.raises(ValueError, match="off-block"):
        chain @ operator([[2, 1], [0, 3]], source=joint, target=joint)
    with pytest.raises(SpaceError, match="intermediate"):
        (identity_map(blocked) @ f) @ x
    with pytest.raises(SpaceError, match="intermediate"):
        _ = (identity_map(blocked) @ f).target_layout
