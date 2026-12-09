from math import pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    DensityOperator, HilbertSpace, Instrument, Ket, SpaceError, coherent, dag,
    density, sample_evolution, identity, matrix, measure, measurement_outcomes,
)


@pytest.mark.parametrize("wrap_single", [False, True], ids=["operator", "singleton-tuple"])
def test_grouped_rectangular_kraus_operators_mix_instead_of_adding_amplitudes(wrap_single):
    a, b, c, low, high = (Ket() for _ in range(5))
    source, target = HilbertSpace(a, b, c), HilbertSpace(low, high)
    K_single = high @ dag(c)
    instrument = Instrument({
        "grouped": (low @ dag(a), high @ dag(b)),
        "single": (K_single,) if wrap_single else K_single,
    })
    psi = sqrt(0.3) * a + 1j * sqrt(0.2) * b + sqrt(0.5) * c

    outcomes = measurement_outcomes(psi, instrument)
    assert isinstance(outcomes, tuple)
    results = {item.outcome: item for item in outcomes}
    grouped, single = results["grouped"], results["single"]
    assert grouped.probability == pytest.approx(0.5)
    assert isinstance(grouped.state, DensityOperator)
    assert grouped.state.space is target
    assert_allclose(matrix(grouped.state), np.diag([0.6, 0.4]), atol=1e-12)
    assert single.probability == pytest.approx(0.5)
    assert isinstance(single.state, Ket)
    assert single.state.space is target
    assert_allclose(matrix(single.state), matrix(high), atol=1e-12)

    mixed_input = density(0.4 * density(a) + 0.6 * density(c))
    mixed_results = {item.outcome: item for item in measurement_outcomes(mixed_input, instrument)}
    assert mixed_input.space is source
    for label, probability, expected in (("grouped", 0.4, low), ("single", 0.6, high)):
        outcome = mixed_results[label]
        assert outcome.probability == pytest.approx(probability)
        assert isinstance(outcome.state, DensityOperator)
        assert_allclose(matrix(outcome.state), matrix(density(expected)), atol=1e-12)


def test_impossible_measurement_outcome_has_no_state_and_is_never_sampled():
    a, b, output = Ket(), Ket(), Ket()
    HilbertSpace(a, b)
    target = HilbertSpace(output)
    instrument = Instrument({"a": (output @ dag(a),), "b": (output @ dag(b),)})

    results = {item.outcome: item for item in measurement_outcomes(b, instrument)}
    assert results["a"].probability == 0
    assert results["a"].state is None
    assert results["b"].probability == pytest.approx(1)

    label, state = measure(b, instrument, rng=np.random.default_rng(81))
    assert label == "b"
    assert isinstance(state, Ket)
    assert state.space is target
    assert_allclose(matrix(state), matrix(output), atol=1e-12)


def test_refinement_recovers_coarse_density_and_samples_kets_for_evolution():
    a, b, c, low, high = (Ket() for _ in range(5))
    source, target = HilbertSpace(a, b, c), HilbertSpace(low, high)
    coarse = Instrument({"group": (low @ dag(a), high @ dag(b)), "other": (high @ dag(c),)})
    refined = coarse.refine()
    assert refined.source is source and refined.target is target
    assert list(refined.outcomes) == [("group", 0), ("group", 1), ("other", 0)]
    for (label, index), operators in refined.outcomes.items():
        assert operators == (coarse.outcomes[label][index],)

    psi = sqrt(0.3) * a + 1j * sqrt(0.2) * b + sqrt(0.5) * c
    grouped = measurement_outcomes(psi, coarse)[0]
    branches = measurement_outcomes(psi, refined)[:2]
    assert [branch.probability for branch in branches] == pytest.approx([0.3, 0.2])
    assert all(isinstance(branch.state, Ket) for branch in branches)
    assert sum(branch.probability for branch in branches) == pytest.approx(grouped.probability)
    weighted = sum(branch.probability * matrix(density(branch.state)) for branch in branches)
    assert_allclose(weighted / grouped.probability, matrix(grouped.state), atol=1e-12)

    label, mixed = measure(psi, coarse, rng=np.random.default_rng(2))
    assert label == "group"
    assert isinstance(mixed, DensityOperator)
    assert_allclose(matrix(mixed), matrix(grouped.state), atol=1e-12)

    rng = np.random.default_rng(2)
    label, sampled = measure(psi, refined, rng=rng)
    assert label == ("group", 0)
    assert isinstance(sampled, Ket)
    model = coherent(low @ dag(high) + high @ dag(low))
    evolved = sample_evolution(sampled, model, pi / 2, rng=rng)
    assert isinstance(evolved, Ket)
    assert_allclose(matrix(evolved), matrix(-1j * high), atol=2e-9)


def test_one_dimensional_input_preserves_ket_vs_density_conditioning():
    a = Ket()
    space = HilbertSpace(a)
    instrument = Instrument({"all": (identity(space),)})
    pure, = measurement_outcomes(a, instrument)
    mixed, = measurement_outcomes(density(a), instrument)
    assert pure.probability == mixed.probability == pytest.approx(1)
    assert isinstance(pure.state, Ket)
    assert isinstance(mixed.state, DensityOperator)


def test_instrument_requires_common_typed_endpoints_and_source_completeness():
    a, b, c, d, out, other = (Ket() for _ in range(6))
    HilbertSpace(a, b)
    HilbertSpace(c, d)
    HilbertSpace(out)
    HilbertSpace(other)
    K_a, K_b = out @ dag(a), out @ dag(b)
    with pytest.raises(SpaceError):
        measurement_outcomes(a, Instrument({"a": (K_a,), "b": (other @ dag(b),)}))
    with pytest.raises(SpaceError):
        measurement_outcomes(a, Instrument({"a": (K_a,), "b": (out @ dag(d),)}))
    with pytest.raises(SpaceError):
        measurement_outcomes(c, Instrument({"a": (K_a,), "b": (K_b,)}))

    incomplete = Instrument({"a": (K_a,)})
    # The probability sum for a alone is one, but the instrument is incomplete on its source.
    with pytest.raises(ValueError, match="incomplete instrument"):
        measurement_outcomes(a, incomplete)
    with pytest.raises(ValueError, match="incomplete instrument"):
        measure(a, incomplete.refine(), rng=np.random.default_rng(0))


def test_instrument_checks_completeness_after_zero_lifting():
    g, e = Ket(), Ket()
    G, E = HilbertSpace(g), HilbertSpace(e)
    optical = G | E
    initial = optical.inclusion(0) @ g
    for state in (initial, density(initial)):
        with pytest.raises(ValueError, match="incomplete instrument"):
            measurement_outcomes(state, Instrument({"g": (identity(G),)}))
        outcomes = measurement_outcomes(state, Instrument({"g": (identity(G),), "e": (identity(E),)}))
        assert [result.probability for result in outcomes] == [1, 0]
