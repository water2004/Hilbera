from hilbera import joint as joint_state
from math import exp

import numpy as np
import pytest

from hilbera import (
    HilbertSpace, Instrument, Ket, at_time, coherent, dag, density,
    dissipator, evolution_map, evolve, sample_evolution, harmonic, identity, identity_map, instrument_map, matrix,
    solve, time_coefficient, trace,
)

from hilbera.backends import BUILTINS, Backend
from hilbera.algebra.space_base import UNIT


@pytest.mark.parametrize("backend", ("native", "qutip"))
def test_conditional_map_keeps_the_probability_until_explicit_normalization(backend):
    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    photon = g @ dag(e)
    model = dissipator(photon)
    initial = density(e)
    quiet = evolution_map(model, 0.7, no_jump=(photon,), backend=backend)
    total = evolution_map(model, 0.7, backend=backend)
    click = total - quiet
    np.testing.assert_allclose(trace(quiet @ initial), exp(-0.7))
    np.testing.assert_allclose(trace(click @ initial), 1 - exp(-0.7))
    both_quiet = quiet @ quiet @ initial
    np.testing.assert_allclose(trace(both_quiet), exp(-1.4))
    with pytest.raises(ValueError, match="distinct collapse"):
        evolution_map(model, 0.7, no_jump=(g @ dag(e),)) @ initial
    np.testing.assert_allclose(matrix(evolve(initial, model, 0.7, backend=backend)),
                               matrix(total @ initial))


@pytest.mark.parametrize("backend", ("native", "qutip"))
def test_joint_readout_then_evolution_resolves_the_surviving_space(backend):
    g, e, vacuum, photon = (Ket() for _ in range(4))
    G, E = HilbertSpace(g), HilbertSpace(e)
    HilbertSpace(vacuum, photon)
    optical = G | E
    gg, ee = optical.inclusion(G) @ g, optical.inclusion(E) @ e
    joint = ((joint_state(gg, vacuum)) + (joint_state(ee, photon))) / np.sqrt(2)
    click = instrument_map(Instrument({0: (dag(vacuum),), 1: (dag(photon),)}), 1)
    decay = evolution_map(dissipator(g @ dag(e)), 0.7, backend=backend)
    chain = (identity_map() @ decay @ click) @ density(joint)
    expected = (exp(-0.7) * density(ee) + (1 - exp(-0.7)) * density(gg)) / 2
    assert chain.source == chain.target == optical
    np.testing.assert_allclose(matrix(chain), matrix(expected), atol=2e-9)
    bound = decay @ click
    np.testing.assert_allclose(matrix(bound @ density(joint)), matrix(expected), atol=2e-9)

    # The same evolution map is linear even on an unnormalized coherence.
    off_diagonal = ee @ dag(gg)
    np.testing.assert_allclose(matrix(decay @ off_diagonal), exp(-0.35) * matrix(off_diagonal), atol=2e-9)


def test_map_binding_does_not_prepare_or_materialize_a_solver(monkeypatch):
    from hilbera.numerics import map_execution

    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    prepared_spaces = []
    evaluated_times = []

    def prepare(bound, *, execution):
        prepared_spaces.append(bound.space)
        return BUILTINS["native"].prepare(bound, execution=execution)

    def coefficient(t):
        evaluated_times.append(t)
        return t

    backend = Backend("recorded Native", prepare)
    L = time_coefficient(coefficient) * (g @ dag(e))
    model = dissipator(L)
    first = evolution_map(model, 0.2, start=0.4, no_jump=(L,), backend=backend)
    second = evolution_map(model, 0.3, start=0.8, no_jump=(L,), backend=backend)
    composed = second @ first
    assert composed.source is composed.target is space
    assert composed.source == composed.target == space
    assert not prepared_spaces and not evaluated_times

    def no_matrix(*args):
        pytest.fail("binding or application materialized the endpoint matrix")

    monkeypatch.setattr(map_execution, "coordinates", no_matrix)
    bound = composed
    bound._bind(bound._input_layout(space))
    assert not prepared_spaces and not evaluated_times
    remaining = exp(-(0.6**3 - 0.4**3 + 1.1**3 - 0.8**3) / 3)
    np.testing.assert_allclose(matrix(bound @ density(e)), matrix(remaining * density(e)), atol=2e-9)
    assert prepared_spaces == [space]


def test_harmonic_coefficient_can_be_sampled_as_an_ordinary_operator():
    a, b = Ket(), Ket()
    space = HilbertSpace(a, b)
    projector = b @ dag(b)
    unitary = identity(space) - projector + harmonic(2) * projector
    at_boundary = at_time(unitary, 0.35)
    np.testing.assert_allclose(matrix(at_boundary), np.diag([1, np.exp(0.7j)]))
    np.testing.assert_allclose(matrix(dag(at_boundary) @ at_boundary), np.eye(2), atol=1e-13)


def test_at_time_resolves_scalar_values_without_lowering_a_contextual_operator(monkeypatch):
    from hilbera.numerics.execution import execution

    a, b, x, y = (Ket() for _ in range(4))
    A, B = HilbertSpace(a, b), HilbertSpace(x, y)
    seen = []

    def coefficient(t):
        seen.append(t)
        return 0.4 + 2j * t

    wave = time_coefficient(coefficient)
    timed = wave * (a @ dag(b)) + wave * (y @ dag(x))
    context = execution("native")._native
    context.clear()
    fixed = at_time(timed, .3)
    # Freezing is a mathematical DAG operation; no coordinate preparation.
    assert context.cache_bytes == 0
    assert not fixed._expression._native.timed
    assert seen == [.3]
    expected = (0.4 + .6j) * (np.kron(matrix(a @ dag(b)), np.eye(2)) + np.kron(np.eye(2), matrix(y @ dag(x))))
    np.testing.assert_allclose(matrix(fixed, space=A & B), expected, atol=1e-13)


def test_harmonic_native_trajectory_matches_time_dependent_reference():
    a, b, spectator = Ket(), Ket(), Ket()
    HilbertSpace(a, b, spectator)
    exchange = a @ dag(b)
    h_fast = 2200 * (spectator @ dag(spectator))
    radiative = np.sqrt(0.8) * (a @ dag(spectator))
    # The callback version deliberately bypasses the finite-harmonic faster path.
    drives = [harmonic(4), time_coefficient(lambda t: np.exp(4j * t))]
    results = []
    initial = (b + 0.1 * spectator) / np.sqrt(1.01)
    for drive in drives:
        term = 3 * drive * exchange
        dynamics = coherent(h_fast + term + dag(term)) + dissipator(radiative)
        results.append(sample_evolution(initial, dynamics, 0.12, start=0.31,
                                   rng=np.random.default_rng(93), backend="native"))
    np.testing.assert_allclose(matrix(results[0]), matrix(results[1]), atol=1e-8, rtol=0)


def test_mutable_time_callback_does_not_reuse_an_endpoint_or_factor():
    from hilbera import operator

    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    upper = e @ dag(e)
    rate = [1.]

    def amplitude(_):
        # A scalar inspection inside an opaque coefficient must not deadlock.
        return rate[0] * trace(upper)

    channel = time_coefficient(amplitude) * (g @ dag(e))
    quiet = evolution_map(dissipator(channel), 0.3, no_jump=(channel,))
    fixed = quiet
    before = matrix(fixed)
    assert trace(fixed @ density(e)).real == pytest.approx(exp(-.3))
    rhs = operator([[.1, 0], [0, .4]], source=space, target=space)
    first = solve(fixed, rhs)
    rate[0] = 2.
    after = matrix(fixed)
    assert not np.allclose(before, after)
    assert trace(fixed @ density(e)).real == pytest.approx(exp(-1.2))
    second = solve(fixed, rhs)
    assert trace(second).real > trace(first).real


def test_explicit_adaptive_columns_do_not_replace_a_later_state_action():
    from hilbera import operator, t
    from hilbera.dynamics.preparation import prepare_dynamics, operator_flow
    from hilbera.numerics.density_coordinates import DensityCoordinates
    from hilbera.numerics.execution import execution

    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    transition = e @ dag(g)
    model = coherent(t * (transition + dag(transition)))
    step = evolution_map(model, .8, space=space)
    composite = step @ step
    matrix(composite)
    flow = operator_flow(prepare_dynamics(model, space, execution("native")), DensityCoordinates(space), ())
    before = flow.diagnostics["direct_actions"]
    # An explicitly supplied density matrix still uses the density flow; its
    # later input action must not be replaced by earlier exported columns.
    result = composite @ density(operator(matrix(density(g)), source=space))
    expected = density(np.cos(.8**2) * g - 1j * np.sin(.8**2) * e)
    np.testing.assert_allclose(matrix(result), matrix(expected), atol=2e-9)
    assert flow.diagnostics["direct_actions"] - before == 2
    before = flow.diagnostics["direct_actions"]
    factored = composite @ density(g)
    np.testing.assert_allclose(matrix(factored), matrix(expected), atol=2e-9)
    # A proved outer factor follows the amplitude action at the same absolute
    # times, without forcing the density algorithm solely for cache reuse.
    assert flow.diagnostics["direct_actions"] == before
