"""Continuous public operations retain only mathematically proved factors."""

from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq

import hilbera as hb
from hilbera.algebra.linear import from_native
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


class Draws:
    def __init__(self, values=()):
        self.values, self.count = tuple(values), 0

    def random(self):
        value = self.values[self.count]
        self.count += 1
        return value


def view(state, groups, terms=None):
    result = product_terms(state._expression)
    assert result is not None
    assert {target for _, target in result.groups} == set(groups)
    if terms is not None:
        assert len(result.terms) == terms
    return result


def diagonal_trajectory(drift, channels, state, duration, draws, mixed=False):
    """Independent full-coordinate reference with an analytic diagonal wait."""
    current, elapsed, events = np.array(state, complex), 0., []

    def weight(value):
        return np.trace(value).real if mixed else np.vdot(value, value).real

    while elapsed < duration:
        threshold = draws.random() * weight(current)

        def waiting(delay):
            phase = np.exp(drift * delay)
            return phase[:, None] * current * phase.conj()[None, :] if mixed else phase * current

        delay = duration - elapsed
        end = waiting(delay)
        if weight(end) > threshold:
            return end / (weight(end) if mixed else sqrt(weight(end))), events
        delay = brentq(lambda t: weight(waiting(t)) - threshold, 0., delay,
                       xtol=5e-15, rtol=1e-14)
        end = waiting(delay)
        outputs = [op @ end @ op.conj().T if mixed else op @ end for op in channels]
        weights = [weight(value) for value in outputs]
        chosen = int(np.searchsorted(np.cumsum(weights), draws.random() * sum(weights), side="right"))
        current = outputs[chosen] / (weights[chosen] if mixed else sqrt(weights[chosen]))
        elapsed += delay
        events.append((elapsed, weights, chosen))
    return current, events


@pytest.mark.parametrize("precision,tolerance", [("fp64", 3e-10), ("fp32", 3e-5)])
@pytest.mark.parametrize("entry", [hb.evolve, hb.sample_evolution])
@pytest.mark.parametrize("control", ["constant", "fourier", "callback"])
def test_coherent_chain_preserves_small_products_and_consumes_no_rng(precision, tolerance, entry, control):
    a, b = space(2), space(2)
    x = np.array([[0, 1], [1, 0]], complex)
    va, vb = np.array([1, .7j]) / sqrt(1.49), np.array([.3, 1j]) / sqrt(1.09)
    initial = hb.transfer(hb.joint(hb.ket(va, space=a), hb.ket(vb, space=b)), precision=precision)
    old_b = view(initial, (a, b), 1).terms[0][1][1]._native.id
    duration, start = .23, .17
    if control == "constant":
        coefficient, integral = 1, duration
    elif control == "fourier":
        coefficient = hb.cos(3 * hb.t)
        integral = (np.sin(3 * (start + duration)) - np.sin(3 * start)) / 3
    else:
        coefficient = hb.time_coefficient(lambda t: 1 + .2 * t)
        integral = duration + .1 * ((start + duration) ** 2 - start ** 2)
    stream = Draws()
    options = {"rng": stream} if entry is hb.sample_evolution else {}
    first = entry(initial, hb.coherent(.4 * coefficient * hb.operator(x, source=a)),
                  duration, start=start, precision=precision, **options)
    first_view = view(first, (a, b), 1)
    assert first_view.terms[0][1][1]._native.id == old_b
    result = entry(first, hb.coherent(.7 * hb.operator(x, source=b)), .11,
                   precision=precision, **options)
    assert view(result, (a, b), 1).elements == 4
    assert stream.count == 0
    expected = np.kron(expm(-.4j * integral * x) @ va, expm(-.077j * x) @ vb)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=tolerance)


@pytest.mark.parametrize("precision,tolerance", [("fp64", 3e-10), ("fp32", 4e-5)])
@pytest.mark.parametrize("mixed", [False, True])
def test_single_local_trajectory_reuses_spectator_and_original_channels(precision, tolerance, mixed):
    a, b = space(3), space(11)
    g, e, f = a.basis
    local = np.array([.2, .6j, .7]) / sqrt(.89)
    remote = np.exp(.2j * np.arange(11)) / sqrt(11)
    psi = hb.joint(hb.ket(local, space=a), hb.ket(remote, space=b))
    initial = hb.density(psi) if mixed else psi
    initial = hb.transfer(initial, precision=precision)
    before = view(initial, (a, b), 1)
    old_b = before.terms[0][1][1]._native.id
    h = np.diag([0., .2, .4])
    l0 = np.zeros((3, 3), complex)
    l1 = l0.copy()
    l0[0, 1], l1[0, 2] = .8, .6j
    model = hb.coherent(hb.operator(h, source=a))
    model += hb.dissipator(.8 * g @ hb.dag(e)) + hb.dissipator(.6j * g @ hb.dag(f))
    drift = -1j * np.diag(h) - .5 * np.diag(l0.conj().T @ l0 + l1.conj().T @ l1)
    pure_before = np.exp(drift * .13) * local
    threshold = np.vdot(pure_before, pure_before).real
    draws = (threshold, .99, 1e-8)
    input_array = np.outer(local, local.conj()) if mixed else local
    reference_stream = Draws(draws)
    expected, events = diagonal_trajectory(drift, (l0, l1), input_array, .31, reference_stream, mixed)
    stream = Draws(draws)
    result = hb.sample_evolution(initial, model, .31, precision=precision, rng=stream)
    after = view(result, (a, b), 1)
    assert after.terms[0][1][1]._native.id == old_b
    assert stream.count == reference_stream.count == 3
    assert events[0][2] == 1
    spectator = np.outer(remote, remote.conj()) if mixed else remote
    assert_allclose(hb.matrix(result).squeeze(), np.kron(expected, spectator), atol=tolerance)


def test_local_fourier_waiting_and_product_state_coexist():
    a, b = space(3), space(64)
    g, e, _ = a.basis
    x = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], complex)
    h0 = np.diag([0., .2, 0.])
    lower = np.zeros((3, 3), complex)
    lower[0, 1] = .8
    model = hb.coherent(.4 * hb.cos(31 * hb.t) * hb.operator(x, source=a) + hb.operator(h0, source=a))
    model += hb.dissipator(.8 * g @ hb.dag(e))
    va = np.array([1., 1j, 0]) / sqrt(2)
    vb = np.exp(.13j * np.arange(64)) / 8
    initial = hb.transfer(hb.joint(hb.ket(va, space=a), hb.ket(vb, space=b)))
    old_b = view(initial, (a, b), 1).terms[0][1][1]._native.id
    context = execution()._native
    context.clear()
    prepared = hb._core.prepare_native(context, model._native, initial.space._native)
    start, duration = .17, .23
    stream = Draws((1e-8,))
    result = hb.sample_evolution(initial, model, duration, start=start, rng=stream)
    after = view(result, (a, b), 1)
    assert after.terms[0][1][1]._native.id == old_b
    assert after.elements <= a.dim + b.dim
    assert context.materializations.get((initial.space.dim, 1), 0) == 0
    assert prepared.components[0][1].waiting(duration) is not None

    def rhs(t, value):
        return (-1j * (.4 * np.cos(31 * t) * x + h0) - .5 * lower.conj().T @ lower) @ value

    expected = solve_ivp(rhs, (start, start + duration), va, method="DOP853", rtol=3e-13, atol=1e-15)
    assert expected.success and stream.count == 1
    va = expected.y[:, -1] / np.linalg.norm(expected.y[:, -1])
    assert_allclose(hb.matrix(result).ravel(), np.kron(va, vb), atol=3e-10)
    continued = hb.sample_evolution(result, hb.coherent(.2 * hb.operator(x, source=a)), .11, rng=Draws())
    view(continued, (a, b), 1)
    assert_allclose(hb.matrix(continued).ravel(), np.kron(expm(-.022j * x) @ va, vb), atol=3e-10)


def test_local_complete_jump_preserves_a_small_coherent_product_sum():
    a, b = space(2), space(2)
    g, e = a.basis
    initial = ((hb.joint(g, b.basis[0])) + .7j * (hb.joint(e, b.basis[1]))) / sqrt(1.49)
    jump = (g @ hb.dag(g) + 1j * g @ hb.dag(e)) / sqrt(2)
    local = np.array([[1, 1j], [0, 0]], complex) / sqrt(2)
    drift = -.5 * local.conj().T @ local
    raw = np.array([1, 0, 0, .7j]) / sqrt(1.49)
    before = np.kron(expm(.13 * drift), np.eye(2)) @ raw
    threshold = np.vdot(before, before).real
    expected = np.kron(local, np.eye(2)) @ before
    expected /= np.linalg.norm(expected)
    expected = np.kron(expm(.18 * drift), np.eye(2)) @ expected
    expected /= np.linalg.norm(expected)
    stream = Draws((threshold, .5, 1e-8))
    result = hb.sample_evolution(initial, hb.dissipator(jump), .31, rng=stream)
    assert len(view(result, (a, b)).terms) <= 2
    assert stream.count == 3
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)


def test_single_precision_local_normalization_avoids_reciprocal_overflow():
    a, b = space(2), space(3)
    local = hb.ket([0, 1e-39], space=a)
    spectator = (b.basis[0] + 1j * b.basis[1] + b.basis[2]) / sqrt(3)
    initial = hb.transfer(hb.joint(1e39 * local, spectator), precision="fp32")
    stream = Draws((1e-8,))
    model = hb.dissipator(.8 * a.basis[0] @ hb.dag(a.basis[1]))
    result = hb.sample_evolution(initial, model, .1, precision="fp32", rng=stream)
    view(result, (a, b), 1)
    assert stream.count == 1
    assert_allclose(hb.matrix(result), hb.matrix(hb.joint(a.basis[1], spectator)), atol=3e-6)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_reciprocal_product_scales_do_not_square_to_zero_or_infinity(scale):
    a, b = space(2), space(2)
    local = hb.ket(np.array([1, 1], complex) * scale / sqrt(2), space=a)
    spectator = hb.ket([.6, .8j], space=b)
    initial = (1 / scale) * (hb.joint(local, spectator))
    model = hb.coherent(a.basis[1] @ hb.dag(a.basis[1]))
    model += hb.dissipator(.5 * a.basis[0] @ hb.dag(a.basis[1]))
    stream = Draws((.1,))
    result = hb.sample_evolution(initial, model, .1, rng=stream)
    view(result, (a, b), 1)
    expected = np.array([1, np.exp((-.125 - 1j) * .1)])
    expected /= np.linalg.norm(expected)
    assert stream.count == 1
    assert_allclose(hb.matrix(result).ravel(), np.kron(expected, [.6, .8j]), atol=3e-10)


def test_opaque_entangled_block_coarsens_one_joint_stochastic_process():
    a, b, c = space(2), space(2), space(2)
    lower = np.array([[0, 1], [0, 0]], complex)
    excited = np.diag([0., 1.])
    pair = np.array([1., 0., 0., 1j]) / sqrt(2)
    initial = hb.joint(hb.ket(pair, space=a & b), c.basis[1])
    ha, hb_, hc = (.2 * excited, .3 * excited, .4 * excited)
    model = hb.coherent(hb.operator(ha, source=a) + hb.operator(hb_, source=b) + hb.operator(hc, source=c))
    # Preserve this declaration order, including through the AB/C coarsening.
    model += hb.dissipator(hb.operator(sqrt(.9) * lower, source=c))
    model += hb.dissipator(hb.operator(sqrt(.7) * lower, source=a))
    identity = np.eye(2)
    h = np.kron(np.kron(ha, identity) + np.kron(identity, hb_), identity) + np.kron(np.eye(4), hc)
    lc = np.kron(np.eye(4), sqrt(.9) * lower)
    la = np.kron(np.kron(sqrt(.7) * lower, identity), identity)
    drift = -1j * np.diag(h) - .5 * np.diag(lc.conj().T @ lc + la.conj().T @ la)
    raw = np.kron(pair, [0, 1])
    delayed = np.exp(.13 * drift) * raw
    draws = (np.vdot(delayed, delayed).real, .01, 1e-8)
    reference_stream = Draws(draws)
    expected, events = diagonal_trajectory(drift, (lc, la), raw, .31, reference_stream)
    stream, actual_events = Draws(draws), []
    context = execution()._native
    context.clear()
    options = hb._core.EvolutionOptions(0., .31, 1e-9, 1e-11, np.inf, ((0., .31),))
    result = from_native(hb._core.evolve_native(context, initial._native_expression, model._native, options,
        True, False, True, stream.random, lambda *event: actual_events.append(event)))
    assert view(result, (a & b, c), 1).elements <= 6
    assert context.materializations.get((8, 1), 0) == 0
    assert stream.count == reference_stream.count == 3
    assert actual_events[0][2] == events[0][2] == 0
    assert_allclose(actual_events[0][0], events[0][0], atol=3e-10)
    assert_allclose(actual_events[0][1], events[0][1], atol=3e-10)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)
    public = hb.sample_evolution(initial, model, .31, rng=Draws(draws))
    view(public, (a & b, c), 1)
    assert_allclose(hb.matrix(public), hb.matrix(result), atol=3e-10)


def test_collective_active_block_does_not_expand_an_independent_active_factor():
    a, b, c = space(2), space(2), space(2)
    lower = np.array([[0, 1], [0, 0]], complex)
    excited, identity = np.diag([0., 1.]), np.eye(2)
    la, lb, lc = (hb.operator(lower, source=s) for s in (a, b, c))
    model = hb.coherent(hb.operator(.2 * excited, source=a) + hb.operator(.3 * excited, source=b)
                        + hb.operator(.4 * excited, source=c))
    model += hb.dissipator(.5 * lc) + hb.dissipator((la + 1j * lb) / sqrt(2))
    model += hb.dissipator((la - 1j * lb) / sqrt(2))
    initial = hb.joint(hb.joint(a.basis[1], b.basis[1]), c.basis[1])
    left, right = np.kron(lower, identity), np.kron(identity, lower)
    channels = (np.kron(np.eye(4), .5 * lower),
                np.kron((left + 1j * right) / sqrt(2), identity),
                np.kron((left - 1j * right) / sqrt(2), identity))
    h = np.kron(np.kron(.2 * excited, identity) + np.kron(identity, .3 * excited), identity)
    h += np.kron(np.eye(4), .4 * excited)
    drift = -1j * np.diag(h) - .5 * np.diag(sum(op.conj().T @ op for op in channels))
    draws = (np.exp(-2.25 * .1), .2, 1e-8)
    raw = np.eye(8, dtype=complex)[:, -1]
    expected, events = diagonal_trajectory(drift, channels, raw, .3, Draws(draws))
    stream, actual_events = Draws(draws), []
    context = execution()._native
    context.clear()
    options = hb._core.EvolutionOptions(0., .3, 1e-9, 1e-11, np.inf, ((0., .3),))
    result = from_native(hb._core.evolve_native(context, initial._native_expression, model._native, options,
        True, False, True, stream.random, lambda *event: actual_events.append(event)))
    assert view(result, (a & b, c), 1).elements <= 6
    assert context.materializations.get((8, 1), 0) == 0
    assert stream.count == 3
    assert actual_events[0][2] == events[0][2] == 1
    assert_allclose(actual_events[0][0], events[0][0], atol=3e-10)
    assert_allclose(actual_events[0][1], events[0][1], atol=3e-10)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)
    result = hb.sample_evolution(result, model, .07, rng=Draws((1e-8,)))
    view(result, (a & b, c), 1)
    expected, _ = diagonal_trajectory(drift, channels, expected, .07, Draws((1e-8,)))
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)


def test_crossing_state_and_activity_groups_keep_the_remaining_factor():
    a, b, c, d = (space(2) for _ in range(4))
    lower, excited, identity = np.array([[0, 1], [0, 0]], complex), np.diag([0., 1.]), np.eye(2)
    la, lb, lc, ld = (hb.operator(lower, source=s) for s in (a, b, c, d))
    model = hb.coherent(hb.operator(.1 * excited, source=a) + hb.operator(.2 * excited, source=b)
                        + hb.operator(.3 * excited, source=c) + hb.operator(.4 * excited, source=d))
    model += hb.dissipator(.4 * lc) + hb.dissipator((la + 1j * lb) / sqrt(2))
    model += hb.dissipator((la - 1j * lb) / sqrt(2)) + hb.dissipator(.5 * ld)
    pair = np.array([1., 0., 0., 1j]) / sqrt(2)
    initial = hb.joint(hb.joint(hb.ket(pair, space=a & c), b.basis[1]), d.basis[1])
    raw = np.einsum("ac,b,d->abcd", pair.reshape(2, 2), [0, 1], [0, 1]).ravel()
    left, right = np.kron(lower, identity), np.kron(identity, lower)
    channels = (np.kron(np.eye(4), np.kron(.4 * lower, identity)),
                np.kron((left + 1j * right) / sqrt(2), np.eye(4)),
                np.kron((left - 1j * right) / sqrt(2), np.eye(4)),
                np.kron(np.eye(8), .5 * lower))
    h = np.kron(np.kron(.1 * excited, identity) + np.kron(identity, .2 * excited), np.eye(4))
    h += np.kron(np.eye(4), np.kron(.3 * excited, identity) + np.kron(identity, .4 * excited))
    drift = -1j * np.diag(h) - .5 * np.diag(sum(op.conj().T @ op for op in channels))
    waiting = np.exp(.09 * drift) * raw
    draws = (np.vdot(waiting, waiting).real, .3, 1e-8)
    expected, events = diagonal_trajectory(drift, channels, raw, .24, Draws(draws))
    stream, actual_events = Draws(draws), []
    context = execution()._native
    context.clear()
    options = hb._core.EvolutionOptions(0., .24, 1e-9, 1e-11, np.inf, ((0., .24),))
    result = from_native(hb._core.evolve_native(context, initial._native_expression, model._native, options,
        True, False, True, stream.random, lambda *event: actual_events.append(event)))
    assert view(result, (a & b & c, d), 1).elements <= 10
    assert context.materializations.get((16, 1), 0) == 0
    assert stream.count == 3
    assert actual_events[0][2] == events[0][2]
    assert_allclose(actual_events[0][0], events[0][0], atol=3e-10)
    assert_allclose(actual_events[0][1], events[0][1], atol=3e-10)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)


def test_collective_jump_sum_survives_microwave_measurement_and_next_window():
    a, b = space(16), space(16)
    local = np.exp(.19j * np.arange(16)) / 4
    initial = hb.joint(hb.ket(local, space=a), hb.ket(local.conj(), space=b))
    lower = np.zeros((16, 16), complex)
    lower[0, 1] = 1
    h_a, h_b = np.diag(.013 * np.arange(16)), np.diag(.017 * np.arange(16))
    la, lb = hb.operator(lower, source=a), hb.operator(lower, source=b)
    model = hb.coherent(hb.operator(h_a, source=a) + hb.operator(h_b, source=b))
    model += hb.dissipator((la + 1j * lb) / sqrt(2)) + hb.dissipator((la - 1j * lb) / sqrt(2))
    identity = np.eye(16)
    channels = ((np.kron(lower, identity) + 1j * np.kron(identity, lower)) / sqrt(2),
                (np.kron(lower, identity) - 1j * np.kron(identity, lower)) / sqrt(2))
    drift = -1j * np.diag(np.kron(h_a, identity) + np.kron(identity, h_b))
    drift -= .5 * np.diag(np.kron(lower.conj().T @ lower, identity) + np.kron(identity, lower.conj().T @ lower))
    expected = np.kron(local, local.conj())
    waiting = np.exp(.06 * drift) * expected
    draws = (np.vdot(waiting, waiting).real, 0., 1e-8)
    expected, _ = diagonal_trajectory(drift, channels, expected, .12, Draws(draws))
    result = hb.sample_evolution(initial, model, .12, rng=Draws(draws))
    view(result, (a, b), 2)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)
    microwave = .4 * (lower + lower.conj().T)
    result = hb.sample_evolution(result, hb.coherent(hb.operator(microwave, source=a)), .11, rng=Draws())
    view(result, (a, b), 2)
    expected = np.kron(expm(-.11j * microwave), identity) @ expected
    result = hb.evolve(result, hb.coherent(hb.operator(h_b, source=b)), .08)
    view(result, (a, b), 2)
    expected = np.kron(identity, expm(-.08j * h_b)) @ expected
    projector = np.diag([1.] * 8 + [0.] * 8)
    local_projection = hb.operator(projector, source=a)
    instrument = hb.Instrument({"keep": local_projection, "rest": hb.identity(a) - local_projection})
    label, result = hb.measure(result, instrument, rng=Draws((0.,)))
    assert label == "keep"
    assert len(view(result, (a, b)).terms) <= 2
    expected = np.kron(projector, identity) @ expected
    expected /= np.linalg.norm(expected)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)
    result = hb.sample_evolution(result, model, .07, rng=Draws((1e-8,)))
    assert len(view(result, (a, b)).terms) <= 2
    expected, _ = diagonal_trajectory(drift, channels, expected, .07, Draws((1e-8,)))
    assert_allclose(hb.matrix(result).ravel(), expected, atol=3e-10)
