"""Symbolic time boundaries, absolute phases and one continuous jump process."""

import math
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera import _core
from hilbera.numerics.execution import execution


class Draws:
    def __init__(self, values):
        self.values, self.count = tuple(values), 0

    def random(self):
        value = self.values[self.count]
        self.count += 1
        return value


def test_piecewise_half_open_intervals_default_composition_and_serialization():
    f = hb.piecewise((2, 3, hb.t + 4j), (-1, 0, 2), default=-3)
    g = hb.piecewise((-.5, 2.5, 3 * hb.t), default=1)
    combined = pickle.loads(pickle.dumps(f * g + f.conjugate()))
    for time in (-2, -1, -.5, 0, 2, 2.5, 3):
        first = 2 if -1 <= time < 0 else time + 4j if 2 <= time < 3 else -3
        second = 3 * time if -.5 <= time < 2.5 else 1
        assert hb.scalar_value(combined, time=time) == pytest.approx(first * second + first.conjugate())
    with pytest.raises(ValueError, match="supply time"):
        hb.scalar_value(f)
    with pytest.raises(ValueError, match="overlap"):
        hb.piecewise((0, 2, 1), (1, 3, 2))
    with pytest.raises(ValueError, match="start < end"):
        hb.piecewise((2, 2, 1))
    with pytest.raises(ValueError, match="finite"):
        hb.piecewise((0, math.inf, 1))
    assert hb.scalar_value(hb.piecewise(default=2j)) == 2j


def test_piecewise_evaluates_only_its_active_branch():
    def inactive(_):
        raise AssertionError("an inactive branch must not execute")

    value = hb.piecewise((1, 2, 1 / hb.t), (3, 4, hb.time_coefficient(inactive)), default=5)
    assert hb.scalar_value(value, time=0) == 5
    assert hb.scalar_value(value, time=1) == 1
    assert hb.scalar_value(hb.piecewise((0, 2, value), default=7), time=3.5) == 7


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-10), ("fp32", 4e-5)])
def test_native_two_ns_pulse_needs_no_step_or_breakpoint_hints(precision, tolerance):
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    start, on, off = 1234., 1234.3, 1234.302
    omega = math.pi / (2 * (off - on))
    gate = hb.piecewise((on, off, omega))
    h = gate * (g @ hb.dag(e) + e @ hb.dag(g))
    for initial in (g, hb.density(g)):
        result = hb.evolve(initial, hb.coherent(h), 1, start=start, precision=precision)
        expected = -1j * e if isinstance(initial, hb.Ket) else hb.density(e)
        assert_allclose(hb.matrix(result), hb.matrix(expected), atol=tolerance)
    channel = hb.evolution_map(hb.coherent(h), 1, start=start, space=space, precision=precision)
    assert_allclose(hb.matrix(channel @ hb.density(g)), hb.matrix(hb.density(e)), atol=tolerance)
    u = np.array([[0, -1j], [-1j, 0]])
    assert_allclose(hb.matrix(channel), np.kron(u.conj(), u), atol=tolerance)


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-9), ("fp32", 5e-5)])
def test_piecewise_harmonic_keeps_absolute_phase_and_local_frequency(precision, tolerance):
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    start, on, off, omega, amplitude = 19.2, 19.3, 19.9, 83., .7
    z = e @ hb.dag(e) - g @ hb.dag(g)
    # Two windows combine through ordinary scalar multiplication. Their
    # intersection determines the driven interval without user segmentation.
    f = hb.piecewise((on, off + .1, hb.cos(omega * hb.t)))
    f *= hb.piecewise((on - .1, off, amplitude))
    result = hb.evolve((g + e) / math.sqrt(2), hb.coherent(f * z), 1, start=start, precision=precision)
    angle = amplitude * (math.sin(omega * off) - math.sin(omega * on)) / omega
    expected = np.array([np.exp(1j * angle), np.exp(-1j * angle)]) / math.sqrt(2)
    assert_allclose(hb.matrix(result).ravel(), expected, atol=tolerance)


@pytest.mark.parametrize("precision,tolerance", [("fp64", 3e-10), ("fp32", 5e-5)])
@pytest.mark.parametrize("mixed", [False, True])
def test_piecewise_trajectory_keeps_threshold_channel_order_and_event_time(precision, tolerance, mixed):
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    start = 4.
    # One threshold crosses the second active interval: integrated rate is
    # .2 before the boundary and 4*(.35-.2) after it, giving total hazard .8.
    rate = hb.piecewise((start, start + .2, 1), (start + .2, start + .6, 2))
    channel = rate * hb.harmonic(7) * (g @ hb.dag(e))
    model = hb.dissipator(channel)
    stream, events = Draws((math.exp(-.8), .2, 1e-6)), []
    initial = hb.density(e) if mixed else e
    exe = execution("native", precision=precision)
    rtol, atol = exe.tolerances
    options = _core.EvolutionOptions(start, .8, rtol, atol, math.inf, [(start, .8)])
    native = _core.evolve_native(exe._native, initial._native_expression, model._native,
        options, not mixed, mixed, True, stream.random, lambda *event: events.append(event))
    from hilbera.algebra.linear import from_native
    result = from_native(native)
    assert stream.count == 3
    assert len(events) == 1
    assert events[0][0] == pytest.approx(start + .35, abs=tolerance)
    assert events[0][2] == 0
    expected = hb.density(g) if mixed else np.exp(7j * (start + .35)) * g
    assert_allclose(hb.matrix(result), hb.matrix(expected), atol=tolerance)


def test_manual_numerical_boundaries_do_not_redraw_survival():
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    model = hb.dissipator(g @ hb.dag(e))
    whole, partitioned = Draws((math.exp(-.7), .25, 1e-8)), Draws((math.exp(-.7), .25, 1e-8))
    a = hb.sample_evolution(e, model, 1, rng=whole)
    b = hb.sample_evolution(e, model, 1, breakpoints=(.1, .3, .5, .9), rng=partitioned)
    assert whole.count == partitioned.count == 3
    assert_allclose(hb.matrix(a), hb.matrix(b), atol=2e-12)


def test_piecewise_collective_jump_preserves_product_sum_and_joint_threshold():
    a = hb.HilbertSpace(*(hb.Ket() for _ in range(8)))
    b = hb.HilbertSpace(*(hb.Ket() for _ in range(9)))
    ga, ea = a.basis[:2]
    gb, eb = b.basis[:2]
    la, lb = ga @ hb.dag(ea), gb @ hb.dag(eb)
    coefficient = hb.piecewise((0, .1, 1), (.1, .5, math.sqrt(2)))
    model = hb.dissipator(coefficient * (la + lb) / math.sqrt(2))
    model += hb.dissipator(coefficient * (la - lb) / math.sqrt(2))
    # Ket insertion is an existing preparation map; no coordinate tensor is
    # needed to build this input or its entangled post-jump reference.
    initial = ea @ eb
    stream, events = Draws((math.exp(-.6), .2, 1e-7)), []
    exe = execution("native", precision="fp64")
    options = _core.EvolutionOptions(0, .7, 1e-9, 1e-11, math.inf, [(0, .7)])
    native = _core.evolve_native(exe._native, initial._native_expression, model._native,
        options, True, False, True, stream.random, lambda *event: events.append(event))
    from hilbera.algebra.linear import from_native
    result = from_native(native)
    expected = ((ga @ eb) + (ea @ gb)) / math.sqrt(2)
    assert stream.count == 3
    assert len(events) == 1
    assert events[0][0] == pytest.approx(.2, abs=3e-11)
    assert_allclose(hb.matrix(result), hb.matrix(expected), atol=3e-10)
    info = _core.state_storage_info(result._native_expression)
    assert info["resident_elements"] < initial.space.dim


def test_piecewise_no_jump_map_preserves_probability_weight():
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    coefficient = hb.piecewise((.2, .5, 2))
    model = hb.dissipator(coefficient * (g @ hb.dag(e)))
    branch = hb.evolution_map(model, .8, no_jump=0) @ hb.density(e)
    assert hb.trace(branch) == pytest.approx(math.exp(-1.2), abs=2e-11)
    assert_allclose(hb.matrix(branch), math.exp(-1.2) * hb.matrix(hb.density(e)), atol=2e-11)


def test_qutip_uses_native_boundaries_for_a_narrow_deterministic_pulse():
    pytest.importorskip("qutip")
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    on, off = .3, .302
    f = hb.piecewise((on, off, math.pi / (2 * (off - on))))
    model = hb.coherent(f * (g @ hb.dag(e) + e @ hb.dag(g)))
    result = hb.evolve(g, model, 1, backend="qutip")
    assert_allclose(hb.matrix(result), hb.matrix(-1j * e), atol=2e-9)
    branch = hb.evolution_map(model, 1, space=space, backend="qutip")
    assert_allclose(hb.matrix(branch @ hb.density(g)), hb.matrix(hb.density(e)), atol=2e-9)
    assert_allclose(hb.matrix(branch), np.kron(np.array([[0, 1j], [1j, 0]]), np.array([[0, -1j], [-1j, 0]])), atol=2e-9)
    stream = Draws(())
    with pytest.raises(NotImplementedError, match="one survival threshold"):
        hb.sample_evolution(e, model + hb.dissipator(g @ hb.dag(e)), 1, backend="qutip", rng=stream)
    assert stream.count == 0
