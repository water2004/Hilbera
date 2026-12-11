"""Exact compact kets and product-sum trajectories against independent arrays."""

from math import exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import hilbera as hb
from hilbera.backends.structured_ket import try_factor_trajectory
from hilbera.dynamics.preparation import prepare_dynamics
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms
from hilbera.numerics.lowering import lowerer
from hilbera.numerics.resident import CoordinateData


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


class Draws:
    def __init__(self, values):
        self.values, self.count = tuple(values), 0

    def random(self):
        value = self.values[self.count]
        self.count += 1
        return value


def _reference(h, channels, initial, start, duration, draws):
    """Full complex amplitudes, DOP853 and a norm event; no Hilbera plans."""
    state = np.asarray(initial, complex)
    end, current, events = start + duration, start, []
    while current < end:
        threshold = draws.random() * np.vdot(state, state).real

        def rhs(time, value):
            operators = channels(time)
            drift = -1j * h(time) - .5 * sum(op.conj().T @ op for op in operators)
            return drift @ value

        def crossing(time, value):
            return np.vdot(value, value).real - threshold

        crossing.terminal, crossing.direction = True, -1
        solved = solve_ivp(rhs, (current, end), state, events=crossing,
                           method="DOP853", rtol=3e-13, atol=1e-15)
        assert solved.success
        state, current = solved.y[:, -1], solved.t[-1]
        if not solved.t_events[0].size:
            return state / np.linalg.norm(state), events
        amplitudes = [operator @ state for operator in channels(current)]
        weights = [np.vdot(value, value).real for value in amplitudes]
        selected = np.searchsorted(np.cumsum(weights), draws.random() * sum(weights), side="right")
        events.append((current, weights, selected))
        state = amplitudes[selected] / sqrt(weights[selected])
    return state, events


@pytest.mark.parametrize("precision,tol", [("fp64", 2e-10), ("fp32", 4e-5)])
@pytest.mark.parametrize("opaque", [False, True])
def test_compact_ket_integrates_actual_two_coordinates_then_expands(precision, tol, opaque):
    space = _space(11)
    a, b, c = (space.basis[i] for i in (1, 5, 9))
    coefficient = hb.time_coefficient(lambda t: t) if opaque else hb.t
    model = hb.coherent(coefficient * (a @ hb.dag(b) + b @ hb.dag(a)))
    first = hb.evolve(a, model, .6, precision=precision)
    values = first._expression.args[1]
    assert isinstance(values, CoordinateData)
    assert values.values.rows == values.size == 2
    expected = np.zeros(11, complex)
    expected[1], expected[5] = np.cos(.18), -1j * np.sin(.18)
    assert_allclose(hb.matrix(first)[:, 0], expected, atol=tol)
    second_model = hb.coherent(.8 * (b @ hb.dag(c) + c @ hb.dag(b)))
    second = hb.evolve(first, second_model, .3)
    assert second._expression.args[1].values.rows == 3
    matrix = np.zeros((11, 11), complex)
    matrix[5, 9] = matrix[9, 5] = .8
    assert_allclose(hb.matrix(second)[:, 0], expm(-.3j * matrix) @ expected, atol=tol)


def test_compact_trajectory_retains_jump_outside_current_waiting_support():
    space = _space(9)
    g, a, b = (space.basis[i] for i in (1, 4, 8))
    channel = g @ hb.dag(a) + 1j * (g @ hb.dag(b))
    model = hb.dissipator(channel)
    # L†L connects the two input states even before the first jump. The
    # original L subsequently leaves that waiting-only subspace for g.
    samples = (.7, .3, 1e-5)
    stream = Draws(samples)
    out = hb.sample_evolution(a, model, 1, rng=stream)
    assert isinstance(out._expression.args[1], CoordinateData)
    assert out._expression.args[1].values.rows == 3
    assert stream.count == 3
    assert_allclose(hb.matrix(out), hb.matrix(g), atol=2e-10)
    prepared = prepare_dynamics(model, space, execution())
    assert prepared.generator.full.restricted((4, 8)) is None


def _emitters(n=16, *, timed=False, imbalance=1):
    a, b = _space(n), _space(n)
    ga, ea = a.basis[:2]
    gb, eb = b.basis[:2]
    la, lb = ga @ hb.dag(ea), gb @ hb.dag(eb)
    if timed:
        h = (.3 * hb.cos(3 * hb.t) * (la + hb.dag(la)) + .2 * (ea @ hb.dag(ea)) +
             .4 * hb.cos(5 * hb.t) * (lb + hb.dag(lb)) + .15 * (eb @ hb.dag(eb)))
        x, y = hb.harmonic(7) * la, hb.harmonic(11) * lb
    else:
        h = .2 * (ea @ hb.dag(ea)) + .15 * (eb @ hb.dag(eb))
        x, y = la, 1j * lb
    model = hb.coherent(h) + hb.dissipator((x+y)/sqrt(2)) + hb.dissipator(imbalance*(x-y)/sqrt(2))
    return a, b, model, hb.joint(ea, eb)


def test_collective_jump_retains_exact_relative_phase_and_gram_cross_terms():
    a, b, model, initial = _emitters()
    stream, events = Draws((exp(-.2), .2, 1e-5)), []
    prepared = prepare_dynamics(model, initial.space, execution())
    result = try_factor_trajectory(initial, prepared, ((0, .3),),
                                  dict(rtol=None, atol=None, max_step=None), stream,
                                  observe=lambda *event: events.append(event))
    # Once the local safe supports are combined, four joint coordinates are
    # cheaper than two products of two two-component factors.
    assert isinstance(result._expression.args[1], CoordinateData)
    assert result._expression.args[1].size == 4 < initial.space.dim
    assert stream.count == 3
    assert events[0][0] == pytest.approx(.1, abs=3e-12)
    assert_allclose(events[0][1], [exp(-.2), exp(-.2)], atol=3e-12)
    ga, ea = a.basis[:2]
    gb, eb = b.basis[:2]
    expected = np.exp(-.035j) * (np.exp(-.03j) * (hb.joint(ga, eb)) +
                                1j * np.exp(-.04j) * (hb.joint(ea, gb))) / sqrt(2)
    assert_allclose(hb.matrix(result), hb.matrix(expected), atol=3e-11)
    continued = hb.evolve(result, hb.coherent(.7 * (ea @ hb.dag(ea))), .2)
    assert continued._expression.args[1].size == 4
    assert_allclose(hb.matrix(continued), hb.matrix(expected -
                    (1-np.exp(-.14j))*1j*np.exp(-.075j)*(hb.joint(ea, gb))/sqrt(2)), atol=3e-11)
    # After this first plus jump, the minus collective channel is dark only
    # when the local phases agree. Treating term weights classically would
    # predict a nonzero second minus rate even in the equal-phase model.
    zero_h = hb.dissipator((ga@hb.dag(ea)+gb@hb.dag(eb))/sqrt(2))
    zero_h += hb.dissipator((ga@hb.dag(ea)-gb@hb.dag(eb))/sqrt(2))
    stream2, events2 = Draws((exp(-.2), .2, exp(-.1), .99, 1e-5)), []
    result2 = try_factor_trajectory(initial, prepare_dynamics(zero_h, initial.space, execution()), ((0, .5),),
                                   dict(rtol=None, atol=None, max_step=None), stream2,
                                   observe=lambda *event: events2.append(event))
    assert events2[1][1][1] == pytest.approx(0, abs=3e-14)
    assert events2[1][2] == 0
    assert stream2.count == 5
    assert_allclose(hb.matrix(result2), hb.matrix(hb.joint(ga, gb)), atol=3e-11)


def test_rank_growth_falls_back_inside_same_joint_sampling_loop():
    a, b, model, initial = _emitters(4)
    stream, events = Draws((exp(-.2), .1, exp(-.1), .1, 1e-5)), []
    result = try_factor_trajectory(initial, prepare_dynamics(model, initial.space, execution()), ((0, .5),),
                                  dict(rtol=None, atol=None, max_step=None), stream,
                                  observe=lambda *event: events.append(event))
    assert stream.count == 5
    assert len(events) == 2
    assert result._expression.operation == "buffer"
    assert_allclose(np.abs(hb.matrix(result)), hb.matrix(hb.joint(a.basis[0], b.basis[0])), atol=2e-11)


def test_compact_continuation_reuses_the_proved_product_waiting_flow():
    a, b, model, initial = _emitters(16)
    prepared = hb._core.prepare_native(execution()._native, model._native, initial.space._native)
    first_draws = (exp(-.2), .2, 1e-5)
    first_stream = Draws(first_draws)
    first = hb.sample_evolution(initial, model, .3, rng=first_stream)
    assert first._expression.operation == "buffer"
    assert first_stream.count == 3
    # The representation change must keep the same already proved waiting
    # action on canonical (g,g),(g,e),(e,g),(e,e) coordinates.
    compact = prepared.full.restricted((0, 1, 16, 17))
    assert compact is not None and compact.waiting(.2) is not None
    l = np.array([[0, 1], [0, 0]], complex)
    eye = np.eye(2)
    h = np.diag([0, .15, .2, .35])
    channels = ((np.kron(l, eye)+1j*np.kron(eye, l))/sqrt(2),
                (np.kron(l, eye)-1j*np.kron(eye, l))/sqrt(2))
    reference, _ = _reference(lambda t: h, lambda t: channels, [0, 0, 0, 1], 0, .3, Draws(first_draws))
    next_draws = (exp(-.1), .2, 1e-5)
    next_stream = Draws(next_draws)
    result = hb.sample_evolution(first, model, .2, start=.3, rng=next_stream)
    expected_stream = Draws(next_draws)
    expected, _ = _reference(lambda t: h, lambda t: channels, reference, .3, .2, expected_stream)
    assert next_stream.count == expected_stream.count == 3
    assert_allclose(hb.matrix(result)[[0, 1, 16, 17], 0], expected, atol=3e-11)


@pytest.mark.parametrize("imbalance", [1, .7])
def test_timed_collective_difference_modes_match_independent_event_reference(imbalance):
    a, b, model, initial = _emitters(12, timed=True, imbalance=imbalance)
    small_l = np.array([[0, 1], [0, 0]], complex)
    x, z, eye = small_l+small_l.conj().T, np.diag([0, 1]), np.eye(2)

    def h(time):
        return np.kron(.3*np.cos(3*time)*x+.2*z, eye) + np.kron(eye, .4*np.cos(5*time)*x+.15*z)

    def channels(time):
        left = np.exp(7j*time)*np.kron(small_l, eye)
        right = np.exp(11j*time)*np.kron(eye, small_l)
        return ((left+right)/sqrt(2), imbalance*(left-right)/sqrt(2))

    draws = (.7, .25, 1e-5)
    reference, events = _reference(h, channels, [0, 0, 0, 1], .17, .3, Draws(draws))
    prepared = prepare_dynamics(model, initial.space, execution())
    if imbalance == 1:
        assert len(prepared.generator.full.factor_modes) == 2
        stream, actual_events = Draws(draws), []
        actual = try_factor_trajectory(initial, prepared, ((.17, .3),),
                                      dict(rtol=None, atol=None, max_step=None), stream,
                                      observe=lambda *event: actual_events.append(event))
        assert_allclose(actual_events[0][0], events[0][0], atol=2e-10)
        assert_allclose(actual_events[0][1], events[0][1], atol=2e-10)
        assert actual_events[0][2] == events[0][2]
    else:
        assert not prepared.generator.full.factor_modes
        stream = Draws(draws)
        actual = hb.sample_evolution(initial, model, .3, start=.17, rng=stream)
    assert stream.count == 3
    assert_allclose(hb.matrix(actual)[[0, 1, 12, 13], 0], reference, atol=4e-9)


def test_timed_product_waiting_preserves_user_step_limits_and_joint_rng():
    a, b, model, initial = _emitters(12, timed=True)
    lower = np.array([[0, 1], [0, 0]], complex)
    x, excited, identity = lower + lower.conj().T, np.diag([0, 1]), np.eye(2)

    def h(time):
        return (np.kron(.3*np.cos(3*time)*x + .2*excited, identity) +
                np.kron(identity, .4*np.cos(5*time)*x + .15*excited))

    def channels(time):
        left = np.exp(7j*time)*np.kron(lower, identity)
        right = np.exp(11j*time)*np.kron(identity, lower)
        return ((left + right)/sqrt(2), (left - right)/sqrt(2))

    samples = (.7, .25, 1e-5)
    reference_stream = Draws(samples)
    reference, _ = _reference(h, channels, [0, 0, 0, 1], .17, .3, reference_stream)
    for max_step in (None, 1., .01):
        # The first two use the proved local Fourier bounds; a tighter user
        # bound must still reach every local flow and the same joint event.
        stream = Draws(samples)
        result = hb.sample_evolution(initial, model, .3, start=.17, max_step=max_step,
                                     rtol=1e-9, atol=1e-11, rng=stream)
        assert stream.count == reference_stream.count == 3
        assert_allclose(hb.matrix(result)[[0, 1, 12, 13], 0], reference, atol=4e-9)


def test_general_entangled_input_uses_timed_product_wait_without_factor_state_assumption():
    a, b, model, _ = _emitters(3, timed=True)
    state = (hb.joint(a.basis[0], b.basis[1])) + .7j*(hb.joint(a.basis[1], b.basis[0]))
    state = hb.ket(hb.matrix(state)/sqrt(1.49), space=a & b)
    prepared, exe = prepare_dynamics(model, state.space, execution()), execution()
    events, stream = [], Draws((.9, .2, 1e-5))
    from hilbera.backends.native_generator import solver_options

    kernel = prepared.generator.full
    assert len(kernel.factor_modes) == 2
    native = kernel.core.once(lowerer(exe)(state._expression),
                             solver_options(exe, .23, .31, None, None, None, timed=True), False,
                             stream.random, kernel.waiting(.31), lambda *event: events.append(event))
    dense_reference = kernel.core.once(lowerer(exe)(state._expression),
                                      solver_options(exe, .23, .31, None, None, .01, timed=True), False,
                                      Draws((.9, .2, 1e-5)).random, None)
    assert_allclose(np.frombuffer(exe.runtime.download(native), dtype=np.complex128),
                    np.frombuffer(exe.runtime.download(dense_reference), dtype=np.complex128), atol=8e-9)
    assert len(events) == 1


def test_fp32_keeps_joint_event_precision_protection():
    a, b, model, initial = _emitters(4)
    exe = execution(precision="fp32")
    prepared = prepare_dynamics(model, initial.space, exe)
    assert not prepared.generator.full.factor_modes
    assert try_factor_trajectory(initial, prepared, ((0, .3),),
                                 dict(rtol=None, atol=None, max_step=None), Draws((.7, .2, 1e-5))) is None
    actual = hb.sample_evolution(initial, model, .3, precision="fp32", rng=Draws((.7, .2, 1e-5)))
    reference = hb.sample_evolution(initial, model, .3, precision="fp64", rng=Draws((.7, .2, 1e-5)))
    assert_allclose(hb.matrix(actual), hb.matrix(reference), atol=3e-5)


def test_product_trajectory_retains_compact_local_factors_and_exact_two_term_state():
    a, b = _space(64), _space(64)
    local = 16
    coefficient = np.exp(.31j*np.arange(local)) / sqrt(local)
    initial_local = np.zeros(64, complex)
    initial_local[:local] = coefficient
    initial = hb.joint(hb.ket(initial_local, space=a), hb.ket(initial_local.conjugate(), space=b))
    h = np.diag(np.linspace(0, .6, local))
    l = np.zeros((local, local), complex)
    l[0, 1:] = 1/sqrt(local-1)
    full_h, full_l = np.zeros((64,64), complex), np.zeros((64,64), complex)
    full_h[:local,:local], full_l[:local,:local] = h, l
    ha, hb_local = hb.operator(full_h, source=a, target=a), hb.operator(.7*full_h, source=b, target=b)
    la, lb = hb.operator(full_l, source=a, target=a), hb.operator(full_l, source=b, target=b)
    model = hb.coherent(ha+hb_local) + hb.dissipator((la+1j*lb)/sqrt(2)) + hb.dissipator((la-1j*lb)/sqrt(2))
    ga, gb = -1j*h-.5*l.conj().T@l, -.7j*h-.5*l.conj().T@l
    delay, duration = .13, .4
    ua, ub = expm(delay*ga)@coefficient, expm(delay*gb)@coefficient.conjugate()
    threshold = np.vdot(ua,ua).real*np.vdot(ub,ub).real
    before = np.kron(ua,ub)
    jump = (np.kron(l,np.eye(local))+1j*np.kron(np.eye(local),l))/sqrt(2)
    expected = jump@before
    expected /= np.linalg.norm(expected)
    expected = np.kron(expm((duration-delay)*ga),expm((duration-delay)*gb))@expected
    expected /= np.linalg.norm(expected)
    stream, events = Draws((threshold,0.,1e-8)), []
    result = try_factor_trajectory(initial, prepare_dynamics(model,initial.space,execution()), ((0,duration),),
                                  dict(rtol=None,atol=None,max_step=None),stream,
                                  observe=lambda *event: events.append(event))
    view = product_terms(result._expression)
    assert len(view.terms) == 2
    assert view.elements == 64
    assert all(isinstance(part.args[1],CoordinateData) and part.args[1].values.rows == 16
               for _,parts in view.terms for part in parts)
    assert events[0][0] == pytest.approx(delay,abs=2e-10)
    assert stream.count == 3
    positions = [i*64+j for i in range(local) for j in range(local)]
    assert_allclose(hb.matrix(result)[positions,0],expected,atol=3e-10)


def test_factor_proof_does_not_use_rounded_cross_loss_cancellation_or_underflow():
    a,b = _space(2),_space(2)
    la,lb = a.basis[0]@hb.dag(a.basis[1]),b.basis[0]@hb.dag(b.basis[1])
    model = hb.dissipator(1e8*(la+lb))+hb.dissipator(la+lb)+hb.dissipator(1e8*(la-lb))
    kernel = prepare_dynamics(model,a&b,execution()).generator.full
    # The three cross coefficients are 1e16 + 1 - 1e16. A floating
    # accumulation loses the middle term, but the exact drift is coupled.
    assert not kernel.factor_modes
    tiny = prepare_dynamics(hb.dissipator(1e-200*(la+lb)),a&b,execution()).generator.full
    assert not tiny.factor_modes


def test_waiting_band_uses_the_same_exact_cross_loss_certificate():
    space = _space(3)
    ground, a, b = space.basis
    left, right = ground@hb.dag(a), hb.harmonic(913)*(ground@hb.dag(b))
    phase = hb.harmonic(913)
    models = (
        hb.dissipator(1e8*(left+right))+hb.dissipator(left+right)+hb.dissipator(1e8*(left-right)),
        hb.dissipator(1e-200*(left+right)),
        hb.dissipator(hb.exp(.1)*(left+right)),
        hb.dissipator((1+(1e16*phase+phase-1e16*phase))*left),
    )
    for model in models:
        kernel = prepare_dynamics(model, space, execution()).generator.full
        # Floating loss construction either erases the nonzero fast cross
        # coefficient or cannot certify it. Neither permits a constant wait.
        assert kernel.static_drift is None
        assert kernel.waiting_frequency == 913
    balanced = hb.dissipator(left+right)+hb.dissipator(left-right)
    kernel = prepare_dynamics(balanced, space, execution()).generator.full
    assert kernel.static_drift is not None
    assert kernel.waiting_frequency == 0
    # Integer Fourier powers use the same exact domain on every supported
    # Python version, including versions before Fraction.is_integer exists.
    powered = prepare_dynamics(hb.dissipator((1+hb.harmonic(913))**2*left),
                               space, execution()).generator.full
    assert powered.structure.exact_drift_modes is not None
    assert powered.waiting_frequency == 1826


@pytest.mark.parametrize("opaque", [False, True])
def test_independent_nonfourier_nojump_keeps_absolute_time_and_native_event(opaque):
    a,b = _space(10),_space(10)
    ga,ea = a.basis[:2]
    gb,eb = b.basis[:2]
    la,lb = ga@hb.dag(ea),gb@hb.dag(eb)
    control = {"scale":1.}
    envelope = (abs(hb.time_coefficient(lambda t: control["scale"]*(1+.2*t))) if opaque
                else 1+.2*hb.t)
    h = (.3*envelope*(la+hb.dag(la))+.2*hb.t**2*(ea@hb.dag(ea)) +
         .4*(1-.1*hb.t)*(lb+hb.dag(lb))+.15*hb.t*(eb@hb.dag(eb)))
    model = hb.coherent(h)+hb.dissipator((.7+.2*hb.t)*la)+hb.dissipator((.6+.1*hb.t**2)*lb)
    initial = hb.joint(ea, eb)
    prepared = prepare_dynamics(model,initial.space,execution())
    assert not prepared.generator.full.factor_modes
    assert len(prepared.generator.full.callback_factors) == 2
    l=np.array([[0,1],[0,0]],complex)
    x,z,eye=l+l.conj().T,np.diag([0,1]),np.eye(2)

    def h_reference(t):
        return (np.kron(.3*control["scale"]*(1+.2*t)*x+.2*t*t*z,eye)+
                np.kron(eye,.4*(1-.1*t)*x+.15*t*z))

    def channels(t):
        return ((.7+.2*t)*np.kron(l,eye),(.6+.1*t*t)*np.kron(eye,l))

    for scale in ((1.,1.4) if opaque else (1.,)):
        control["scale"]=scale
        values=(.8,.25,1e-6)
        expected,events=_reference(h_reference,channels,[0,0,0,1],.17,.6,Draws(values))
        actual_events=[]
        result=try_factor_trajectory(initial,prepared,((.17,.6),),
                                     dict(rtol=1e-10,atol=1e-12,max_step=.05),Draws(values),
                                     observe=lambda *event:actual_events.append(event))
        view = product_terms(result._expression)
        assert view is not None and len(view.groups) == 2
        assert hb._core.state_storage_info(result._native_expression)["resident_elements"] == 4
        assert_allclose(actual_events[0][0],events[0][0],atol=2e-9)
        assert_allclose(actual_events[0][1],events[0][1],atol=2e-9)
        assert_allclose(hb.matrix(result)[[0,1,10,11],0],expected,atol=2e-9)
