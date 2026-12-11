from math import pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    DensityOperator, HilbertSpace, Instrument, Ket, coherent,
    dag, density, dissipator, evolve, sample_evolution, identity, matrix, measure, piecewise, time_coefficient,
)
from hilbera.dynamics.backend import Backend


@pytest.fixture(params=("qutip", "native"))
def backend(request):
    return request.param


def test_known_breakpoints_resolve_a_two_ns_pulse(backend):
    g, e = Ket(), Ket()
    S = HilbertSpace(g, e)
    x = g @ dag(e) + e @ dag(g)
    start, on, off = 2.0, 2.5, 2.502
    drive = time_coefficient(lambda t: pi / (2 * (off - on)) if on <= t < off else 0)
    model = coherent(drive * x) + dissipator(identity(S))
    end = evolve(g, model, 1.0, start=start, breakpoints=(on, off), backend=backend)
    assert_allclose(matrix(end), matrix(density(e)), atol=2e-9)

    if backend == "qutip":
        with pytest.raises(NotImplementedError, match="one survival threshold"):
            sample_evolution(g, model, 1.0, start=start, breakpoints=(on, off),
                             rng=np.random.default_rng(42), backend=backend)
        # Coherent sampling has no waiting process and remains legal across
        # the same manual boundaries on an external backend.
        model = coherent(drive * x)
    shot = sample_evolution(g, model, 1.0, start=start, breakpoints=(on, off), rng=np.random.default_rng(42), backend=backend)
    assert_allclose(matrix(density(shot)), matrix(density(e)), atol=2e-9)


@pytest.mark.parametrize("timing", ["manual", "piecewise"])
@pytest.mark.parametrize("mixed", [False, True])
def test_external_segmented_sampling_rejects_before_factory_callbacks_or_rng(timing, mixed):
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    touched = []

    def coefficient(_):
        touched.append("coefficient")
        return 1

    def prepare(*args, **kwargs):
        touched.append("factory")
        raise AssertionError("an unsupported trajectory must not prepare its backend")

    class RNG:
        def random(self):
            touched.append("rng")
            return .25

    drive = time_coefficient(coefficient)
    if timing == "piecewise":
        drive = piecewise((4.2, 4.6, drive))
    options = {"breakpoints": (4.2, 4.6)} if timing == "manual" else {}
    model = coherent(drive * (e @ dag(e))) + dissipator(g @ dag(e))
    state = density(e) if mixed else e
    with pytest.raises(NotImplementedError, match="one survival threshold"):
        sample_evolution(state, model, 1, start=4, rng=RNG(),
                         backend=Backend("unprepared external sampler", prepare), **options)
    assert touched == []


@pytest.mark.parametrize("duration", [0, .2])
@pytest.mark.parametrize("mixed", [False, True])
def test_external_unsegmented_sampling_and_zero_duration_keep_their_contract(duration, mixed):
    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    prepared, sampled, draws = [], [], []

    class RNG:
        def random(self):
            draws.append(.25)
            return .25

    class Prepared:
        def once(self, state, start, duration, *, rng, mixed, **options):
            sampled.append((start, duration, mixed))
            rng.random()
            return state

    def prepare(bound, *, execution):
        prepared.append(bound.space)
        return Prepared()

    # Identity jumps leave either state unchanged. The no-event draw .25 is
    # below exp(-.2), so this minimal adapter has the expected physical output.
    model = dissipator(identity(space))
    state = .4*density(g) + .6*density(e) if mixed else e
    result = sample_evolution(state, model, duration, start=3, rng=RNG(),
                              backend=Backend("one-interval external sampler", prepare))
    assert prepared == [space]
    assert sampled == ([(3, .2, mixed)] if duration else [])
    assert draws == ([.25] if duration else [])
    assert isinstance(result, DensityOperator if mixed else Ket)
    assert_allclose(matrix(result), matrix(state), atol=2e-14)


def test_max_step_is_forwarded_and_output_is_reusable(backend):
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    times = []

    def amplitude(t):
        times.append(t)
        return 2 + np.sin(t)

    x = g @ dag(e) + e @ dag(g)
    model = coherent(time_coefficient(amplitude) * x)
    assert not times
    middle = evolve(g, model, 0.5, max_step=0.02, rtol=5e-5, backend=backend)
    assert max(np.diff(np.unique(times))) <= 0.02000001
    end = evolve(middle, model, 0.5, start=0.5, max_step=0.02, rtol=5e-5)
    angle = 3 - np.cos(1)
    expected = np.cos(angle) * g - 1j * np.sin(angle) * e
    assert_allclose(matrix(end), matrix(expected), atol=1e-6)
    assert_allclose(np.vdot(matrix(end), matrix(end)), 1, atol=1e-14)


def test_sampled_coarse_measurement_can_continue_as_mixed(backend):
    g, e = Ket(), Ket()
    S = HilbertSpace(g, e)
    G, E = g @ dag(g), e @ dag(e)
    coarse = Instrument({0: (G, E)})
    rng = np.random.default_rng(19)
    _, state = measure((g + e) / sqrt(2), coarse, rng=rng)
    assert isinstance(state, DensityOperator)
    model = dissipator(G - E)
    sampled = sample_evolution(state, model, 1.0, rng=rng, backend=backend)
    assert isinstance(sampled, DensityOperator)
    assert sampled.space is S
    assert_allclose(matrix(sampled), np.eye(2) / 2, atol=1e-10)

    continued = evolve(sampled, model, 1.0, backend="qutip" if backend == "native" else "native")
    assert_allclose(matrix(continued), np.eye(2) / 2, atol=1e-10)
