from math import pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    NATIVE, QUTIP, DensityOperator, HilbertSpace, Instrument, Ket, coherent, compile,
    dag, density, dissipator, evolve, evolve_once, identity, matrix, measure, time_coefficient,
)


@pytest.fixture(params=(QUTIP, NATIVE), ids=lambda backend: backend.name)
def backend(request):
    return request.param


def test_known_breakpoints_resolve_a_two_ns_pulse(backend):
    g, e = Ket(), Ket()
    S = HilbertSpace(g, e)
    x = g @ dag(e) + e @ dag(g)
    start, on, off = 2.0, 2.5, 2.502
    drive = time_coefficient(lambda t: pi / (2 * (off - on)) if on <= t < off else 0)
    model = compile(coherent(drive * x) + dissipator(identity(S)), backend=backend)
    end = evolve(g, model, 1.0, start=start, breakpoints=(on, off))
    assert_allclose(matrix(end), matrix(density(e)), atol=2e-9)

    shot = evolve_once(g, model, 1.0, start=start, breakpoints=(on, off), rng=np.random.default_rng(42))
    assert_allclose(matrix(density(shot)), matrix(density(e)), atol=2e-9)


def test_max_step_is_forwarded_and_output_is_reusable(backend):
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    times = []

    def amplitude(t):
        times.append(t)
        return 2 + np.sin(t)

    x = g @ dag(e) + e @ dag(g)
    model = compile(coherent(time_coefficient(amplitude) * x), backend=backend)
    assert not times
    middle = evolve(g, model, 0.5, max_step=0.02, rtol=5e-5)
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
    model = compile(dissipator(G - E), backend=backend)
    sampled = evolve_once(state, model, 1.0, rng=rng)
    assert isinstance(sampled, DensityOperator)
    assert sampled.space is S
    assert_allclose(matrix(sampled), np.eye(2) / 2, atol=1e-10)

    with pytest.raises(ValueError, match="different backend"):
        evolve(state, model, 1.0, backend=QUTIP if backend is NATIVE else NATIVE)
