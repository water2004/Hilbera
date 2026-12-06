import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import diags

import hilbera as hb


@pytest.fixture(params=[("native", "fp64"), ("native", "fp32"), ("cuda", "fp64"), ("cuda", "fp32")])
def environment(request):
    backend, precision = request.param
    try:
        hb.configure(backend=backend, precision=precision, seed=24)
    except RuntimeError as error:
        if backend == "cuda" and "this Hilbera build has no CUDA backend" in str(error):
            pytest.skip(str(error))
        if backend == "cuda" and ("no CUDA-capable device" in str(error) or "insufficient" in str(error)):
            pytest.skip(str(error))
        raise
    yield backend, precision
    hb.configure()


def test_symbolic_clock_and_gaussian_on_both_precisions(environment):
    _, precision = environment
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    X = g @ hb.dag(e) + e @ hb.dag(g)
    start, duration, sigma, omega, phi = 21004.3, 0.6, 0.13, 9.2, 0.7
    time = hb.t - start
    model = hb.coherent((hb.exp(-((time - 0.3) / sigma)**2 / 2) + 0.3 * hb.cos(omega * time + phi)) * X)
    end = hb.evolve(g, model, duration, start=start, max_step=0.025)
    gaussian_area = math.sqrt(2 * math.pi) * sigma * math.erf(0.3 / (math.sqrt(2) * sigma))
    angle = gaussian_area + 0.3 * (math.sin(omega * duration + phi) - math.sin(phi)) / omega
    expected = [[math.cos(angle)], [-1j * math.sin(angle)]]
    actual = hb.matrix(end)
    dtype = np.complex64 if precision == "fp32" else np.complex128
    assert actual.dtype == dtype
    assert_allclose(actual, expected, rtol=0, atol=2e-5 if precision == "fp32" else 3e-9)


def test_sparse_ladder_matches_poisson_populations(environment):
    _, precision = environment
    d = 19
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(d)))
    L = hb.operator(diags([np.ones(d - 1)], [1], format="csr"), source=space, target=space)
    model = hb.dissipator(L)
    duration = 0.4
    initial = space.basis[-1]
    expected = np.array([math.exp(-duration) * duration**j / math.factorial(j) for j in range(d)][::-1])
    assert_allclose(hb.matrix(L @ initial), hb.matrix(space.basis[-2]))
    evolved = hb.evolve(initial, model, duration)
    assert_allclose(hb.matrix(evolved), np.diag(expected), atol=2e-6 if precision == "fp32" else 2e-11)
    quiet = hb.evolution_map(model, duration, no_jump=(L,))
    assert_allclose(hb.trace(quiet @ hb.density(initial)), math.exp(-duration),
                    atol=2e-6 if precision == "fp32" else 2e-11)


def test_trajectory_and_measurement_share_a_continuing_stream(environment):
    backend, precision = environment
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    P, Q = g @ hb.dag(g), e @ hb.dag(e)
    model = hb.dissipator(g @ hb.dag(e))
    instrument = hb.Instrument({0: [P], 1: [Q]})
    plus = (g + e) / math.sqrt(2)

    def outcomes():
        values = []
        for _ in range(14):
            state = hb.evolve_once(e, model, 0.16)
            values.append((hb.measure(state, instrument)[0], hb.measure(plus, instrument)[0]))
        return values

    first = outcomes()
    hb.configure(backend=backend, precision=precision, seed=24)
    hb.compile(model)
    second = outcomes()
    assert first == second
    assert {b for _, b in first} == {0, 1}


def test_continuation_does_not_download_state(environment, monkeypatch):
    from hilbera._core import Runtime

    _, precision = environment
    g, e, vac, photon = hb.Ket(), hb.Ket(), hb.Ket(), hb.Ket()
    matter, field = hb.HilbertSpace(g, e), hb.HilbertSpace(vac, photon)
    X = g @ hb.dag(e) + e @ hb.dag(g)
    stage = hb.coherent(hb.exp(-hb.t**2) * X)
    emit = hb.dissipator((g @ hb.dag(e)) & (photon @ hb.dag(vac)))
    instrument = hb.Instrument({0: [hb.dag(vac)], 1: [hb.dag(photon)]})
    click = hb.instrument_map(instrument, 1)
    U = hb.at_time((g @ hb.dag(g)) + hb.exp(1j * hb.t) * (e @ hb.dag(e)), 0.3)

    def forbidden(*_):
        pytest.fail("a device-to-host array copy occurred during the protocol")

    with monkeypatch.context() as m:
        m.setattr(Runtime, "download", forbidden)
        state = hb.evolve_once(e, stage, 0.1)
        joint = (U @ state) & vac
        unconditional = hb.evolve(joint, emit, 0.3)
        weighted = click @ unconditional
        p = hb.trace(weighted)
        assert 0.2 < p.real < 0.3
        measured, state = hb.measure(joint, instrument)
        assert measured == 0 and state.space == matter
        final = hb.evolve_once(state, stage, 0.1, start=0.4)
        reduced = hb.partial_trace(unconditional, over=field)
        assert hb.trace(reduced).real == pytest.approx(1, abs=2e-6)
        hb.synchronize()
    assert hb.matrix(final).dtype == (np.complex64 if precision == "fp32" else np.complex128)


def test_precision_and_device_switch_do_not_move_existing_state(environment):
    backend, precision = environment
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    X = g @ hb.dag(e) + e @ hb.dag(g)
    model = hb.coherent(X)
    state = hb.evolve(g, model, 0.25)
    before = hb.matrix(state)
    destination = "fp64" if precision == "fp32" else "fp32"
    hb.configure(backend="native", precision=destination)
    assert_array_equal(hb.matrix(state), before)
    with pytest.raises(ValueError, match="use transfer"):
        hb.evolve(state, model, 0.25)
    converted = hb.transfer(state)
    end = hb.evolve(converted, model, 0.25, start=0.25)
    assert_allclose(hb.matrix(end), [[math.cos(0.5)], [-1j * math.sin(0.5)]], atol=4e-6)

    if backend == "cuda":
        hb.configure(backend="cuda", precision=precision)
        with pytest.raises(ValueError, match="CUDA does not evaluate Python time callbacks"):
            hb.compile(hb.coherent(hb.time_coefficient(lambda t: t) * X))
