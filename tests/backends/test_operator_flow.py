import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from hilbera.algebra.linear import Ket, dag, harmonic, time_coefficient
from hilbera.algebra.spaces import HilbertSpace
from hilbera.backends import operator_flow
from hilbera.backends.operator_flow import OperatorFlow
from hilbera.dynamics.model import coherent, dissipator
from hilbera.numerics.coordinates import operator
from hilbera.numerics.lindblad import LindbladOperators


OPTIONS = dict(rtol=1e-10, atol=1e-12, max_step=None)


def space_of(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def op(space, values):
    return operator(values, source=space, target=space)


def flow_for(model, indices, *, silent=()):
    return OperatorFlow(LindbladOperators(model), indices, silent)


def unit(dim, row, column):
    value = np.zeros((dim, dim), dtype=complex)
    value[row, column] = 1
    return value


def direct_ivp(initial, start, duration, hamiltonian, channels, indices):
    dim = hamiltonian(start).shape[0]
    packed = np.zeros(dim**2, dtype=complex)
    packed[indices] = initial

    def rhs(time, flat):
        rho = flat.reshape((dim, dim), order="F")
        h = hamiltonian(time)
        out = -1j * (h @ rho - rho @ h)
        for collapse, recycle in channels:
            c = collapse(time)
            cd = c.conj().T
            loss = cd @ c
            out -= (loss @ rho + rho @ loss) / 2
            if recycle:
                out += c @ rho @ cd
        return out.ravel(order="F")

    reference = solve_ivp(rhs, (start, start + duration), packed, method="DOP853",
                          rtol=2e-13, atol=2e-15, max_step=0.025)
    assert reference.success
    return reference.y[indices, -1]


def test_static_complex_endpoint_on_permuted_full_coordinates():
    space = space_of(2)
    h = np.array([[0.2, -0.8j], [0.8j, -0.6]])
    c = np.array([[0.1j, 0.6], [0.2 + 0.3j, -0.5j]])
    half = op(space, np.triu(h, k=1) + np.diag(h.diagonal() / 2))
    model = coherent(half) + coherent(dag(half)) + dissipator(op(space, c))
    rho = np.array([[0.6, 0.15 + 0.2j], [0.15 - 0.2j, 0.4]])
    indices = np.array([3, 1, 0, 2])
    initial = rho.ravel(order="F")[indices]
    flow = flow_for(model, indices)
    actual = flow.apply(initial, 1.1, 0.73, **OPTIONS)
    expected = direct_ivp(initial, 1.1, 0.73, lambda _: h, [(lambda _: c, True)], indices)
    assert_allclose(actual, expected, atol=2e-12)
    endpoint = flow.matrix(-5.6, 0.73, **OPTIONS)
    assert endpoint is flow.matrix(3, 0.73, **{**OPTIONS, "max_step": 0.01})
    assert_allclose(endpoint @ initial, expected, atol=2e-12)
    assert_allclose(actual[[0, 2]].sum(), 1)


def test_silent_channel_keeps_its_loss_but_no_recycling():
    space = space_of(2)
    c = unit(2, 0, 1)
    first, second = dissipator(op(space, c)), dissipator(op(space, c))
    model = first + second
    initial = np.array([0, 1])
    selected = flow_for(model, [0, 3], silent=(0,))
    decay = np.exp(-1.4)
    assert_allclose(selected.apply(initial, 1, 0.7, **OPTIONS), [(1 - decay) / 2, decay])
    with pytest.raises(ValueError, match="collapse terms of the model"):
        flow_for(model, [0, 3], silent=(2,))


def test_static_leakage_is_checked_after_summing_and_omitting_recycling():
    space = space_of(2)
    c = dissipator(op(space, unit(2, 0, 1)))
    h = op(space, unit(2, 0, 1) + unit(2, 1, 0))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow_for(c, [3])
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow_for(coherent(h), [0, 3])
    flow = flow_for(c + coherent(h) + coherent(-h), [3], silent=(0,))
    assert_allclose(flow.matrix(0, 0.5, **OPTIONS), [[np.exp(-0.5)]])
    with pytest.raises(ValueError, match="distinct full density coordinates"):
        flow_for(c, [3, 3])


@pytest.mark.parametrize("backflow", [False, True])
def test_harmonic_feed_endpoint_with_transitive_static_paths(backflow, monkeypatch):
    dim = 5
    space = space_of(dim)
    omega = 18.2
    h = 0.7j * (unit(dim, 0, 1) - unit(dim, 1, 0)) + 0.65 * unit(dim, 2, 2)
    a, b = 0.8 * unit(dim, 0, 2), 0.6j * unit(dim, 1, 2)
    model = coherent(op(space, h)) + dissipator(op(space, a) + harmonic(omega) * op(space, b))
    # Ground feeds the spectator; a second decay prepares the optical source.
    jumps = [0.4 * unit(dim, 4, 1), 0.55 * unit(dim, 2, 3)]
    if backflow:
        jumps.append(0.7 * unit(dim, 3, 4))
    for jump in jumps:
        model += dissipator(op(space, jump))
    indices = np.array([0, 1, 5, 6, 12, 13, 17, 18, 24])
    initial = np.array([0.1, 0, 0, 0, 0.3, -0.13j, 0.13j, 0.5, 0.1])
    calls = []
    ivp = operator_flow.solve_ivp

    def spy(*args, **kwargs):
        calls.append(1)
        return ivp(*args, **kwargs)

    monkeypatch.setattr(operator_flow, "solve_ivp", spy)
    flow = flow_for(model, indices)
    channels = [(lambda t: a + np.exp(1j * omega * t) * b, True)]
    channels += [(lambda _, c=c: c, True) for c in jumps]
    for start in (-0.7, 0.32):
        reference = direct_ivp(initial, start, 0.76, lambda _: h, channels, indices)
        assert_allclose(flow.apply(initial, start, 0.76, **OPTIONS), reference, atol=3e-11)
        matrix = flow.matrix(start, 0.76, **OPTIONS)
        assert_allclose(matrix @ initial, reference, atol=3e-11)
        assert_allclose(flow.apply(np.eye(len(initial)), start, 0.76, **OPTIONS), matrix, atol=4e-11)
    assert bool(calls) == backflow
    if not backflow:
        assert sum(key[0] == "feed" for key in flow._cache) == 2


def test_harmonic_resonance_and_silent_recycling(monkeypatch):
    space = space_of(3)
    omega = 10000.0
    h = omega * unit(3, 0, 0)
    a, b = unit(3, 0, 2), unit(3, 1, 2)
    jump = dissipator(op(space, a) + harmonic(omega) * op(space, b))
    model = coherent(op(space, h)) + jump
    indices = np.array([0, 1, 3, 4, 8])

    def unexpected_ivp(*args, **kwargs):
        pytest.fail("resonant feed should use the block exponential")

    monkeypatch.setattr(operator_flow, "solve_ivp", unexpected_ivp)
    start, duration = 0.21, 0.72
    remaining = np.exp(-2 * duration)
    returned = (1 - remaining) / 2
    coherence = np.exp(-1j * omega * (start + duration)) * returned
    initial = np.array([0, 0, 0, 0, 1])
    flow = flow_for(model, indices)
    assert_allclose(flow.apply(initial, start, duration, **OPTIONS),
                    [returned, coherence.conjugate(), coherence, returned, remaining], atol=3e-12)
    silent = flow_for(model, indices, silent=(0,))
    assert_allclose(silent.apply(initial, start, duration, **OPTIONS), [0, 0, 0, 0, remaining])


def test_invalid_fourier_hamiltonian_and_layout_are_rejected():
    space = space_of(3)
    a, b = op(space, unit(3, 0, 2)), op(space, unit(3, 1, 2))
    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        flow_for(coherent(harmonic(3) * a), range(9))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow_for(dissipator(a + harmonic(3) * b), [0, 4, 8])


@pytest.mark.parametrize("recycle", [True, False])
def test_fourier_cross_terms_in_hamiltonian_and_loss(recycle):
    space = space_of(2)
    h = 0.4j * unit(2, 0, 1)
    c0, c1 = 0.7 * unit(2, 0, 0), 0.3j * unit(2, 0, 1)
    drive = harmonic(5) * op(space, h)
    jump = dissipator(harmonic(-4) * op(space, c0) + harmonic(3) * op(space, c1))
    model = coherent(drive) + coherent(dag(drive)) + jump
    indices = np.arange(4)
    flow = flow_for(model, indices, silent=() if recycle else (0,))
    initial = np.array([0.6, 0.1j, -0.1j, 0.4])
    start, duration = 0.31, 0.81

    def hamiltonian(t):
        rotating = h * np.exp(5j * t)
        return rotating + rotating.conj().T

    channels = [(lambda t: c0 * np.exp(-4j * t) + c1 * np.exp(3j * t), recycle)]
    expected = direct_ivp(initial, start, duration, hamiltonian, channels, indices)
    assert_allclose(flow.apply(initial, start, duration, **OPTIONS), expected, atol=3e-11)


def test_callable_endpoint_with_timed_loss_and_one_sided_clock():
    dim = 2
    space = space_of(dim)
    start, duration = -0.15, 0.8
    stop = start + duration
    seen = []

    def coefficient(t):
        assert start < t < stop
        seen.append(t)
        return np.exp(-0.2j * t) + t

    amplitude = time_coefficient(coefficient)
    h01, c01, c11 = unit(dim, 0, 1), 0.5 * unit(dim, 0, 1), 0.7j * unit(dim, 1, 1)
    h = amplitude * op(space, h01)
    jump = dissipator(op(space, c01) + amplitude * op(space, c11))
    model = coherent(h) + coherent(dag(h)) + jump
    flow = flow_for(model, range(4), silent=(0,))
    assert seen == []
    initial = np.array([0.2, 0.15j, -0.15j, 0.8])
    assert_array_equal(flow.apply(initial, start, 0, **OPTIONS), initial)
    assert_array_equal(flow.matrix(start, 0, **OPTIONS), np.eye(4))
    assert seen == []
    result = flow.apply(initial, start, duration, **OPTIONS)
    assert seen[0] == np.nextafter(start, stop)
    assert seen[-1] < stop

    def analytic(t):
        return np.exp(-0.2j * t) + t

    def hamiltonian(t):
        upper = analytic(t) * h01
        return upper + upper.conj().T

    expected = direct_ivp(initial, start, duration, hamiltonian,
                          [(lambda t: c01 + analytic(t) * c11, False)], np.arange(4))
    assert_allclose(result, expected, atol=2e-11)
    matrix = flow.matrix(start, duration, **OPTIONS)
    assert_allclose(matrix @ initial, expected, atol=2e-11)
    seen.clear()
    assert flow.matrix(start, duration, **OPTIONS) is matrix
    assert seen == []
    flow.matrix(start, duration, **{**OPTIONS, "max_step": 0.1})
    assert seen


def test_callback_checks_leakage_at_evaluation_time():
    space = space_of(2)
    h = op(space, unit(2, 0, 1) + unit(2, 1, 0))
    cancel = time_coefficient(lambda t: -1 if t < 1 else 0)
    flow = flow_for(coherent(h) + coherent(cancel * h), [0, 3])
    assert_array_equal(flow.matrix(0, 1, **OPTIONS), np.eye(2))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow.apply([1, 0], 1, 1, **OPTIONS)


def test_large_diagonal_action_does_not_materialize_dense_cache():
    dim = 60
    space = space_of(dim)
    coordinates = np.arange(dim**2).reshape((dim, dim), order="F")
    indices = np.concatenate((coordinates[:30, :30].ravel(order="F"),
                              coordinates[30:, 30:].ravel(order="F")))
    h = np.arange(dim) * 277.0
    flow = flow_for(coherent(op(space, np.diag(h))), indices)
    value = np.ones(1800)
    delta = h[indices % dim] - h[indices // dim]
    assert_allclose(flow.apply(value, 17.4, 2.1, **OPTIONS), np.exp(-2.1j * delta))
    assert not flow._cache


def test_dense_endpoint_cache_is_byte_bounded(monkeypatch):
    dim = 2
    space = space_of(dim)
    flow = flow_for(dissipator(op(space, unit(dim, 0, 1))), range(dim**2))
    monkeypatch.setattr(operator_flow, "_CACHE_BYTES", 4**2 * np.dtype(complex).itemsize)
    first = flow.matrix(0, 1, **OPTIONS)
    assert flow.matrix(1, 1, **OPTIONS) is first
    second = flow.matrix(1, 0.5, **OPTIONS)
    assert flow.matrix(0, 0.5, **OPTIONS) is second
    assert not np.shares_memory(flow.matrix(0, 1, **OPTIONS), first)

def test_dense_full_generator_can_apply_without_kronecker_matrices(monkeypatch):
    dim = 30
    space = space_of(dim)
    rng = np.random.default_rng(31)
    collapse = 0.07 * (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    h = np.diag(np.linspace(-0.2, 1.1, dim))
    model = coherent(op(space, h)) + dissipator(op(space, collapse))
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    value = np.outer(psi, psi.conj()).ravel(order="F")

    def no_kronecker(*args, **kwargs):
        pytest.fail("dense full evolution must not build a Kronecker generator")

    monkeypatch.setattr(operator_flow, "kron", no_kronecker)
    flow = flow_for(model, None)
    expected = direct_ivp(value, 0.2, 0.36, lambda _: h,
                          [(lambda _: collapse, True)], np.arange(dim**2))
    assert_allclose(flow.apply(value, 0.2, 0.36, **OPTIONS), expected, atol=7e-11)
