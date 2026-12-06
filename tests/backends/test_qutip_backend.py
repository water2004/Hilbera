import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytest.importorskip("qutip")

from hilbera import HilbertSpace, Ket, OperatorSpace, coherent, dag, dissipator, identity, time_coefficient
from hilbera.backends.qutip import prepare


OPTIONS = dict(rtol=1e-10, atol=1e-12, max_step=0.1)


def test_static_hamiltonian_is_checked_as_a_sum_in_flat_coordinate_order():
    g, e, n0, n1 = (Ket() for _ in range(4))
    optical = HilbertSpace(g) | HilbertSpace(e)
    spin = HilbertSpace(n0, n1)
    transfer = ((optical.left @ g) @ dag(optical.right @ e)) & identity(spin)

    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        prepare(coherent(transfer))

    backend = prepare(coherent(transfer) + coherent(dag(transfer)))
    state = np.array([1, 2j, 0, 0]) / np.sqrt(5)
    result = backend.coherent(state, -2.0, -2.0 + np.pi / 2, **OPTIONS)
    assert_allclose(result, np.array([0, 0, -1j, 2]) / np.sqrt(5), atol=1e-9)


def test_timed_master_equation_uses_each_intervals_interior_and_absolute_time():
    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    projector = e @ dag(e)
    left, right = 0.5, 1.0
    seen = []

    def amplitude(t):
        assert left < t < right
        seen.append(t)
        return (1 if t < 1 else -2) * t + 0.5j

    collapse = time_coefficient(amplitude) * projector
    backend = prepare(coherent(collapse) + coherent(dag(collapse)) + dissipator(collapse))
    assert not seen
    flow = backend.operator_flow(OperatorSpace(space), ())
    initial = np.ones(4) / 2

    for left, right in ((0.5, 1.0), (1.0, 1.5), (0.5, 1.0)):
        seen.clear()
        scale = 1 if left < 1 else -2
        phase = scale * (right**2 - left**2)
        loss = (scale**2 * (right**3 - left**3) / 3 + (right - left) / 4) / 2
        off_diag = np.exp(1j * phase - loss)
        expected = np.array([[1, off_diag], [off_diag.conjugate(), 1]]) / 2
        result = flow.apply(initial, left, right - left, **OPTIONS)
        assert_allclose(result.reshape((2, 2), order="F"), expected, atol=1e-9)
        assert seen[0] == np.nextafter(left, right)


def test_assembled_hamiltonian_is_checked_again_on_each_timed_interval():
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    transfer = g @ dag(e)
    amplitude = time_coefficient(lambda t: 1 if t < 1 else 0)
    backend = prepare(coherent(transfer) + coherent(amplitude * dag(transfer)))
    ground = np.array([1, 0])
    expected = np.array([np.cos(0.5), -1j * np.sin(0.5)])

    assert_allclose(backend.coherent(ground, 0.5, 1.0, **OPTIONS), expected, atol=1e-9)
    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        backend.coherent(ground, 1.0, 1.5, **OPTIONS)
    assert_allclose(backend.coherent(ground, 0.5, 1.0, **OPTIONS), expected, atol=1e-9)


@pytest.mark.parametrize("mixed", [False, True])
def test_once_returns_one_conditional_endpoint_with_timed_h_and_l(mixed):
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    start, stop = 0.5, 1.5

    def coefficient(t):
        assert start < t < stop
        return t

    t = time_coefficient(coefficient)
    backend = prepare(coherent(2 * t * (e @ dag(e))) + dissipator(t * (g @ dag(e))))
    state = np.array([[0.5, 0.2j], [-0.2j, 0.5]]) if mixed else np.ones(2) / np.sqrt(2)
    amplitude = np.exp(-(stop**3 - start**3) / 6 - 1j * (stop**2 - start**2))
    a = np.array([1, amplitude])
    if mixed:
        no_jump = a[:, None] * state * a.conj()
        no_jump /= np.trace(no_jump)
    else:
        no_jump = a / np.linalg.norm(a)

    counts = [0, 0]
    ground = np.diag([1, 0])
    for seed in range(32):
        result = backend.once(state, start, stop, rng=np.random.default_rng(seed), **OPTIONS)
        density = result if mixed else np.outer(result, result.conj())
        jumped = density[1, 1].real < 1e-8
        assert_allclose(density if jumped else result, ground if jumped else no_jump, atol=1e-9)
        counts[int(jumped)] += 1
    assert all(counts)


def test_full_rank_z_jump_preserves_mixedness_and_seed_reproduces():
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    backend = prepare(dissipator(g @ dag(g) - e @ dag(e)))
    state = np.array([[0.75, 0.2j], [-0.2j, 0.25]])
    z = np.array([1, -1])
    flipped_state = z[:, None] * state * z
    outcomes = set()
    for seed in range(16):
        result = backend.once(state, 0, 1, rng=np.random.default_rng(seed), **OPTIONS)
        repeated = backend.once(state, 0, 1, rng=np.random.default_rng(seed), **OPTIONS)
        assert_array_equal(result, repeated)
        flipped = result[0, 1].imag < 0
        assert_allclose(result, flipped_state if flipped else state, atol=1e-9)
        assert np.linalg.eigvalsh(result)[0] > 0
        outcomes.add(flipped)
    assert outcomes == {False, True}


def test_one_dimensional_states_keep_their_shape():
    g = Ket()
    space = HilbertSpace(g)
    h = coherent(2 * identity(space))
    psi, rho = np.ones(1), np.ones((1, 1))
    assert_allclose(prepare(h).coherent(psi, 0, 1, **OPTIONS), np.exp(-2j) * psi)
    backend = prepare(h + dissipator(identity(space)))
    flow = backend.operator_flow(OperatorSpace(space), ())
    assert_allclose(flow.apply(rho.ravel(), 0, 1, **OPTIONS), rho.ravel())
    assert_allclose(backend.once(rho, 0, 1, rng=np.random.default_rng(42), **OPTIONS), rho)
