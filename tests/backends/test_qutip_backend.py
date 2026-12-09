import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytest.importorskip("qutip")

from hilbera import HilbertSpace, Ket, coherent, dag, dissipator, identity, time_coefficient
from hilbera.backends.qutip import prepare
from hilbera.numerics.density_coordinates import DensityCoordinates
from hilbera.numerics.coordinates import export_array, upload_array


OPTIONS = dict(rtol=1e-10, atol=1e-12, max_step=0.1)


def coherent_endpoint(backend, state, start, stop):
    coords = upload_array(backend.exe, state[:, None])
    endpoint = backend.coherent(coords, start, stop - start, **OPTIONS)
    assert (endpoint.rows, endpoint.cols) == (len(state), 1)
    return export_array(backend.exe, endpoint)[:, 0]


def sampled_endpoint(backend, state, start, stop, seed):
    mixed = state.ndim == 2
    host = state if mixed else state[:, None]
    coords = upload_array(backend.exe, host)
    endpoint = backend.once(coords, start, stop - start, rng=np.random.default_rng(seed), mixed=mixed, **OPTIONS)
    assert (endpoint.rows, endpoint.cols) == host.shape
    result = export_array(backend.exe, endpoint)
    return result if mixed else result[:, 0]


def density_endpoint(backend, flow, columns, start, duration):
    coords = upload_array(backend.exe, columns)
    endpoint = flow.apply(coords, start, duration, **OPTIONS)
    assert (endpoint.rows, endpoint.cols) == columns.shape
    return export_array(backend.exe, endpoint)


def test_static_hamiltonian_is_checked_as_a_sum_in_flat_coordinate_order():
    from hilbera.dynamics.preparation import prepare_dynamics
    from hilbera.numerics.execution import execution

    g, e, n0, n1 = (Ket() for _ in range(4))
    optical = HilbertSpace(g) | HilbertSpace(e)
    spin = HilbertSpace(n0, n1)
    system = optical & spin
    transfer = identity(system) @ (g @ dag(e)) @ identity(system)

    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        prepare_dynamics(coherent(transfer), system, execution("qutip"))

    backend = prepare_dynamics(coherent(transfer) + coherent(dag(transfer)),
                               system, execution("qutip")).generator
    state = np.array([1, 2j, 0, 0]) / np.sqrt(5)
    result = coherent_endpoint(backend, state, -2.0, -2.0 + np.pi / 2)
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
    flow = backend.operator_flow(DensityCoordinates(space), ())
    initial = np.ones((4, 1)) / 2

    for left, right in ((0.5, 1.0), (1.0, 1.5), (0.5, 1.0)):
        seen.clear()
        scale = 1 if left < 1 else -2
        phase = scale * (right**2 - left**2)
        loss = (scale**2 * (right**3 - left**3) / 3 + (right - left) / 4) / 2
        off_diag = np.exp(1j * phase - loss)
        expected = np.array([[1, off_diag], [off_diag.conjugate(), 1]]) / 2
        result = density_endpoint(backend, flow, initial, left, right - left)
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

    assert_allclose(coherent_endpoint(backend, ground, 0.5, 1.0), expected, atol=1e-9)
    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        coherent_endpoint(backend, ground, 1.0, 1.5)
    assert_allclose(coherent_endpoint(backend, ground, 0.5, 1.0), expected, atol=1e-9)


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
        result = sampled_endpoint(backend, state, start, stop, seed)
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
        result = sampled_endpoint(backend, state, 0, 1, seed)
        repeated = sampled_endpoint(backend, state, 0, 1, seed)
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
    assert_allclose(coherent_endpoint(prepare(h), psi, 0, 1), np.exp(-2j) * psi)
    backend = prepare(h + dissipator(identity(space)))
    flow = backend.operator_flow(DensityCoordinates(space), ())
    assert_allclose(density_endpoint(backend, flow, rho, 0, 1), rho)
    assert_allclose(sampled_endpoint(backend, rho, 0, 1, 42), rho)
