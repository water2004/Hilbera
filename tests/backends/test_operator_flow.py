from functools import reduce
from operator import or_

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from hilbera import CUDA, NATIVE, HilbertSpace, Ket, OperatorSpace, coherent, dag, dissipator, evolution_map
from hilbera import harmonic, matrix, operator, t, time_coefficient
from hilbera.dynamics.preparation import operator_flow, prepare_dynamics
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import _core_module, execution

core = _core_module()


OPTIONS = dict(rtol=1e-10, atol=1e-12, max_step=None)


def space_of(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def op(space, values):
    return operator(values, source=space, target=space)


def blocks_of(*dims):
    blocks = tuple(space_of(dim) for dim in dims)
    return OperatorSpace(reduce(or_, blocks), blocks=blocks)


class HostFlow:
    def __init__(self, model, layout, silent):
        self.exe = execution(NATIVE)
        self.flow = operator_flow(prepare_dynamics(model, layout.space, self.exe), layout, silent)

    def apply(self, columns, start, duration, **options):
        columns = np.asarray(columns)
        vector = columns.ndim == 1
        values = upload_array(self.exe, columns[:, None] if vector else columns)
        result = export_array(self.exe, self.flow.apply(values, start, duration, **options))
        return result[:, 0] if vector else result

    def matrix(self, start, duration, **options):
        return export_array(self.exe, self.flow.matrix(start, duration, **options))


def static_generator(exe, hamiltonians=(), channels=()):
    def terms(values):
        return [core.OperatorTerm(core.OperatorAction(upload_array(exe, value)), 0, 0) for value in values]

    return core.Generator(exe.runtime, [core.Instruction(getattr(core.ScalarOp, "const"), 0, 0, 1)],
                          [terms(hamiltonians), *(terms((channel,)) for channel in channels)], [], False)


def test_native_instruction_requires_scalar_op():
    with pytest.raises(TypeError):
        core.Instruction(0, 0, 0, 1)


def native_options(start, duration):
    return core.Options(start, duration, OPTIONS["rtol"], OPTIONS["atol"], np.inf)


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
    exe = execution("native")
    generator = static_generator(exe, (np.triu(h, 1) + np.diag(h.diagonal() / 2),
                                       np.tril(h, -1) + np.diag(h.diagonal() / 2)), (c,))
    actual = export_array(exe, generator.density_projected(
        upload_array(exe, initial[:, None]), native_options(1.1, 0.73), indices.tolist(), [],
    ))[:, 0]
    expected = direct_ivp(initial, 1.1, 0.73, lambda _: h, [(lambda _: c, True)], indices)
    assert_allclose(actual, expected, atol=2e-12)
    full = HostFlow(model, OperatorSpace(space), ())
    endpoint = full.matrix(-5.6, 0.73, **OPTIONS)[np.ix_(indices, indices)]
    assert_allclose(full.matrix(3, 0.73, **{**OPTIONS, "max_step": 0.01})[np.ix_(indices, indices)], endpoint)
    assert_allclose(endpoint @ initial, expected, atol=2e-12)
    assert_allclose(actual[[0, 2]].sum(), 1)


def test_silent_channel_keeps_its_loss_but_no_recycling():
    layout = blocks_of(1, 1)
    space = layout.space
    c = unit(2, 0, 1)
    first, second = op(space, c), op(space, c)
    model = dissipator(first) + dissipator(second)
    initial = op(space, unit(2, 1, 1))
    selected = evolution_map(model, 0.7, start=1, layout=layout, no_jump=(first,), backend=NATIVE, **OPTIONS)
    decay = np.exp(-1.4)
    assert_allclose(matrix(selected @ initial), np.diag([(1 - decay) / 2, decay]))
    invalid = evolution_map(model, 0.7, layout=layout, no_jump=(op(space, c),), backend=NATIVE, **OPTIONS)
    with pytest.raises(ValueError, match="collapse term in the model"):
        invalid @ initial


def test_static_leakage_is_checked_after_summing_and_omitting_recycling():
    exe = execution("native")
    c = unit(2, 0, 1)
    h = c + c.conj().T
    initial = upload_array(exe, [[1]])
    options = native_options(0, 0.5)
    decay = static_generator(exe, channels=(c,))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        decay.density_projected(initial, options, [3], [])
    drive = static_generator(exe, (h,))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        drive.density_projected(upload_array(exe, [[1], [0]]), options, [0, 3], [])
    generator = static_generator(exe, (h, -h), (c,))
    assert_allclose(export_array(exe, generator.density_projected(initial, options, [3], [0])),
                    [[np.exp(-0.5)]])
    with pytest.raises(ValueError, match="distinct full density coordinates"):
        decay.density_projected(upload_array(exe, [[1], [0]]), options, [3, 3], [])
    with pytest.raises(ValueError, match="distinct collapse channels"):
        decay.density_projected(initial, options, [3], [1])


@pytest.mark.parametrize("backflow", [False, True])
def test_harmonic_feed_endpoint_with_transitive_static_paths(backflow):
    dim = 5
    layout = blocks_of(2, 2, 1)
    space = layout.space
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
    indices = layout.indices
    initial = np.array([0.1, 0, 0, 0, 0.3, -0.13j, 0.13j, 0.5, 0.1])
    flow = HostFlow(model, layout, ())
    channels = [(lambda t: a + np.exp(1j * omega * t) * b, True)]
    channels += [(lambda _, c=c: c, True) for c in jumps]
    for start in (-0.7, 0.32):
        reference = direct_ivp(initial, start, 0.76, lambda _: h, channels, indices)
        assert_allclose(flow.apply(initial, start, 0.76, **OPTIONS), reference, atol=3e-11)
        matrix = flow.matrix(start, 0.76, **OPTIONS)
        assert_allclose(matrix @ initial, reference, atol=3e-11)
        assert_allclose(flow.apply(np.eye(len(initial)), start, 0.76, **OPTIONS), matrix, atol=4e-11)


@pytest.mark.parametrize("spectators", [0, 10])
def test_harmonic_resonance_and_silent_recycling(spectators):
    layout = blocks_of(2, 1, spectators) if spectators else blocks_of(2, 1)
    space = layout.space
    dim = space.dim
    omega = 10000.0
    h = omega * unit(dim, 0, 0)
    a, b = unit(dim, 0, 2), unit(dim, 1, 2)
    jump = dissipator(op(space, a) + harmonic(omega) * op(space, b))
    model = coherent(op(space, h)) + jump
    start, duration = 0.21, 0.72
    remaining = np.exp(-2 * duration)
    returned = (1 - remaining) / 2
    coherence = np.exp(-1j * omega * (start + duration)) * returned
    initial = np.zeros(layout.dim)
    initial[4] = 1
    flow = HostFlow(model, layout, ())
    expected = np.zeros(layout.dim, dtype=complex)
    expected[:5] = [returned, coherence.conjugate(), coherence, returned, remaining]
    if spectators:
        endpoint = flow.flow.linear.matrix(native_options(start, duration))
        assert endpoint is not None
        assert_allclose(export_array(flow.exe, endpoint) @ initial, expected, atol=3e-12)
    assert_allclose(flow.apply(initial, start, duration, **OPTIONS),
                    expected, atol=3e-12)
    silent = HostFlow(model, layout, (0,))
    assert_allclose(silent.apply(initial, start, duration, **OPTIONS), remaining * initial)


def test_prepared_constant_endpoint_is_reused_for_state_application(monkeypatch):
    space = space_of(11)
    h = unit(11, 1, 0) + unit(11, 0, 1)
    flow = HostFlow(coherent(op(space, h)), OperatorSpace(space), ())
    endpoint = flow.matrix(0, .375, **OPTIONS)

    def no_new_propagation(*args):
        pytest.fail("recomputed an explicitly materialized constant endpoint")

    monkeypatch.setattr(flow.flow.linear, "spectral_action", no_new_propagation)
    initial = np.eye(11**2)[:, 0]
    assert_allclose(flow.apply(initial, 4, .375, **OPTIONS), endpoint @ initial)


def test_invalid_fourier_hamiltonian_and_layout_are_rejected():
    layout = blocks_of(1, 1, 1)
    space = layout.space
    a, b = op(space, unit(3, 0, 2)), op(space, unit(3, 1, 2))
    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        HostFlow(coherent(harmonic(3) * a), OperatorSpace(space), ())
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        HostFlow(dissipator(a + harmonic(3) * b), layout, ())


@pytest.mark.parametrize("recycle", [True, False])
def test_fourier_cross_terms_in_hamiltonian_and_loss(recycle):
    space = space_of(2)
    h = 0.4j * unit(2, 0, 1)
    c0, c1 = 0.7 * unit(2, 0, 0), 0.3j * unit(2, 0, 1)
    drive = harmonic(5) * op(space, h)
    jump = dissipator(harmonic(-4) * op(space, c0) + harmonic(3) * op(space, c1))
    model = coherent(drive) + coherent(dag(drive)) + jump
    indices = np.arange(4)
    flow = HostFlow(model, OperatorSpace(space), () if recycle else (0,))
    initial = np.array([0.6, 0.1j, -0.1j, 0.4])
    start, duration = 0.31, 0.81

    def hamiltonian(t):
        rotating = h * np.exp(5j * t)
        return rotating + rotating.conj().T

    channels = [(lambda t: c0 * np.exp(-4j * t) + c1 * np.exp(3j * t), recycle)]
    expected = direct_ivp(initial, start, duration, hamiltonian, channels, indices)
    assert_allclose(flow.apply(initial, start, duration, **OPTIONS), expected, atol=3e-11)


def test_sparse_preparation_limit_does_not_skip_layout_validation(monkeypatch):
    from hilbera.numerics import lindblad_structure

    layout = blocks_of(2, 1, 1)
    # The input lives in a closed unitary block, but the two singleton
    # sectors couple to each other, so the declared layout is not invariant.
    transitions = unit(4, 0, 1) + unit(4, 2, 3)
    model = coherent(op(layout.space, transitions + transitions.T))
    monkeypatch.setattr(lindblad_structure, "_DENSITY_PREPARATION_BYTES", 1)
    flow = HostFlow(model, layout, ())
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow.apply(np.eye(layout.dim)[:, 0], 0, 0.4, **OPTIONS)
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow.matrix(0, 0.4, **OPTIONS)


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
    flow = HostFlow(model, OperatorSpace(space), (0,))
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
    assert_allclose(flow.matrix(start, duration, **{**OPTIONS, "max_step": 0.1}), matrix, atol=2e-11)


def test_callback_checks_leakage_at_evaluation_time():
    layout = blocks_of(1, 1)
    space = layout.space
    h = op(space, unit(2, 0, 1) + unit(2, 1, 0))
    cancel = time_coefficient(lambda t: -1 if t < 1 else 0)
    flow = HostFlow(coherent(h) + coherent(cancel * h), layout, ())
    assert_array_equal(flow.matrix(0, 1, **OPTIONS), np.eye(2))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        flow.apply([1, 0], 1, 1, **OPTIONS)


def test_large_diagonal_action_preserves_block_support():
    dim = 60
    layout = blocks_of(30, 30)
    space = layout.space
    indices = layout.indices
    h = np.arange(dim) * 277.0
    # A full layout above the dense Liouvillian limit exercises the action
    # without spending one projected invariance proof per adaptive stage.
    flow = HostFlow(coherent(op(space, np.diag(h))), OperatorSpace(space), ())
    full = np.zeros(dim**2)
    full[indices] = 1
    delta = h[indices % dim] - h[indices // dim]
    expected = np.zeros(dim**2, dtype=complex)
    expected[indices] = np.exp(-2.1j * delta)
    assert_allclose(flow.apply(full, 17.4, 2.1, **OPTIONS), expected, atol=2e-10)

def test_dense_full_generator_can_apply_without_kronecker_matrices():
    dim = 30
    space = space_of(dim)
    rng = np.random.default_rng(31)
    collapse = 0.07 * (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    h = np.diag(np.linspace(-0.2, 1.1, dim))
    model = coherent(op(space, h)) + dissipator(op(space, collapse))
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    value = np.outer(psi, psi.conj()).ravel(order="F")

    flow = HostFlow(model, OperatorSpace(space), ())
    expected = direct_ivp(value, 0.2, 0.36, lambda _: h,
                          [(lambda _: collapse, True)], np.arange(dim**2))
    assert_allclose(flow.apply(value, 0.2, 0.36, **OPTIONS), expected, atol=7e-11)


def test_cuda_compiles_symbolic_source_when_device_is_available():
    try:
        execution("cuda")
    except RuntimeError as error:
        if any(reason in str(error) for reason in ("this Hilbera build has no CUDA backend",
                "no CUDA-capable device", "driver version is insufficient", "NVIDIA driver supporting CUDA 13.2")):
            pytest.skip(str(error))
        raise

    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    projector = e @ dag(e)
    model = coherent(0.9 * t**2 * projector)
    start, duration = 0.2, 0.4
    value = evolution_map(model, duration, space=space, backend=CUDA, start=start, **OPTIONS) @ ((g + e) @ dag(g + e))
    expected = np.exp(0.3j * ((start + duration)**3 - start**3))
    assert_allclose(matrix(value), [[1, expected], [expected.conjugate(), 1]], atol=2e-10)


def test_dense_recycling_uses_hilbert_action_and_explicit_matrix(monkeypatch):
    from scipy.linalg import expm

    dim = 7
    space = space_of(dim)
    rng = np.random.default_rng(5284)
    c = 0.13 * (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    model = dissipator(op(space, c))
    flow = HostFlow(model, OperatorSpace(space), ())
    # Every recycling entry couples one packed coordinate to every other.
    # A state action can apply the two small Hilbert matrices directly.
    assert flow.flow.linear is None
    vector = (rng.normal(size=dim**2) + 1j * rng.normal(size=dim**2))
    dt = 0.42
    g = -0.5 * c.conj().T @ c
    reference = expm(dt * (np.kron(np.eye(dim), g) + np.kron(g.conj(), np.eye(dim)) + np.kron(c.conj(), c)))
    assert_allclose(flow.apply(vector, 0, dt, **OPTIONS), reference @ vector, atol=1e-11)

    def no_column_integration(*args, **kwargs):
        pytest.fail("integrated identity columns for a static full endpoint")

    monkeypatch.setattr(flow.flow, "apply", no_column_integration)
    assert_allclose(flow.matrix(0, dt, **OPTIONS), reference, atol=1e-12)
