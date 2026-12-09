from functools import reduce
from operator import or_

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from hilbera import HilbertSpace, Ket, coherent, dag, dissipator, evolution_map
from hilbera import harmonic, matrix, operator, t, time_coefficient
from hilbera.dynamics.preparation import operator_flow, prepare_dynamics
from hilbera.algebra.spaces import inclusion_indices
from hilbera.numerics.density_coordinates import DensityCoordinates
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import _core_module, execution

core = _core_module()


OPTIONS = dict(rtol=1e-10, atol=1e-12, max_step=None)


@pytest.fixture
def single_hilbera_thread():
    previous=core.cpu_threads()
    core.set_cpu_threads(1)
    try:
        yield
    finally:
        core.set_cpu_threads(previous)


def space_of(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def op(space, values):
    return operator(values, source=space, target=space)


def block_coordinates(space, blocks):
    positions = tuple(row + space.dim * col for block in blocks
                      for col in inclusion_indices(block, space)
                      for row in inclusion_indices(block, space))
    return DensityCoordinates(space, positions)


def blocks_of(*dims):
    blocks = tuple(space_of(dim) for dim in dims)
    return block_coordinates(reduce(or_, blocks), blocks)


class HostFlow:
    def __init__(self, model, layout, silent):
        self.exe = execution("native")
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
    full = HostFlow(model, DensityCoordinates(space), ())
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
    selected = evolution_map(model, 0.7, start=1, space=space, no_jump=(first,), backend="native", **OPTIONS)
    decay = np.exp(-1.4)
    assert_allclose(matrix(selected @ initial), np.diag([(1 - decay) / 2, decay]))
    invalid = evolution_map(model, 0.7, space=space, no_jump=(op(space, c),), backend="native", **OPTIONS)
    with pytest.raises(ValueError, match="distinct collapse channel"):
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
    indices = np.asarray(layout._positions)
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
    # First apply to a single state. The populated and empty sectors are
    # identical in both representations and the feed has been proved on all.
    assert_allclose(flow.apply(initial, start, duration, **OPTIONS), expected, atol=3e-12)
    if spectators:
        assert flow.flow.diagnostics["feed_forward"] == 1
        endpoint = flow.matrix(start, duration, **OPTIONS)
        assert_allclose(endpoint @ initial, expected, atol=3e-12)
    silent = HostFlow(model, layout, (0,))
    assert_allclose(silent.apply(initial, start, duration, **OPTIONS), remaining * initial)


def test_prepared_constant_endpoint_is_reused_for_state_application():
    space = space_of(11)
    h = unit(11, 1, 0) + unit(11, 0, 1)
    model = coherent(op(space, h)) + dissipator(op(space, unit(11, 0, 1)))
    flow = HostFlow(model, DensityCoordinates(space), ())
    endpoint = flow.matrix(0, .375, **OPTIONS)
    before = flow.flow.diagnostics
    assert_allclose(flow.apply(np.eye(121), 0, .375, **OPTIONS), endpoint, atol=1e-12)
    after = flow.flow.diagnostics
    assert after["endpoint_preparations"] == before["endpoint_preparations"] == 1
    assert after["direct_actions"] == before["direct_actions"]


def test_invalid_fourier_hamiltonian_and_layout_are_rejected():
    layout = blocks_of(1, 1, 1)
    space = layout.space
    a, b = op(space, unit(3, 0, 2)), op(space, unit(3, 1, 2))
    with pytest.raises(ValueError, match="total Hamiltonian must be Hermitian"):
        HostFlow(coherent(harmonic(3) * a), DensityCoordinates(space), ())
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
    flow = HostFlow(model, DensityCoordinates(space), () if recycle else (0,))
    initial = np.array([0.6, 0.1j, -0.1j, 0.4])
    start, duration = 0.31, 0.81

    def hamiltonian(t):
        rotating = h * np.exp(5j * t)
        return rotating + rotating.conj().T

    channels = [(lambda t: c0 * np.exp(-4j * t) + c1 * np.exp(3j * t), recycle)]
    expected = direct_ivp(initial, start, duration, hamiltonian, channels, indices)
    assert_allclose(flow.apply(initial, start, duration, **OPTIONS), expected, atol=3e-11)


def test_native_preparation_rejects_noninvariant_coordinate_layout():
    layout = blocks_of(2, 1, 1)
    # Even an input confined to the closed first block does not make the
    # complete declared coordinate map invariant. Native preparation can
    # now reject this before any numerical propagation is attempted.
    transitions = unit(4, 0, 1) + unit(4, 2, 3)
    model = coherent(op(layout.space, transitions + transitions.T))
    with pytest.raises(ValueError, match="not invariant.*leakage"):
        HostFlow(model, layout, ())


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
    flow = HostFlow(model, DensityCoordinates(space), (0,))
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
    indices = np.asarray(layout._positions)
    h = np.arange(dim) * 277.0
    # A full layout above the dense Liouvillian limit exercises the action
    # without spending one projected invariance proof per adaptive stage.
    flow = HostFlow(coherent(op(space, np.diag(h))), DensityCoordinates(space), ())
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

    flow = HostFlow(model, DensityCoordinates(space), ())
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
    value = evolution_map(model, duration, space=space, backend="cuda", start=start, **OPTIONS) @ ((g + e) @ dag(g + e))
    expected = np.exp(0.3j * ((start + duration)**3 - start**3))
    assert_allclose(matrix(value), [[1, expected], [expected.conjugate(), 1]], atol=2e-10)


def test_dense_recycling_uses_hilbert_action_and_explicit_matrix(monkeypatch):
    from scipy.linalg import expm

    dim = 7
    space = space_of(dim)
    rng = np.random.default_rng(5284)
    c = 0.13 * (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    model = dissipator(op(space, c))
    flow = HostFlow(model, DensityCoordinates(space), ())
    # Every recycling entry couples one packed coordinate to every other.
    # A state action can apply the two small Hilbert matrices directly.
    assert flow.flow.strategy == "general"
    vector = (rng.normal(size=dim**2) + 1j * rng.normal(size=dim**2))
    dt = 0.42
    g = -0.5 * c.conj().T @ c
    reference = expm(dt * (np.kron(np.eye(dim), g) + np.kron(g.conj(), np.eye(dim)) + np.kron(c.conj(), c)))
    assert_allclose(flow.apply(vector, 0, dt, **OPTIONS), reference @ vector, atol=1e-11)

    before = flow.flow.diagnostics["direct_actions"]
    assert_allclose(flow.matrix(0, dt, **OPTIONS), reference, atol=1e-12)
    assert flow.flow.diagnostics["direct_actions"] == before


def test_many_population_blocks_use_the_retained_coordinate_space():
    from scipy.sparse import csr_array

    # All 257 populations form an invariant space. Its sparse preparation
    # and propagation depend on the retained columns, not the ambient d².
    blocks = [space_of(1) for _ in range(257)]
    layer = blocks
    while len(layer) > 1:
        layer = [layer[i] | layer[i+1] if i+1 < len(layer) else layer[i] for i in range(0, len(layer), 2)]
    space = layer[0]
    jump = csr_array(([1j], ([0], [space.dim-1])), shape=(space.dim, space.dim))
    flow = HostFlow(dissipator(op(space, jump)), block_coordinates(space, blocks), ())
    assert flow.flow.strategy in ("sparse", "dense", "diagonal")
    initial = np.zeros(space.dim)
    initial[-1] = 1
    actual = flow.apply(initial, -3.1, .53, **OPTIONS)
    expected = np.zeros(space.dim)
    expected[-1] = np.exp(-.53)
    expected[0] = 1 - expected[-1]
    assert_allclose(actual, expected, atol=2e-12)


def test_harmonic_pair_budget_keeps_original_time_dependent_channels():
    space = space_of(2)
    # Exercise the actual bounded native proof, rather than modifying a
    # removed Python constant. 92 original modes require 8464 loss pairs.
    rates = tuple(.02*i for i in range(92))
    components = [(1+.1j*(i % 4))/92 * unit(2, i % 2, (i // 2) % 2) for i in range(92)]
    jump = sum((harmonic(w)*op(space,c) for w,c in zip(rates[1:],components[1:])),
               harmonic(rates[0])*op(space,components[0]))
    flow = HostFlow(dissipator(jump), DensityCoordinates(space), ())
    assert flow.flow.kernel.structure.drift_operators is None
    rho = np.array([.6, -.2j, .2j, .4])

    def collapse(time):
        return sum(np.exp(1j*w*time)*c for w,c in zip(rates,components))

    reference = direct_ivp(rho,.3,.08,lambda _:np.zeros((2,2)),[(collapse,True)],np.arange(4))
    assert_allclose(flow.apply(rho,.3,.08,**OPTIONS),reference,atol=2e-10)


def test_dense_unrecycled_mixed_state_preserves_weight_without_liouville_assembly(monkeypatch):
    from scipy.linalg import expm
    space = space_of(12)
    rng = np.random.default_rng(7781)
    a = rng.normal(size=(12, 12)) + 1j*rng.normal(size=(12, 12))
    h = (a + a.conj().T) / 5
    c = 0.1 * (rng.normal(size=(12, 12)) + 1j*rng.normal(size=(12, 12)))
    model = coherent(op(space, h)) + dissipator(op(space, c))
    g = -1j*h - 0.5*c.conj().T @ c
    amplitude = expm(.51 * g)
    rho = np.diag(np.arange(1, 13) / 87)
    expected = amplitude @ rho @ amplitude.conj().T

    flow = HostFlow(model, DensityCoordinates(space), (0,))
    assert_allclose(flow.apply(rho.ravel(order="F"), 0, .51, **OPTIONS), expected.ravel(order="F"), atol=1e-12)
    assert_allclose(flow.matrix(0, .51, **OPTIONS), np.kron(amplitude.conj(), amplitude), atol=2e-12)
    # Ordinary density endpoints keep only the amplitude. The explicit
    # map's own cache can retain its full matrix when the user requests it.
    assert flow.flow.strategy == "general"
    assert flow.flow.diagnostics["endpoint_bytes"] == 0


def test_triangular_cascade_skips_defective_spectrum_and_keeps_explicit_matrix(monkeypatch):
    from scipy.sparse import diags
    from hilbera.numerics.lindblad_structure import triangular_jordan_edge

    # This upper triangular matrix is idempotent. Its directly connected
    # zero diagonals also have an indirect path, so they do not prove defect.
    assert not triangular_jordan_edge({(0, 1): 1., (0, 2): 1., (1, 1): 1., (1, 2): 1.})
    assert not triangular_jordan_edge({(0, 1): 1., (1, 0): 1.})
    assert triangular_jordan_edge({(5, 2): .3, (2, 2): -1., (5, 5): -1.})

    space = space_of(7)
    h = diags([np.arange(7.)**2 * 180], [0], format="csr")
    lowering = diags([np.ones(6)], [1], format="csr")
    flow = HostFlow(coherent(op(space, h)) + dissipator(op(space, lowering)), DensityCoordinates(space), ())
    initial = np.zeros((7, 7))
    initial[-1, -1] = 1.
    coords = initial.ravel(order="F")
    for duration in (.4, .41, .42):
        out = flow.apply(coords, 0., duration, **OPTIONS)
        populations = np.diag(out.reshape(initial.shape, order="F"))
        assert populations[-1] == pytest.approx(np.exp(-duration), abs=2e-11)
        assert populations[-2] == pytest.approx(duration * np.exp(-duration), abs=2e-11)
    assert_allclose(flow.matrix(0., duration, **OPTIONS) @ coords, out, atol=2e-11)
    assert flow.flow.diagnostics["spectral_attempts"] == 0


@pytest.mark.parametrize("duration,columns,materialize,expect_basis", [
    (1e-6, 1, False, False), (.4, 1, False, True),
    (.005, 1, False, False), (.005, 8, False, True),
    (1e-6, 49, True, False), (.4, 49, True, True),
])
def test_first_spectrum_competes_with_the_requested_output(single_hilbera_thread, duration, columns, materialize, expect_basis):
    from scipy.linalg import expm
    from scipy.sparse import csr_array
    # Execute each independent first-use model with one Hilbera BLAS worker.
    space = space_of(7)
    h = np.diag(np.arange(7.)**2 * 180) + np.diag(np.ones(6), 1) + np.diag(np.ones(6), -1)
    c = np.diag(np.linspace(0, 1, 7))
    model = coherent(op(space, csr_array(h))) + dissipator(op(space, csr_array(c)))
    flow = HostFlow(model, DensityCoordinates(space), ())
    drift = -1j*h - .5*c@c
    generator = np.kron(np.eye(7), drift) + np.kron(drift.conj(), np.eye(7)) + np.kron(c, c)
    reference = expm(duration * generator)
    if materialize:
        actual = flow.matrix(0, duration, **OPTIONS)
    else:
        x = np.random.default_rng(128).standard_normal((49, columns))
        actual = flow.apply(x, 0, duration, **OPTIONS)
        reference = reference @ x
    assert_allclose(actual, reference, atol=1e-10, rtol=1e-10)
    assert bool(flow.flow.diagnostics["spectral_attempts"]) == expect_basis


def test_unavailable_eigenbasis_is_remembered_across_requests(single_hilbera_thread):
    from scipy.sparse import csr_array

    space = space_of(7)
    permutation = np.array([0, 2, 4, 6, 1, 3, 5])
    h = np.diag(np.arange(7.)**2 * 180)[np.ix_(permutation,permutation)]
    lowering = np.diag(np.ones(6),1)[np.ix_(permutation,permutation)]
    model = coherent(op(space,csr_array(h))) + dissipator(op(space,csr_array(lowering)))
    flow = HostFlow(model,DensityCoordinates(space),())
    stationary = np.zeros((7,7));stationary[0,0]=1
    stationary = stationary.ravel(order="F")
    # A basis permutation hides the triangular pattern but cannot remove
    # its defective population Jordan block. Exercise the real native
    # failed decomposition and remember it across both kinds of request.
    assert_allclose(flow.apply(stationary,0,.4,**OPTIONS),stationary,atol=1e-12)
    before = flow.flow.diagnostics
    assert before["spectral_attempts"] == 1
    assert before["spectral_bytes"] == 0
    assert_allclose(flow.matrix(0,.41,**OPTIONS)@stationary,stationary,atol=2e-11)
    assert flow.flow.diagnostics["spectral_attempts"] == 1


def test_concurrent_native_preparation_and_actions_share_one_safe_plan(single_hilbera_thread):
    from concurrent.futures import ThreadPoolExecutor
    from scipy.sparse import csr_array
    from hilbera.backends.native import prepare

    space=space_of(7)
    h=np.diag(np.arange(7.)**2*180)+np.diag(np.ones(6),1)+np.diag(np.ones(6),-1)
    model=coherent(op(space,csr_array(h)))+dissipator(op(space,csr_array(np.eye(7))))
    exe=execution("native")
    stationary=np.eye(7).ravel(order="F")

    def run(duration):
        flow=prepare(model,execution=exe).operator_flow(DensityCoordinates(space),())
        values=upload_array(exe,stationary[:,None])
        result=flow.apply(values,0,duration,**OPTIONS)
        return flow,export_array(exe,result)[:,0]

    with ThreadPoolExecutor(2) as pool:
        first=pool.submit(run,.4);second=pool.submit(run,.41)
        a,x=first.result(timeout=5);b,y=second.result(timeout=5)
    assert_allclose(x,stationary,atol=2e-11)
    assert_allclose(y,stationary,atol=2e-11)
    assert a._native is b._native
    assert a.diagnostics["spectral_attempts"] == 1


def test_constant_preparation_recreation_reuses_spectrum_and_endpoint(single_hilbera_thread):
    from scipy.sparse import csr_array
    from hilbera.backends.native import prepare

    exe=execution("native",precision="fp64")
    space=space_of(7)
    h=np.diag(np.arange(7.)**2*180)+np.diag(np.ones(6),1)+np.diag(np.ones(6),-1)
    collapse=np.diag(np.linspace(0,1,7))
    model=coherent(op(space,csr_array(h)))+dissipator(op(space,csr_array(collapse)))
    def fresh():
        return prepare(model,execution=exe).operator_flow(DensityCoordinates(space),())
    coords=upload_array(exe,np.ones((49,1))/7)
    original=fresh()
    for duration in (.4,.41):original.apply(coords,0,duration,**OPTIONS)
    assert original.diagnostics["spectral_bytes"] > 0
    endpoint=original.matrix(0,.42,**OPTIONS)
    before=original.diagnostics
    recreated=fresh()
    assert recreated._native is original._native
    for duration in (.39,.43):
        assert_allclose(export_array(exe,recreated.apply(coords,0,duration,**OPTIONS)),
                        export_array(exe,original.apply(coords,0,duration,**OPTIONS)))
    assert_allclose(export_array(exe,recreated.matrix(0,.42,**OPTIONS)),export_array(exe,endpoint))
    assert recreated.diagnostics["spectral_attempts"] == before["spectral_attempts"] == 1
    assert recreated.diagnostics["endpoint_preparations"] == before["endpoint_preparations"] == 1


def test_unrepresentable_fp32_feed_shift_preserves_finite_harmonic_action():
    from hilbera.numerics.sparse_coordinates import csr_entries

    exe = execution("native", precision="fp32")
    omega, dt = 1e39, 1e-39
    modes = {omega: {(0, 1): 1}}
    assert core.prepare_density_feed(exe.runtime, 2, modes) is None
    m = exe.runtime.sparse(2, 2, *csr_entries(2, modes[omega]))
    flow = core.SparseFlow(exe.runtime, [(omega, m)])
    x = upload_array(exe, [[0], [1]])
    options = core.Options(0, dt, *exe.tolerances, np.inf)
    y = export_array(exe, flow.apply(x, options))
    assert_allclose(y[0, 0], np.expm1(1j * omega * dt) / (1j * omega), atol=2e-44, rtol=3e-5)
    assert y[1, 0] == 1


@pytest.mark.parametrize("coupling", [0., 0.1])
@pytest.mark.parametrize("precision,carrier,tolerance", [("fp32", 1e8, 2e-6), ("fp64", 1e12, 2e-12)])
def test_common_energy_preserves_density_splittings(coupling, precision, carrier, tolerance):
    from scipy.linalg import expm

    d, dt = 12, 0.6
    space = space_of(d)
    h = np.diag(np.arange(d) / 8)
    h[0, 1] = h[1, 0] = coupling
    model = coherent(op(space, h + carrier*np.eye(d)))
    exe = execution("native", precision=precision)
    flow = operator_flow(prepare_dynamics(model, space, exe), DensityCoordinates(space), ())
    rho = np.ones((d, d)) / d
    initial = upload_array(exe, rho.reshape(d*d, 1))
    u = expm(-1j*dt*h)
    expected = (u @ rho @ u.conj().T).ravel(order="F")
    options = dict(rtol=None, atol=None, max_step=None)
    assert_allclose(export_array(exe, flow.apply(initial, 0, dt, **options))[:, 0], expected, rtol=0, atol=tolerance)
    assert_allclose(export_array(exe, flow.matrix(0, dt, **options)), np.kron(u.conj(), u), rtol=0, atol=tolerance)


def test_fp32_separated_bands_keep_within_band_coherences():
    from scipy.linalg import expm

    d, dt = 12, 0.6
    space = space_of(d)
    h = np.diag(np.linspace(0, 1, d))
    h[0, 1] = h[1, 0] = 0.1
    bands = [1e8] * (d//2) + [-1e8] * (d//2)
    model = coherent(op(space, h + np.diag(bands)))
    exe = execution("native", precision="fp32")
    flow = operator_flow(prepare_dynamics(model, space, exe), DensityCoordinates(space), ())
    rho = np.zeros((d, d))
    rho[:d//2, :d//2] = 2/d
    initial = upload_array(exe, rho.reshape(d*d, 1))
    u = expm(-1j*dt*h)
    expected = (u @ rho @ u.conj().T).ravel(order="F")
    actual = flow.apply(initial, 0, dt, rtol=None, atol=None, max_step=None)
    assert_allclose(export_array(exe, actual)[:, 0], expected, atol=2e-6)


def test_fp32_dense_hermitian_with_nearby_levels_uses_hilbert_action():
    from scipy.linalg import expm

    d, dt = 75, .23
    rng = np.random.default_rng(145)
    space = space_of(d)
    a = rng.normal(size=(d, d))
    h = (a + a.T) / (2*np.sqrt(d))
    model = coherent(op(space, h))
    exe = execution("native", precision="fp32")
    flow = operator_flow(prepare_dynamics(model, space, exe), DensityCoordinates(space), ())
    assert flow.strategy == "general"
    rho = np.zeros((d, d))
    rho[0, 0] = 1
    coords = upload_array(exe, rho.reshape(d*d, 1))
    u = expm(-1j*dt*h)
    expected = (u @ rho @ u.conj().T).ravel(order="F")
    actual = flow.apply(coords, 0, dt, rtol=None, atol=None, max_step=None)
    assert_allclose(export_array(exe, actual)[:, 0], expected, rtol=0, atol=2e-6)


def test_native_density_cache_is_bounded_and_does_not_retain_python_wrappers():
    import gc
    from weakref import ref

    exe=execution("native",precision="fp64")
    exe._native.clear()
    space=space_of(2)
    def populate(index):
        operand=op(space,np.diag([0.,1.+index/100]))
        model=coherent(operand)
        prepared=core.prepare_native(exe._native,model._native)
        plan=core.prepare_density(prepared,DensityCoordinates(space)._native,())
        return ref(operand),ref(operand._expression),ref(plan)
    wrappers=[populate(i) for i in range(40)]
    gc.collect()
    assert all(reference() is None for row in wrappers for reference in row)
    count,stored=core.density_cache_info(exe._native)
    assert 0 < count <= 32 and stored <= 256*2**20
    exe._native.clear()
    assert core.density_cache_info(exe._native) == (0,0)
