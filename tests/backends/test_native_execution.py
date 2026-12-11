import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from scipy.sparse import csr_array, diags

import hilbera as hb


@pytest.fixture(params=[("native", "fp64"), ("native", "fp32"), ("cuda", "fp64"), ("cuda", "fp32")],
                ids=lambda pair: "-".join(pair))
def environment(request):
    backend, precision = request.param
    try:
        hb.configure(backend=backend, precision=precision, seed=24)
    except RuntimeError as error:
        if backend == "cuda" and any(reason in str(error) for reason in ("this Hilbera build has no CUDA backend",
                "no CUDA-capable device", "driver version is insufficient", "NVIDIA driver supporting CUDA 13.2")):
            pytest.skip(str(error))
        raise
    yield backend, precision
    hb.configure(backend="native", precision="fp64")


def test_cpu_thread_setting_is_shared_across_execution_environments():
    original = hb.cpu_threads()
    try:
        hb.configure(precision="fp64", cpu_threads=2)
        limit = hb.cpu_threads()
        assert 1 <= limit <= 2
        hb.configure(precision="fp32")
        assert hb.cpu_threads() == limit
        hb.configure(precision="fp32", cpu_threads=1)
        hb.configure(precision="fp64")
        assert hb.cpu_threads() == 1
        for invalid in (True, 0, -1, 2.5, 2**31):
            with pytest.raises(ValueError, match="cpu_threads"):
                hb.configure(cpu_threads=invalid)
        assert hb.cpu_threads() == 1
    finally:
        hb.configure(cpu_threads=original)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_tall_matrix_vector_products_with_multiple_blas_workers(precision):
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution(backend="native", precision=precision)
    initial_limit = hb.cpu_threads()
    try:
        hb.configure(cpu_threads=2)
        rng = np.random.default_rng(7231)
        a = rng.normal(size=(129, 13))
        for matrix in (a, a + 1j * rng.normal(size=a.shape)):
            stored = upload_array(exe, matrix)
            for adjoint in (False, True):
                op = matrix.conj().T if adjoint else matrix
                x = rng.normal(size=(op.shape[1], 1)) + 1j * rng.normal(size=(op.shape[1], 1))
                result = exe.runtime.matmul(stored, upload_array(exe, x), adjoint, False)
                assert_allclose(export_array(exe, result), op @ x,
                                rtol=2e-6 if precision == "fp32" else 1e-14,
                                atol=1e-5 if precision == "fp32" else 1e-13)
    finally:
        hb.configure(cpu_threads=initial_limit)


def test_csr_row_spans_and_general_indices(environment):
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    backend, precision = environment
    exe = execution()
    # The empty row and variable row lengths also apply to rectangular maps.
    offsets = [0, 2, 2, 5, 7]
    indices = [1, 2, 0, 1, 2, 3, 4]
    layouts = [indices]
    if backend == "native":
        layouts.append([2, 1, 0, 0, 3, 4, 2])  # unsorted and repeated columns
    # One four-column tile and a partial tail on the indexed CPU path.
    x = np.arange(35).reshape(5, 7)
    for columns in layouts:
        for entries in (np.arange(7.), np.arange(7.) + 0.7j):
            matrix = csr_array((entries, columns, offsets), shape=(4, 5))
            a = exe.runtime.sparse(4, 5, offsets, columns, entries.tolist())
            for b in (x, x + 0.3j):
                actual = exe.runtime.spmm(a, upload_array(exe, b))
                assert_allclose(export_array(exe, actual), matrix @ b,
                                rtol=2e-6 if precision == "fp32" else 2e-15)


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
            state = hb.sample_evolution(e, model, 0.16)
            values.append((hb.measure(state, instrument)[0], hb.measure(plus, instrument)[0]))
        return values

    first = outcomes()
    hb.configure(backend=backend, precision=precision, seed=24)
    hb.evolution_map(model, 0.16) @ hb.density(e)
    second = outcomes()
    assert first == second
    assert {b for _, b in first} == {0, 1}


def test_jump_time_on_a_long_dark_state_plateau(environment):
    _, precision = environment
    dark, e0, e1, f0, f1 = (hb.Ket() for _ in range(5))
    hb.HilbertSpace(dark, e0, e1, f0, f1)
    rate = 1e8
    omega = rate / 3
    L = math.sqrt(rate) * (f0 @ hb.dag(e0) + f1 @ hb.dag(e1))
    dynamics = hb.coherent(omega * (e1 @ hb.dag(e1))) + hb.dissipator(L)
    initial = dark / math.sqrt(2) + (e0 + e1) / 2
    threshold = .51

    class Draws:
        random = staticmethod(iter((threshold, .3, .2)).__next__)

    jump = -math.log(2 * threshold - 1) / rate
    expected = (f0 + np.exp(-1j * omega * jump) * f1) / math.sqrt(2)
    state = hb.sample_evolution(initial, dynamics, 1, rng=Draws())
    assert_allclose(hb.matrix(state), hb.matrix(expected), rtol=0, atol=3e-5 if precision == "fp32" else 2e-11)


@pytest.mark.parametrize("dark,threshold", [
    (0.5, math.nextafter(0.5, 1.0)),
    (0.5, math.nextafter(1.0, 0.0)),
    (0.5, 0.5),
    (0.0, 1e-250),
], ids=["above-dark-plateau", "immediate", "on-dark-plateau", "rare-survival"])
def test_diagonal_wait_resolves_probability_and_fast_relative_phase(environment, dark, threshold):
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(5)))
    _, e0, e1, g0, g1 = space.basis
    omega = 1024.
    channel = (g0 @ hb.dag(e0)) + (g1 @ hb.dag(e1))
    model = hb.coherent(omega * (e1 @ hb.dag(e1))) + hb.dissipator(channel)
    rho = np.zeros((5, 5), complex)
    rho[0, 0] = dark
    rho[1:3, 1:3] = (1 - dark) / 2
    state = hb.density(hb.operator(rho, source=space, target=space))

    class Draws:
        random = staticmethod(iter([threshold, .3, .1]).__next__)

    actual = hb.matrix(hb.sample_evolution(state, model, 1024., rng=Draws()))
    expected = np.zeros_like(rho)
    if threshold == dark:
        expected[0, 0] = 1
    else:
        delay = -math.log((threshold - dark) / (1 - dark))
        ket = np.array([1, np.exp(-1j * omega * delay)])
        expected[3:, 3:] = np.outer(ket, ket.conj()) / 2
    tol = 2e-6 if environment[1] == "fp32" else 3e-10
    assert_allclose(actual, expected, rtol=0, atol=tol)
    if dark == 0:
        class KetDraws:
            random = staticmethod(iter([threshold, .3, .1]).__next__)

        ket = hb.sample_evolution((e0 + e1) / math.sqrt(2), model, 1024., rng=KetDraws())
        assert_allclose(hb.matrix(ket)[3:, 0], [1 / math.sqrt(2), np.exp(-1j * omega * delay) / math.sqrt(2)],
                        rtol=0, atol=tol)


def test_diagonal_jump_preserves_tiny_survival_with_a_weak_channel(environment):
    g, e = hb.HilbertSpace(hb.Ket(), hb.Ket()).basis
    rate = 1e-20
    model = hb.dissipator(math.sqrt(rate) * (g @ hb.dag(e)))
    dtype = np.float32 if environment[1] == "fp32" else np.float64
    threshold = float(np.finfo(dtype).tiny)
    # The event is within the interval, but rate * threshold is below the
    # storage range. Conditioning on the jump must still leave only |g>.
    duration = (1 - math.log(threshold)) / rate
    for source, expected in ((e, g), (hb.density(e), hb.density(g))):
        class Draws:
            random = staticmethod(iter((threshold, .3, .1)).__next__)

        actual = hb.sample_evolution(source, model, duration, rng=Draws())
        assert_allclose(hb.matrix(actual), hb.matrix(expected), rtol=0, atol=4 * np.finfo(dtype).eps)


def test_relative_duration_survives_the_absolute_clock(environment):
    _, precision = environment
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    excited = e @ hb.dag(e)
    state = (g + e) / math.sqrt(2)
    duration, start = 1e-7, 1e9
    model = hb.coherent(1e7 * excited)
    expected = (g + np.exp(-1j) * e) / math.sqrt(2)
    tol = 2e-6 if precision == "fp32" else 2e-12
    assert_allclose(hb.matrix(hb.evolve(state, model, duration, start=start)), hb.matrix(expected), atol=tol)
    rho = hb.evolution_map(model, duration, start=start) @ hb.density(state)
    assert_allclose(hb.matrix(rho), hb.matrix(hb.density(expected)), atol=tol)
    with pytest.raises(ValueError, match="no representable interior time"):
        hb.evolve(state, hb.coherent(hb.sin(hb.t) * excited), duration, start=start)


def test_constant_trajectory_with_medium_dense_operators(environment):
    _, precision = environment
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(72)))
    g, e, *_, unused = space.basis
    H = 180 * (g @ hb.dag(e) + e @ hb.dag(g))
    model = hb.coherent(H) + hb.dissipator(e @ hb.dag(unused))
    duration = .31
    state = hb.sample_evolution(g, model, duration)
    expected = hb.matrix(math.cos(180 * duration) * g - 1j * math.sin(180 * duration) * e)
    assert_allclose(hb.matrix(state), expected, rtol=0, atol=2e-5 if precision == "fp32" else 2e-10)


@pytest.mark.parametrize("coupling", [3.0, 2.0], ids=["diagonalizable", "exceptional-point"])
def test_constant_nojump_blocks_retain_jump_phase_and_spectator(environment, coupling):
    _, precision = environment
    matter = hb.HilbertSpace(*(hb.Ket() for _ in range(72)))
    g0, g1, e0, e1 = matter.basis[:4]
    s0, s1 = hb.Ket(), hb.Ket()
    hb.HilbertSpace(s0, s1)
    emission = math.sqrt(2) * (g0 @ hb.dag(e0)) + math.sqrt(10) * (g1 @ hb.dag(e1))
    H = coupling * (e0 @ hb.dag(e1) + e1 @ hb.dag(e0)) + .4 * (g1 @ hb.dag(g1))
    initial = ((hb.joint(e0, s0)) + (hb.joint(e1, s1))) / math.sqrt(2)
    model = hb.coherent(H) + hb.dissipator(emission)

    duration, jump_time = .3, .1
    # At coupling=2 the two eigenvectors of this drift coalesce.
    drift = np.array([[-1, -1j * coupling], [-1j * coupling, -5]])
    before = expm(jump_time * drift) / math.sqrt(2)
    threshold = np.linalg.norm(before)**2
    after = np.array([math.sqrt(2), math.sqrt(10) * np.exp(-.4j * (duration - jump_time))])[:, None] * before
    after /= np.linalg.norm(after)
    expected = np.zeros((matter.dim, 2), dtype=complex)
    expected[:2] = after
    for rtol in (None, 1e-12) if precision == "fp64" else (None,):
        class Draws:
            random = staticmethod(iter((threshold, .4, .5)).__next__)

        final = hb.sample_evolution(initial, model, duration, rng=Draws(), rtol=rtol)
        assert_allclose(hb.matrix(final).reshape(expected.shape), expected, rtol=0,
                        atol=2e-5 if precision == "fp32" else 3e-11)


@pytest.mark.parametrize("prepared", [True, False], ids=["prepared-wait", "direct-wait"])
def test_waiting_uses_drift_band_but_retains_the_absolute_jump_phase(environment, prepared):
    from hilbera import _core
    from hilbera.backends.native_generator import solver_options
    from hilbera.numerics.coordinates import export_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    g0, g1, e = hb.Ket(), hb.Ket(), hb.Ket()
    hb.HilbertSpace(g0, g1, e)
    up, down = hb.Ket(), hb.Ket()
    hb.HilbertSpace(up, down)
    omega, start, delay = 20_000., 4036.152, .13
    beat, amplitude, duration = 7.3, .7, .4
    L = ((g0 @ hb.dag(e)) + hb.harmonic(omega) * (g1 @ hb.dag(e))) / math.sqrt(2)
    H = amplitude * hb.cos(beat * hb.t) * (up @ hb.dag(down) + down @ hb.dag(up))
    initial, model = hb.joint(e, up), hb.coherent(H) + hb.dissipator(L)
    exe = execution()
    kernel = _core.prepare_native(exe._native, model._native, initial.space._native).full
    assert kernel.waiting_frequency == pytest.approx(beat)

    class Draws:
        random = staticmethod(iter((math.exp(-delay), .4, .5)).__next__)

    rtol = 1e-11 if precision == "fp64" else None
    if prepared:
        state = hb.sample_evolution(initial, model, duration, start=start, max_step=.05,
                                    rtol=rtol, rng=Draws())
        actual = hb.matrix(state)
    else:
        # Exercise the shared joint loop with no prepared waiting flow. The
        # native mathematical guard uses the drift band, while the original
        # ordered amplitude still evaluates its absolute 20 kHz phase.
        options = kernel.options(solver_options(exe, start, duration, rtol, None, .05, timed=True), True)
        state = kernel.core.once(exe._native.dense(initial._expression._native), options,
                                 False, Draws().random)
        actual = export_array(exe, state)
    matter = (g0 + np.exp(1j * omega * (start + delay)) * g1) / math.sqrt(2)
    theta = amplitude / beat * (math.sin(beat * (start + duration)) - math.sin(beat * start))
    expected = hb.joint(matter, math.cos(theta) * up - 1j * math.sin(theta) * down)
    assert_allclose(actual, hb.matrix(expected), rtol=0,
                    atol=2e-3 if precision == "fp32" else 5e-8)


@pytest.mark.parametrize("mixed", [False, True], ids=["ket", "mixed"])
def test_product_waiting_preserves_the_collective_jump_and_spectator(environment, mixed):
    from hilbera.dynamics.preparation import prepare_dynamics
    from hilbera.numerics.execution import execution

    _, precision = environment
    A, B = (hb.HilbertSpace(*(hb.Ket() for _ in range(n))) for n in ((3, 2) if mixed else (12, 11)))
    gA, eA, *_ = A.basis
    gB, eB, *_ = B.basis
    vac, a, b, s0, s1 = (hb.Ket() for _ in range(5))
    hb.HilbertSpace(vac, a, b)
    hb.HilbertSpace(s0, s1)

    omega_A, omega_B, gamma, jump_time = 7.2, -3.5, 2.0, .13
    H = omega_A * (eA @ hb.dag(eA)) + omega_B * (eB @ hb.dag(eB))
    LA = math.sqrt(gamma) * (gA @ hb.dag(eA))
    LB = math.sqrt(gamma) * (gB @ hb.dag(eB))
    occupied = (a @ hb.dag(a)) + (b @ hb.dag(b))
    write = LA @ (a @ hb.dag(vac)) + LB @ (b @ hb.dag(vac))
    model = hb.coherent(H) + hb.dissipator(write) + hb.dissipator(LA @ occupied) + hb.dissipator(LB @ occupied)
    def state_from_paths(left, right):
        superposition = (left + right) / math.sqrt(2)
        return hb.density(.6 * hb.density(superposition) + .4 * hb.density(left)) if mixed else superposition

    initial = state_from_paths((hb.joint(hb.joint(hb.joint(eA, gB), vac), s0)), (hb.joint(hb.joint(hb.joint(gA, eB), vac), s1)))
    if precision == "fp64":
        prepared = prepare_dynamics(model, initial.space, execution()).generator
        kernel = prepared.full
        assert kernel.factor_modes
        waiting = kernel.waiting(.4, mixed=mixed)
        assert waiting is not None
        assert kernel.waiting(.4, mixed=mixed) is waiting

    class Draws:
        random = staticmethod(iter((math.exp(-gamma * jump_time), .68, .31)).__next__)

    state = hb.sample_evolution(initial, model, .4, rng=Draws())
    expected = state_from_paths(
        np.exp(-1j * omega_A * jump_time) * (hb.joint(hb.joint(hb.joint(gA, gB), a), s0)),
        np.exp(-1j * omega_B * jump_time) * (hb.joint(hb.joint(hb.joint(gA, gB), b), s1)),
    )
    assert_allclose(hb.matrix(state), hb.matrix(expected), rtol=0, atol=2e-5 if precision == "fp32" else 1e-10)


def test_continuation_does_not_download_state(environment):
    from hilbera.numerics.execution import execution

    _, precision = environment
    g, e, vac, photon = hb.Ket(), hb.Ket(), hb.Ket(), hb.Ket()
    matter, field = hb.HilbertSpace(g, e), hb.HilbertSpace(vac, photon)
    X = g @ hb.dag(e) + e @ hb.dag(g)
    stage = hb.coherent(hb.exp(-hb.t**2) * X)
    emit = hb.dissipator((g @ hb.dag(e)) @ (photon @ hb.dag(vac)))
    instrument = hb.Instrument({0: [hb.dag(vac)], 1: [hb.dag(photon)]})
    click = hb.instrument_map(instrument, 1)
    U = hb.at_time((g @ hb.dag(g)) + hb.exp(1j * hb.t) * (e @ hb.dag(e)), 0.3)

    runtime = execution().runtime
    # The first public density call may read back small eigenvalue/residual
    # arrays while preparing its numerical propagator. Reusing that model in
    # the continuing protocol must not download resident state arrays.
    warm_state = hb.sample_evolution(e, stage, 0.1)
    hb.evolve(hb.joint(U @ warm_state, vac), emit, 0.3)
    before = runtime.host_download_count
    state = hb.sample_evolution(e, stage, 0.1)
    joint = hb.joint(U @ state, vac)
    unconditional = hb.evolve(joint, emit, 0.3)
    weighted = click @ unconditional
    p = hb.trace(weighted)
    assert 0.2 < p.real < 0.3
    measured, state = hb.measure(joint, instrument)
    assert measured == 0 and state.space == matter
    final = hb.sample_evolution(state, stage, 0.1, start=0.4)
    reduced = hb.partial_trace(unconditional, over=field)
    assert hb.trace(reduced).real == pytest.approx(1, abs=2e-6)
    hb.synchronize()
    assert runtime.host_download_count == before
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
    inherited = hb.evolve(state, model, 0.25)
    assert hb.matrix(inherited).dtype == before.dtype
    converted = hb.transfer(state)
    end = hb.evolve(state, model, 0.25, start=0.25, backend="native", precision=destination)
    assert_allclose(hb.matrix(end), [[math.cos(0.5)], [-1j * math.sin(0.5)]], atol=4e-6)
    assert hb.matrix(end).dtype == hb.matrix(converted).dtype

    if backend == "cuda":
        hb.configure(backend="cuda", precision=precision)
        with pytest.raises(ValueError, match="CUDA does not evaluate Python time callbacks"):
            hb.evolve(g, hb.coherent(hb.time_coefficient(lambda t: t) * X), 0.25)


def test_weighted_map_solve_and_refinement_use_the_active_device(environment):
    _, precision = environment
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    ground, excited = g @ hb.dag(g), e @ hb.dag(e)
    weighted = hb.kraus_map([math.sqrt(0.2) * hb.identity(space)])
    evolve_map = hb.evolution_map(hb.dissipator(g @ hb.dag(e)), 0.4)
    equation = hb.identity_map() - (weighted @ evolve_map)
    rhs = 0.3 * hb.density(e)
    solution = hb.solve(equation, rhs)
    eps = 3e-6 if precision == "fp32" else 2e-10
    assert hb.trace(solution).real == pytest.approx(0.3 / 0.8, abs=eps)
    assert_allclose(hb.matrix(equation @ solution), hb.matrix(rhs), atol=eps)

    psi = (g + e) / math.sqrt(2)
    instrument = hb.Instrument({"label": [ground, excited]})
    _, state = hb.measure(psi, instrument)
    assert isinstance(state, hb.DensityOperator)
    assert_allclose(hb.matrix(state), np.eye(2) / 2, atol=eps)
    refined, pure = hb.measure(psi, instrument.refine())
    assert refined[0] == "label"
    assert isinstance(pure, hb.Ket)


def test_local_kraus_keeps_spectator_coherence_without_joint_operators(environment):
    from hilbera.numerics.execution import execution

    _, precision = environment
    a, b, f, n0, n1, x, y = (hb.Ket() for _ in range(7))
    hb.HilbertSpace(a, b, f)
    counter = hb.HilbertSpace(n0, n1)
    hb.HilbertSpace(x, y)
    psi = ((hb.joint(hb.joint(a, n0), x)) + 1j * (hb.joint(hb.joint(b, n1), y))) / math.sqrt(2)
    P0, P1 = n0 @ hb.dag(n0), n1 @ hb.dag(n1)
    keep = hb.Instrument({0: [P0, P1]})
    discard = hb.Instrument({0: [hb.dag(n0), hb.dag(n1)]})
    ket_terms = [hb.joint(hb.joint(a, n0), x), hb.joint(hb.joint(b, n1), y)]
    expected_joint = sum((hb.matrix(hb.density(term)) for term in ket_terms)) / 2
    expected_reduced = (hb.matrix(hb.density(hb.joint(a, x))) + hb.matrix(hb.density(hb.joint(b, y)))) / 2
    weighted = hb.instrument_map(discard, 0)
    context = execution()._native
    context.clear()
    shape = (psi.space.dim, psi.space.dim)
    tol = 2e-6 if precision == "fp32" else 2e-12
    for state in (psi, hb.density(psi)):
        before = context.operator_materializations.get(shape, 0)
        kept, reduced = hb.measure(state, keep)[1], hb.measure(state, discard)[1]
        assert context.operator_materializations.get(shape, 0) == before
        assert_allclose(hb.matrix(kept), expected_joint, atol=tol)
        assert_allclose(hb.matrix(reduced), expected_reduced, atol=tol)
    before = context.operator_materializations.get(shape, 0)
    mapped = weighted @ hb.density(psi)
    assert context.operator_materializations.get(shape, 0) == before
    assert_allclose(hb.matrix(mapped), expected_reduced, atol=tol)


def test_rare_coarse_outcome_normalizes_amplitudes_before_forming_density(environment):
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    P, Q = g @ hb.dag(g), e @ hb.dag(e)
    amplitude = 1e-20
    instrument = hb.Instrument({
        0: [math.sqrt(1 - amplitude**2) * hb.identity(space)],
        1: [amplitude * P, amplitude * Q],
    })
    _, rare = hb.measurement_outcomes((g + e) / math.sqrt(2), instrument)
    assert rare.probability == pytest.approx(amplitude**2, rel=2e-6, abs=0)
    assert isinstance(rare.state, hb.DensityOperator)
    assert_allclose(hb.matrix(rare.state), np.eye(2) / 2, atol=2e-6)


def test_small_cross_block_coupling_is_not_treated_as_zero(environment):
    g, e = hb.Ket(), hb.Ket()
    ground, excited = hb.HilbertSpace(g), hb.HilbertSpace(e)
    space = ground | excited
    transition = g @ hb.dag(e)
    model = hb.coherent(1e-16 * (transition + hb.dag(transition)))
    initial = hb.density(space.inclusion(ground) @ g)
    from hilbera.numerics.effective_space import effective_coordinates
    assert effective_coordinates(model._on(space), initial._expression).dim == 4
    result = hb.matrix(hb.evolve(initial, model, .2))
    assert result[0, 1].imag > 0
    assert_allclose(result[0, 1], 2e-17j, rtol=2e-6, atol=0)


def test_constant_density_spectrum_preserves_phase_and_rejects_defective_basis(environment):
    from hilbera._core import SpectralDensity
    from hilbera.numerics.execution import execution

    runtime = execution().runtime
    if not runtime.eigenbasis_limit:
        pytest.skip("this build has no general eigensolver for spectral acceleration")
    tol = 1e-9

    def prepare(generator):
        sparse = csr_array(generator)
        csr = runtime.sparse(*sparse.shape, sparse.indptr.tolist(), sparse.indices.tolist(), sparse.data.tolist())
        return SpectralDensity(runtime, csr)

    # Decay between the two energy eigenstates gives four distinct modes.
    omega = 500
    rate = 0.8
    I, X = np.eye(2), np.array([[0, 1], [1, 0]])
    U = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    generator = -1j * omega * (np.kron(I, X) - np.kron(X, I))
    jump = math.sqrt(rate) * np.outer(U[:, 0], U[:, 1])
    loss = jump.T @ jump
    generator += np.kron(jump, jump) - 0.5 * (np.kron(I, loss) + np.kron(loss, I))
    rho = runtime.upload(4, 1, np.array([1, 0, 0, 0], dtype=np.complex128).tobytes())
    flow = prepare(generator)
    for duration in (0.87, 0.53):
        out = flow.apply(rho, duration, tol)
        assert out is not None
        actual = np.frombuffer(runtime.download(out), dtype=np.complex128)
        p = math.exp(-rate * duration) / 2
        coherence = np.exp((-rate / 2 - 2j * omega) * duration) / 2
        expected = U @ np.array([[1-p, coherence], [coherence.conjugate(), p]]) @ U.T
        assert_allclose(actual, expected.ravel(order="F"), atol=tol)

    # A slow mode passes while phase rounding excludes the fast mode. The
    # latter must fail even as a tiny RHS batched beside a much larger one.
    separated = prepare(np.diag([0, 1e9j]))

    def columns(data):
        entries = np.asarray(data, dtype=np.complex128)
        return runtime.upload(*entries.shape, entries.tobytes(order="F"))

    stable = columns([[1, 1e-12], [0, 0]])
    accepted = separated.apply(stable, 1., tol)
    assert accepted is not None
    assert_allclose(np.frombuffer(runtime.download(accepted), dtype=np.complex128),
                    [1, 0, 1e-12, 0], rtol=tol, atol=0)
    assert separated.apply(columns([[1, 0], [0, 1e-12]]), 1., tol) is None

    # A trace-preserving three-state cascade with repeated decay rates
    # has a Jordan block. Its evolution is valid, but not via eigenvectors.
    defective = prepare([[0, 1, 0], [0, -1, 1], [0, 0, -1]])
    population = runtime.upload(3, 1, np.array([0, 0, 1], dtype=np.complex128).tobytes())
    assert defective.apply(population, 0.4, tol) is None


def test_large_joint_channel_keeps_the_emission_phase_without_dense_lowering(environment):
    from hilbera.numerics.execution import execution

    _, precision = environment
    A, B, P, Q = [hb.HilbertSpace(*(hb.Ket() for _ in range(dim))) for dim in (8, 11, 2, 2)]
    ag, ae, lost_a, *_ = A.basis
    bg, be, lost_b, *_ = B.basis
    p0, p1 = P.basis
    q0, q1 = Q.basis
    joint = (A & B) & (P & Q)
    vacuum = hb.joint(p0, q0)
    initial = hb.joint(((hb.joint(ae, bg)) + (hb.joint(ag, be))) / math.sqrt(2), vacuum)
    a = (ag @ hb.dag(ae)) @ (p1 @ hb.dag(p0)) @ (q0 @ hb.dag(q0))
    b = (bg @ hb.dag(be)) @ (p0 @ hb.dag(p0)) @ (q1 @ hb.dag(q0))
    gamma, loss, omega = 2.0, 0.4, 5.7
    L = math.sqrt(gamma) * (a + hb.harmonic(omega) * b)
    model = (hb.coherent(0.31 * (ae @ hb.dag(ae) + be @ hb.dag(be))) + hb.dissipator(L)
             + hb.dissipator(math.sqrt(loss) * (lost_a @ hb.dag(ae)))
             + hb.dissipator(math.sqrt(loss) * (lost_b @ hb.dag(be))))
    dipole_a, dipole_b = hb.joint(p1, q0), hb.joint(p0, q1)
    instrument = hb.Instrument({
        "+": [hb.dag((dipole_a + dipole_b) / math.sqrt(2))],
        "-": [hb.dag((dipole_a - dipole_b) / math.sqrt(2))],
        "vacuum": [hb.dag(vacuum), hb.dag(hb.joint(p1, q1))],
    })
    context = execution()._native
    context.clear()
    start, jump_at = 0.18, 0.37

    class Draws:
        draws = iter((math.exp(-(gamma + loss) * jump_at), 0.1, 0.5))

        def random(self):
            return next(self.draws)

    end = hb.sample_evolution(initial, model, 0.52, start=start, rng=Draws())
    bright, dark, empty = hb.measurement_outcomes(end, instrument)
    assert context.materializations.get((joint.dim, joint.dim), 0) == 0
    expected = (1 + math.cos(omega * (start + jump_at))) / 2
    tol = 3e-5 if precision == "fp32" else 2e-9
    assert bright.probability == pytest.approx(expected, abs=tol)
    assert dark.probability == pytest.approx(1 - expected, abs=tol)
    assert empty.probability == 0 and bright.state.space == A & B


def test_sparse_exponential_action_on_stiff_defective_generator(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    exe = execution()
    dim, rate, duration = 104, 60.0, 0.7
    # Non-normal triangular generator with a single eigenvalue and no
    # eigenbasis. The exact first column is a scaled Poisson distribution.
    shift = -rate + 240j
    A = diags(([shift] * dim, [rate] * (dim - 1)), (0, -1), shape=(dim, dim), format="csr")
    flow = SparseFlow(exe.runtime, [(0., exe.runtime.sparse(dim, dim, A.indptr.tolist(), A.indices.tolist(),
                                                          A.data.tolist()))])
    initial = upload_array(exe, [[1], *([[0]] * (dim - 1))])
    rtol, atol = exe.tolerances
    values = export_array(exe, flow.apply(initial, Options(0., duration, rtol, atol, math.inf))).ravel()
    p = math.exp(-rate * duration)
    expected = [p]
    for i in range(1, dim):
        p *= rate * duration / i
        expected.append(p)
    assert_allclose(values, np.exp(240j * duration) * np.array(expected),
                    rtol=0, atol=2e-6 if precision == "fp32" else 5e-10)


def test_krylov_accounts_for_delayed_nonnormal_amplification(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution()
    size = 120
    rates = [1.] * 20 + [100.] * (size - 21)
    generator = diags([rates], [-1], shape=(size, size), format="csr")
    csr = (generator.indptr.tolist(), generator.indices.tolist(), generator.data.tolist())
    resident = exe.runtime.sparse(size, size, *csr)
    flows = (SparseFlow(exe.runtime, size, *csr), SparseFlow(exe.runtime, [(0., resident)], 100.),
             SparseFlow(exe.runtime, [(0., resident)]))
    expected = np.ones(size)
    for j, rate in enumerate(rates, 1):
        expected[j] = expected[j - 1] * rate / j
    assert expected[99] > 100.
    initial = upload_array(exe, np.eye(size, 1))
    options = Options(0., 1., *exe.tolerances, math.inf)
    for flow in flows:
        actual = export_array(exe, flow.apply(initial, options))[:, 0]
        assert_allclose(actual, expected, rtol=4e-5 if exe.fp32 else 2e-10, atol=1e-17)


def test_csr_conjugate_pairs_bound_the_stored_generator(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution()
    size = 64
    # Broad coherent band, weak one-way couplings and level-dependent losses.
    # Use binary fractions so reversals and duplicated input terms can be
    # assembled exactly, even when the small difference is lost by an FP32 cast.
    upper = 720 + np.arange(size - 1) + 256j
    diagonal = -.25 - np.arange(size) / 256
    matrix = diags([-upper.conj(), diagonal, upper], [-1, 0, 1], format="csr").toarray()
    matrix[10, 3] = .375 - .5j
    matrix[13, 25] = -.125j
    matrix[12, 11] += 2.**-18
    offsets, columns, values = [0], [], []
    for row in matrix:
        for col in np.flatnonzero(row)[::-1]:
            columns.extend([int(col), int(col)])
            values.extend([row[col] + 2.**30, -2.**30])
        offsets.append(len(values))
    flow = SparseFlow(exe.runtime, size, offsets, columns, values)
    options = Options(0., .09, *exe.tolerances, math.inf)
    # Change only the lower coherent band's sign: the old radius using |Aij|
    # priced both generators identically. The skew-Hermitian part now cancels
    # from the real extent and admits a cheaper oscillatory polynomial.
    other = matrix.copy()
    i = np.arange(size - 1)
    other[i + 1, i] *= -1
    other = csr_array(other)
    real_band = SparseFlow(exe.runtime, size, other.indptr.tolist(), other.indices.tolist(), other.data.tolist())
    assert flow.action_work(options) < real_band.action_work(options)
    x = np.exp(.23j * np.arange(size)[:, None] * np.array([1., 3.]))
    dtype = np.complex64 if exe.fp32 else np.complex128
    expected = expm(options.duration * matrix.astype(dtype).astype(complex)) @ x.astype(dtype)
    actual = export_array(exe, flow.apply(upload_array(exe, x), options))
    assert_allclose(actual, expected, rtol=0, atol=5e-5 if exe.fp32 else 1e-9)


def test_sparse_oscillatory_jordan_blocks_preserve_each_column(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution()
    size, duration = 192, .27
    dtype = np.complex64 if exe.fp32 else np.complex128
    # Each pair is defective. The off-diagonal term survives even in the
    # very small input column, which carries an unnormalized branch weight.
    frequencies = np.linspace(-2500., 2500., size // 2)
    rates = np.linspace(.01, 2., size // 2)
    diagonal = (-rates + 1j * frequencies).astype(dtype).astype(complex)
    coupling = (.7 * rates).astype(dtype).astype(complex)
    subdiagonal = np.zeros(size - 1)
    subdiagonal[::2] = coupling.real
    matrix = diags([np.repeat(diagonal, 2), subdiagonal], [0, -1], format="csr")
    flow = SparseFlow(exe.runtime, size, matrix.indptr.tolist(), matrix.indices.tolist(), matrix.data.tolist())
    rng = np.random.default_rng(83)
    inputs = (rng.normal(size=(size, 3)) + 1j * rng.normal(size=(size, 3))).astype(dtype)
    inputs *= [1., 1e-10, 0.]
    # The first column is an exact eigenvector. Its cheap Arnoldi endpoint
    # must survive a switch to a block polynomial for the broad second one.
    inputs[:, 0] = 0
    inputs[-1, 0] = 1
    expected = inputs.astype(complex)
    expected[1::2] += (duration * coupling)[:, None] * inputs[::2]
    expected *= np.repeat(np.exp(duration * diagonal), 2)[:, None]
    options = Options(0., duration, *exe.tolerances, math.inf)
    result = export_array(exe, flow.apply(upload_array(exe, inputs), options))
    scale = np.array([1., 1e-10, 1.])
    assert_allclose(result / scale, expected / scale, rtol=0, atol=2e-4 if exe.fp32 else 3e-10)


@pytest.mark.parametrize("dim, matrix_free, rates", [
    (144, False, (5., 5.)), (257, True, (5., 5.)), (257, True, (2., 15.)),
])
def test_constant_sparse_amplitude_transfers_the_phase_at_the_jump(environment, dim, matrix_free, rates):
    from hilbera.numerics.execution import execution

    _, precision = environment
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(dim)))
    g, e, sink_g, sink_e, *_ = space.basis
    omega, jump_time = (720. if rates[0] == rates[1] else 1800.), .073
    H = (omega / 2) * (g @ hb.dag(e) + e @ hb.dag(g))
    L = math.sqrt(rates[0]) * (sink_g @ hb.dag(g)) + math.sqrt(rates[1]) * (sink_e @ hb.dag(e))
    drift = -np.diag(rates) / 2 - .5j * omega * np.array([[0, 1], [1, 0]])
    before = expm(jump_time * drift)[:, 0]
    threshold = np.vdot(before, before).real
    context = execution()._native
    context.clear()

    class Draws:
        draws = iter((threshold, 0.5, 0.1))

        def random(self):
            return next(self.draws)

    end = hb.sample_evolution(g, hb.coherent(H) + hb.dissipator(L), 0.13, rng=Draws())
    if matrix_free:
        assert context.materializations.get((space.dim, space.dim), 0) == 0
    after = np.sqrt(rates) * before
    after /= np.linalg.norm(after)
    expected = after[0] * sink_g + after[1] * sink_e
    assert_allclose(hb.matrix(end), hb.matrix(expected), rtol=0, atol=6e-5 if precision == "fp32" else 1e-9)


def test_fast_phase_at_a_jump_from_a_proper_krylov_subspace(environment):
    # Only the first eight levels rotate. Jumping to the eight sinks freezes
    # the relative phases, making an event-time error visible in the endpoint.
    n, dim, omega, delay = 8, 18, 1.2e5, .007
    rng = np.random.default_rng(93)
    active = np.diag(np.linspace(-omega, omega, n)).astype(complex)
    active += .44j * omega * (np.eye(n, k=1) - np.eye(n, k=-1))
    rates = np.linspace(40, 120, n)
    h = np.zeros((dim, dim), complex)
    jump = np.zeros_like(h)
    h[:n, :n] = active
    jump[n:2*n, :n] = np.diag(np.sqrt(rates))
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(dim)))
    model = (hb.coherent(hb.operator(h, source=space, target=space)) +
             hb.dissipator(hb.operator(jump, source=space, target=space)))
    y = rng.normal(size=n) + 1j * rng.normal(size=n)
    y /= np.linalg.norm(y)
    before = expm(delay * (-1j * active - np.diag(rates) / 2)) @ y

    class Draws:
        random = staticmethod(iter([np.vdot(before, before).real, .25, .01]).__next__)

    psi = hb.ket(np.pad(y, (0, dim-n)), space=space)
    end = hb.matrix(hb.sample_evolution(psi, model, .027, rng=Draws())).ravel()
    expected = np.zeros(dim, complex)
    expected[n:2*n] = np.sqrt(rates) * before
    expected /= np.linalg.norm(expected)
    aligned = expected * np.exp(1j * np.angle(np.vdot(expected, end)))
    assert np.linalg.norm(end - aligned) < (7e-3 if environment[1] == "fp32" else 2e-8)


def test_rectangular_sparse_kraus_preserves_label_weight_without_dense_coordinates(environment):
    from hilbera.numerics.execution import execution

    _, precision = environment
    dim = 129
    G, E, T = (hb.HilbertSpace(*(hb.Ket() for _ in range(dim))) for _ in range(3))
    source = G | E
    columns = np.arange(dim)

    def projection(offset):
        coordinates = csr_array((np.ones(dim), (columns, offset + columns)), shape=(dim, 2 * dim))
        return hb.operator(coordinates, source=source, target=T)

    instrument = hb.Instrument({0: [projection(0)], 1: [projection(dim)]})
    state = ((source.inclusion(G) @ G.basis[3]) + 1j * (source.inclusion(E) @ E.basis[7])) / math.sqrt(2)
    context = execution()._native
    context.clear()
    for outcome in hb.measurement_outcomes(state, instrument):
        j = (3, 7)[outcome.outcome]
        assert outcome.probability == pytest.approx(0.5)
        assert outcome.state.space == T
        assert abs(hb.scalar_value(hb.dag(T.basis[j]) @ outcome.state)) == pytest.approx(1)

    mapped = hb.instrument_map(instrument, 1) @ hb.density(state)
    assert context.materializations.get((dim, 2 * dim), 0) == 0
    target = 0.5 * hb.matrix(hb.density(T.basis[7]))
    assert_allclose(hb.matrix(mapped), target, atol=2e-7 if precision == "fp32" else 2e-12)


def test_dense_exponential_on_a_complex_jordan_block(environment):
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    exe = execution()
    shift = -0.25 + 5j
    generator = np.diag(np.full(9, shift)) + np.diag(np.ones(8), 1)
    matrix = upload_array(exe, generator)
    tolerance = 3e-5 if precision == "fp32" else 3e-13
    for t in (-0.1, 1e-6, 0.01, 0.3, 4.0):
        expected = sum(np.diag(np.full(9 - k, t**k / math.factorial(k)), k) for k in range(9))
        actual = export_array(exe, exe.runtime.expm(matrix, t))
        assert_allclose(actual, np.exp(t * shift) * expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("storage", ["dense", "csr"])
def test_checked_period_power_for_multiple_rhs(environment, storage):
    from hilbera._core import LinearFlow, Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution()
    dim, omega, start = 36, 3.0, .17
    period = 2 * math.pi / omega
    swaps = np.kron(np.eye(dim // 2), [[0, 1], [1, 0]])
    if storage == "dense":
        mode = upload_array(exe, -.5j * swaps)
        flow = LinearFlow(exe.runtime, [(omega, mode), (-omega, mode)], period)
    else:
        csr = csr_array(-.5j * swaps)
        mode = exe.runtime.sparse(dim, dim, csr.indptr.tolist(), csr.indices.tolist(), csr.data.tolist())
        flow = SparseFlow(exe.runtime, [(omega, mode), (-omega, mode)], period=period)
    # A shorter request at the same phase may reuse the first, tighter
    # period pair. Moving the start changes the monodromy and the tail.
    for t0, cycles, columns in ((start, 8, np.eye(dim)), (start, 5, swaps[:, ::2]),
                                (start + .41, 5, swaps[:, ::2])):
        duration = cycles * period + .37
        options = Options(t0, duration, *exe.tolerances, math.inf)
        angle = (math.sin(omega * (t0 + duration)) - math.sin(omega * t0)) / omega
        expected = math.cos(angle) * np.eye(dim) - 1j * math.sin(angle) * swaps
        actual = export_array(exe, flow.apply(upload_array(exe, columns), options))
        assert_allclose(actual, expected @ columns, rtol=0, atol=8e-5 if exe.fp32 else 2e-9)


def test_adaptive_multiple_jump_times_agree_with_piecewise_phases():
    ground, excited = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(ground, excited)
    z = ground @ hb.dag(ground) - excited @ hb.dag(excited)
    x = ground @ hb.dag(excited) + excited @ hb.dag(ground)
    model = hb.coherent(hb.time_coefficient(lambda t: 1 + .4 * t) * z) + hb.dissipator(x)
    intervals, start, tail = (.08, .13, .09, .17), 3.5, .15

    class Draws:
        random = staticmethod(iter([u for h in intervals for u in (math.exp(-h), .25)] + [.1]).__next__)

    psi = np.array([1., 1j]) / math.sqrt(2)
    result = hb.sample_evolution(hb.ket(psi, space=space), model, sum(intervals) + tail, start=start, rng=Draws(),
                            rtol=1e-11, atol=1e-13, backend="native", precision="fp64")
    t = start
    for index, h in enumerate((*intervals, tail)):
        theta = h * (1 + .4 * (t + h / 2))
        psi = np.exp([-1j * theta, 1j * theta]) * psi
        if index < len(intervals):
            psi = psi[::-1]
        t += h
    assert_allclose(hb.matrix(result).ravel(), psi, atol=3e-11, rtol=0)


def test_dense_constant_flow_returns_the_requested_operator(environment):
    from hilbera._core import LinearFlow, Options
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution()
    a = np.diag([-1+2j]*4) + np.diag([.3, .6, -.2], 1)
    mode = upload_array(exe, a)
    flow = LinearFlow(exe.runtime, [(0., mode)], math.inf)
    for dt in (0., .31):
        options = Options(.2, dt, *exe.tolerances, math.inf)
        out = flow.matrix(options)
        assert_allclose(export_array(exe, out), expm(dt * a),
                        atol=2e-6 if exe.fp32 else 1e-13)
    timed = LinearFlow(exe.runtime, [(1., mode)], math.inf)
    assert timed.matrix(options) is None


def test_sparse_endpoint_and_independent_weighted_columns(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    exe = execution()
    n = 130
    # A Jordan chain with an exact lower-triangular exponential. Two
    # independent columns have very different weights and starting rows.
    rate = -0.75 + 1.25j
    A = diags([np.full(n, rate), np.ones(n - 1)], [0, -1], format="csr")
    csr = exe.runtime.sparse(n, n, A.indptr.tolist(), A.indices.tolist(), A.data.tolist())
    flow = SparseFlow(exe.runtime, [(0., csr)], abs(rate) + 1)
    inputs = np.eye(n)[:, [0, n // 2]] * [1e-6, 1.]
    rtol, atol = exe.tolerances
    for duration in (0.01, 5.):
        # Resolve the shape of the rare branch as well as its weight.
        options = Options(0., duration, rtol, atol * 1e-6, math.inf)
        expected = np.zeros((n, n), dtype=complex)
        value = np.exp(rate * duration)
        for k in range(n):
            j = np.arange(n - k)
            expected[j + k, j] = value
            value *= duration / (k + 1)
        matrix = export_array(exe, flow.matrix(options))
        output = export_array(exe, flow.apply(upload_array(exe, inputs), options))
        tol = 3e-5 if precision == "fp32" else 2e-9
        assert_allclose(matrix, expected, rtol=0, atol=tol)
        assert_allclose(output / [1e-6, 1.], (expected @ inputs) / [1e-6, 1.], rtol=0, atol=tol)


def test_diagonal_mixed_wait_keeps_the_coherence_at_a_collective_jump(environment):
    from hilbera.numerics.execution import execution

    space = hb.HilbertSpace(*(hb.Ket() for _ in range(4)))
    g0, g1, e0, e1 = space.basis
    omega, delay = 9., .37
    model = hb.coherent(omega * (e1 @ hb.dag(e1))) + hb.dissipator(g0 @ hb.dag(e0) + g1 @ hb.dag(e1))
    rho = np.zeros((4, 4), complex)
    rho[2:, 2:] = [[.4, .2], [.2, .6]]
    initial = hb.density(hb.operator(rho, source=space, target=space))
    kernel = hb._core.prepare_native(execution()._native, model._native, space._native).full
    assert kernel.static_drift.diagonal
    assert kernel.waiting(.6, True) is None

    class Draws:
        random = staticmethod(iter([math.exp(-delay), .25, .1]).__next__)

    final = hb.sample_evolution(initial, model, .6, rng=Draws())
    expected = np.zeros_like(rho)
    phase = np.diag([1., np.exp(-1j * omega * delay)])
    expected[:2, :2] = phase @ rho[2:, 2:] @ phase.conj().T
    assert_allclose(hb.matrix(final), expected, rtol=0, atol=3e-6 if environment[1] == "fp32" else 2e-12)


def test_stationary_diagonal_keeps_source_frequencies_until_phase_evaluation(environment):
    space = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    energies = np.array([1e8, 1e8 + .125, -1e8 - .75])
    model = hb.coherent(hb.operator(np.diag(energies), source=space, target=space))
    psi = hb.ket(np.ones(3) / math.sqrt(3), space=space)
    dt = .5
    expected = np.exp(-1j * dt * energies) / math.sqrt(3)
    tolerance = 2e-6 if environment[1] == "fp32" else 1e-13
    actual = hb.evolve(psi, model, dt)
    assert_allclose(hb.matrix(actual).ravel(), expected, rtol=0, atol=tolerance)

    # A uniform loss leaves the relative phases of the surviving ket intact.
    model += hb.dissipator(0.1 * hb.identity(space))
    survivor = hb.sample_evolution(psi, model, dt, rng=np.random.default_rng(324))
    assert_allclose(hb.matrix(survivor).ravel(), expected, rtol=0, atol=tolerance)


def test_exponential_carrier_and_long_interval_use_the_stored_rates(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    exe = execution()
    dtype = np.complex64 if precision == "fp32" else np.complex128
    for frequency, coupling, duration in ((1e12, .5, 1.), (2e-40, .5e-40, 1e40)):
        generator = np.array([[1j * frequency, coupling], [-coupling, 1j * frequency]], dtype=dtype)
        theta = float(generator[0, 1].real) * duration
        carrier = np.exp(1j * float(generator[0, 0].imag) * duration)
        expected = carrier * np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        actual = export_array(exe, exe.runtime.expm(upload_array(exe, generator), duration))
        tol = 2e-6 if precision == "fp32" else 1e-13
        assert_allclose(actual, expected, rtol=0, atol=tol)
        csr = exe.runtime.sparse(2, 2, [0, 2, 4], [0, 1, 0, 1], generator.ravel().tolist())
        flow = SparseFlow(exe.runtime, [(0., csr)], np.linalg.norm(generator.astype(complex), 1))
        options = Options(0., duration, *exe.tolerances, math.inf)
        first = flow.apply(upload_array(exe, [[1], [0]]), options)
        assert_allclose(export_array(exe, first)[:, 0], expected[:, 0], rtol=0, atol=tol)



def test_arnoldi_resolves_finite_residual_with_underflowing_square(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    exe = execution()
    rate = float(np.float32(1e-40)) if precision == "fp32" else 1e-200
    duration = 1. / rate
    csr = exe.runtime.sparse(2, 2, [0, 0, 1], [0], [rate])
    # The opaque CSR route must distinguish a nonzero stored rate from zero
    # even when its square underflows.
    flow = SparseFlow(exe.runtime, [(0., csr)])
    result = flow.apply(upload_array(exe, [[1], [0]]), Options(0., duration, *exe.tolerances, math.inf))
    assert_allclose(export_array(exe, result)[:, 0], [1, 1], atol=2e-6 if precision == "fp32" else 1e-13)


def test_arnoldi_preserves_small_input_column_weights(environment):
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    _, precision = environment
    exe = execution()
    n, duration = 256, 4.
    real = np.float32 if precision == "fp32" else np.float64
    rates = np.repeat(np.geomspace(.03, 12, n//2).astype(real), 2)
    feed = .9 * rates[:-1]
    feed[1::2] = 0
    a = diags([-rates, feed], [0, 1], format="csr")
    csr = exe.runtime.sparse(n, n, a.indptr.tolist(), a.indices.tolist(), a.data.tolist())
    flow = SparseFlow(exe.runtime, [(0., csr)], float(abs(a).sum(axis=0).max()))
    column = np.exp(1j * np.arange(n) / 9)
    # A small first column exercises its own Arnoldi acceptance before a
    # more expensive column can switch the whole remaining batch to Taylor.
    weights = np.array([1e-19, 1., 0.])
    value = upload_array(exe, column[:, None] * weights)
    rtol, atol = exe.tolerances
    result = export_array(exe, flow.apply(value, Options(0, duration, rtol, atol, np.inf)))
    reference = column.copy()
    reference[::2] += duration * feed[::2].astype(float) * column[1::2]
    reference *= np.exp(-duration * rates.astype(float))
    for index in (0, 1):
        assert_allclose(result[:, index] / weights[index], reference, atol=3*rtol)
    assert_array_equal(result[:, 2], 0)


def test_constant_sparse_components_restore_carriers_on_every_column(environment):
    from scipy.linalg import block_diag
    from hilbera._core import Options, SparseFlow
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    exe = execution()
    size, duration = 18, .37
    weights = [1., 1e-17, 3e4]
    x = np.exp(1j * np.arange(size)[:, None] / 3) * weights
    generators, endpoints = [], []
    for length, carrier in ((9, 1e8 + .25), (7, -1e8 - .6), (2, 0.)):
        drift = np.diag(-.2 + 1j*np.linspace(-.45, .35, length))
        drift += np.diag(np.full(length-1, .31-.14j), 1)
        if not carrier:
            drift[0, 0] = 0  # This component has a missing CSR diagonal.
        raw = drift + 1j * carrier * np.eye(length)
        generators.append(raw)
        endpoints.append(np.exp(1j*carrier*duration) * expm(duration*(raw - 1j*carrier*np.eye(length))))
    a = csr_array(block_diag(*generators))
    expected = block_diag(*endpoints)
    flow = SparseFlow(exe.runtime, size, a.indptr.tolist(), a.indices.tolist(), a.data.tolist())
    options = Options(0., duration, *exe.tolerances, np.inf)
    assert_allclose(export_array(exe, flow.matrix(options)), expected, atol=3e-6)
    result = export_array(exe, flow.apply(upload_array(exe, x), options))
    assert_allclose(result / weights, (expected @ x) / weights, atol=4e-6)
