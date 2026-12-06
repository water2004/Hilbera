from math import exp, log, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    NATIVE, DensityOperator, HilbertSpace, Ket, SpaceError, coherent, compile, dag, density,
    dissipator, evolve, evolve_once, expectation, identity, matrix, partial_trace,
    time_coefficient, trace,
)


def test_rectangular_transition_drives_only_after_explicit_embedding():
    g, ep, em = Ket(), Ket(), Ket()
    G, E = HilbertSpace(g), HilbertSpace(ep, em)
    O = G | E
    ey = (ep - em) / (1j * sqrt(2))
    transition = ey @ dag(g)
    with pytest.raises(SpaceError):
        coherent(transition)
    with pytest.raises(SpaceError):
        dissipator(transition)

    lifted = O.right @ transition @ dag(O.left)
    # The sum is Hermitian even though neither contribution is on its own.
    model = compile(coherent(pi / 2 * lifted) + coherent(pi / 2 * dag(lifted)))
    result = evolve(O.left @ g, model, 1.0)
    assert isinstance(result, Ket)
    assert result.space == O
    assert_allclose(matrix(result), -1j * matrix(O.right @ ey), atol=1e-12)


def test_local_dynamics_lift_only_into_a_compatible_state():
    g, e, n = Ket(), Ket(), Ket()
    O, N = HilbertSpace(g, e), HilbertSpace(n)
    H = e @ dag(e)
    L = g @ dag(e)
    psi = e & n
    model = coherent(H & identity(N)) + dissipator(L)
    result = evolve(psi, model, 0.5)
    expected = evolve(psi, coherent(H & identity(N)) + dissipator(L & identity(N)), 0.5)
    assert_allclose(matrix(result), matrix(expected))
    with pytest.raises(SpaceError):
        evolve(n, dissipator(L), 0.5)


def test_amplitude_decay_of_a_ket_preserves_spectator_coherence():
    g, e, n0, n1 = (Ket() for _ in range(4))
    O, N = HilbertSpace(g, e), HilbertSpace(n0, n1)
    spin = (n0 + 1j * n1) / sqrt(2)
    e_state, g_state = e & spin, g & spin
    rate, duration = 1.7, 0.6
    jump = sqrt(rate) * ((g @ dag(e)) & identity(N))

    result = evolve(e_state, dissipator(jump), duration)
    assert isinstance(result, DensityOperator)
    assert result.space == O & N
    survival = exp(-rate * duration)
    expected = survival * density(e_state) + (1 - survival) * density(g_state)
    assert_allclose(matrix(result), matrix(expected), rtol=0, atol=2e-9)
    assert trace(result) == pytest.approx(1, abs=1e-12)


def test_timed_hamiltonian_and_collapse_use_absolute_solver_time():
    a, b = Ket(), Ket()
    HilbertSpace(a, b)
    P = b @ dag(b)
    calls = []

    def amplitude(t):
        calls.append(t)
        return t + 0.5j

    L = time_coefficient(amplitude) * P
    H = L + dag(L)
    model = coherent(H) + dissipator(L)
    assert not calls
    assert len(model.coherent_terms) == len(model.collapse_terms) == 1

    start, duration = 0.6, 0.7
    end = start + duration
    psi = (a + b) / sqrt(2)
    result = evolve(psi, compile(model), duration, start=start, rtol=1e-10, atol=1e-12)

    # H_bb = 2t and L_bb = t + i/2, so rho_ab' = (2it - |L_bb|^2/2) rho_ab.
    phase = end**2 - start**2
    loss = ((end**3 - start**3) / 3 + duration / 4) / 2
    off_diagonal = np.exp(1j * phase - loss)
    expected = np.array([[1, off_diagonal], [off_diagonal.conjugate(), 1]]) / 2
    assert_allclose(matrix(result), expected, rtol=0, atol=2e-9)


def test_sampled_decay_endpoints_agree_with_analytic_and_lindblad_survival():
    g, e = Ket(), Ket()
    S = HilbertSpace(g, e)
    excited = e @ dag(e)
    rate, duration = 1.3, 0.75
    model = compile(dissipator(sqrt(rate) * (g @ dag(e))))
    rng = np.random.default_rng(153)
    shots = 1024
    survived = 0

    for _ in range(shots):
        endpoint = evolve_once(e, model, duration, rng=rng)
        assert isinstance(endpoint, Ket)
        assert endpoint.space is S
        p = expectation(endpoint, excited)
        fate = int(p.real > 0.5)
        assert p == pytest.approx(fate, abs=1e-10)
        survived += fate

    observed = survived / shots
    exact = exp(-rate * duration)
    deterministic = expectation(evolve(e, model, duration), excited)
    assert deterministic == pytest.approx(exact, abs=2e-9)
    # Two-sided Hoeffding bound: at most 1 in 10^6 false rejections for IID shots.
    bound = sqrt(log(2 / 1e-6) / (2 * shots))
    assert observed == pytest.approx(exact, abs=bound)
    assert observed == pytest.approx(deterministic.real, abs=bound)


def test_single_shot_can_carry_multiple_transitions_during_coherent_drive():
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    x = g @ dag(e) + e @ dag(g)
    excited = e @ dag(e)
    model = compile(coherent(pi / 2 * x) + dissipator(sqrt(3) * x))
    rng = np.random.default_rng(204)
    observed = np.mean([expectation(evolve_once(g, model, 1, rng=rng), excited).real
                        for _ in range(192)])

    # The drive flips g to e. Collapse events commute with the drive, so e
    # survives exactly an even Poisson(3) number of additional flips.
    probability = (1 + exp(-6)) / 2
    assert expectation(evolve(g, model, 1), excited) == pytest.approx(probability, abs=2e-9)
    assert observed == pytest.approx(probability, abs=sqrt(log(2 / 1e-6) / (2 * 192)))


def test_timed_single_shot_uses_the_conditional_no_jump_state():
    g, e = Ket(), Ket()
    HilbertSpace(g, e)
    psi = (g + e) / sqrt(2)
    H = time_coefficient(lambda t: 2 * t) * (e @ dag(e))
    L = time_coefficient(lambda t: t) * (g @ dag(e))
    model = compile(coherent(H) + dissipator(L), backend=NATIVE)
    # On [.5, 1.5] the integrated rate is 13/12 and the excited-state
    # phase is 2 rad. One seed survives; the other crosses the norm threshold.
    amplitude = np.exp(-13 / 24 - 2j)
    expected = (g + amplitude * e) / sqrt(1 + abs(amplitude)**2)
    no_jump = evolve_once(psi, model, 1, start=0.5, rng=np.random.default_rng(0))
    decay = evolve_once(psi, model, 1, start=0.5, rng=np.random.default_rng(4))
    assert_allclose(matrix(no_jump), matrix(expected), atol=2e-9)
    assert abs(expectation(decay, g @ dag(g)) - 1) < 2e-9


def test_saturating_counter_has_poisson_tail_and_preserves_driven_system_marginal():
    g, e, n0, n1, n2 = (Ket() for _ in range(5))
    system, counter = HilbertSpace(g, e), HilbertSpace(n0, n1, n2)
    psi = (g + 1j * e) / sqrt(2)
    rate, duration = 1.7, 0.8
    H = 0.8 * (e @ dag(e) - g @ dag(g))
    jump = sqrt(rate) * (g @ dag(e) + e @ dag(g))
    S_up = n1 @ dag(n0) + n2 @ dag(n1)
    P_overflow = n2 @ dag(n2)

    system_model = coherent(H) + dissipator(jump)
    counted_model = (
        coherent(H & identity(counter))
        + dissipator(jump & S_up)
        + dissipator(jump & P_overflow)
    )
    joint = evolve(psi & n0, counted_model, duration)

    mu = rate * duration
    p0, p1 = exp(-mu), mu * exp(-mu)
    counts = partial_trace(joint, over=system)
    assert counts.space is counter
    assert_allclose(matrix(counts), np.diag([p0, p1, 1 - p0 - p1]), rtol=0, atol=2e-9)

    marginal = partial_trace(joint, over=counter)
    assert marginal.space is system
    assert_allclose(matrix(marginal), matrix(evolve(psi, system_model, duration)), rtol=0, atol=2e-9)
