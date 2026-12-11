"""Lindblad and joint-trajectory references with cross-configuration coherence."""

from math import exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb


def _system():
    ground = hb.HilbertSpace(hb.Ket())
    excited = hb.HilbertSpace(hb.Ket())
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    electronic = ground | excited
    vectors = (electronic.inclusion(ground) @ ground.basis[0],
               electronic.inclusion(excited) @ excited.basis[0])
    basis = hb.Basis(*(hb.joint(v, n) for v in vectors for n in nucleus.basis))
    return ground, excited, nucleus, (ground & nucleus) | (excited & nucleus), basis


def _operator(entries, space, basis):
    return hb.operator(entries, source=space, source_basis=basis, target_basis=basis)


def _matrix(value, basis):
    return hb.matrix(value, source_basis=basis, target_basis=basis)


def _generator(hamiltonian, channels, silent=()):
    """Column-stacked Lindblad coordinates from ordinary NumPy matrices."""
    eye = np.eye(hamiltonian.shape[0])
    generator = -1j * (np.kron(eye, hamiltonian) - np.kron(hamiltonian.T, eye))
    for index, amplitude in enumerate(channels):
        loss = amplitude.conj().T @ amplitude
        generator -= .5 * (np.kron(eye, loss) + np.kron(loss.T, eye))
        if index not in silent:
            generator += np.kron(amplitude.conj(), amplitude)
    return generator


def _propagate(generator, value, duration):
    return (expm(duration * generator) @ value.ravel(order="F")).reshape(value.shape, order="F")


@pytest.mark.parametrize("precision,tolerance", [("fp32", 2e-5), ("fp64", 2e-10)])
def test_shared_jump_and_independent_sector_jumps_have_distinct_lindblad_actions(precision, tolerance):
    ground, excited, nucleus, space, basis = _system()
    g, e = ground.basis[0], excited.basis[0]
    n0, n1 = nucleus.basis
    nuclear_h = np.array([[.2, .3], [.3, -.2]])
    local_h = hb.operator(nuclear_h, source=nucleus)
    transition = g @ hb.dag(e)
    hamiltonian = .17 * (transition + hb.dag(transition)) + local_h
    local_jump = sqrt(.8) * (n0 @ hb.dag(n1))
    ground_jump = hb.identity(ground) @ local_jump
    excited_jump = hb.identity(excited) @ local_jump
    shared = hb.coherent(hamiltonian) + hb.dissipator(local_jump)
    separate = hb.coherent(hamiltonian) + hb.dissipator(excited_jump) + hb.dissipator(ground_jump)
    assert len(shared.channels) == 1 and len(separate.channels) == 2

    h = np.kron(np.array([[0, .17], [.17, 0]]), np.eye(2)) + np.kron(np.eye(2), nuclear_h)
    local = np.array([[0, sqrt(.8)], [0, 0]])
    total = np.kron(np.eye(2), local)
    channels = (np.kron(np.diag([0, 1]), local), np.kron(np.diag([1, 0]), local))
    for amplitude, reference in zip(separate.channels, channels, strict=True):
        assert_allclose(hb.matrix(amplitude, space=space, source_basis=basis, target_basis=basis), reference)
    amplitudes = np.array([1, 2j, 1-1j, -2]) / sqrt(11)
    x = .8 * np.outer(amplitudes, amplitudes.conj()) + .05 * np.eye(4)
    rho = hb.density(_operator(x, space, basis))
    duration = .43
    expected_shared = _propagate(_generator(h, (total,)), x, duration)
    expected_separate = _propagate(_generator(h, channels), x, duration)
    assert np.linalg.norm(expected_shared - expected_separate) > .015
    for model, expected in ((shared, expected_shared), (separate, expected_separate)):
        evolved = hb.evolve(rho, model, duration, precision=precision)
        assert_allclose(_matrix(evolved, basis), expected, atol=tolerance, rtol=tolerance)
        weighted = hb.evolution_map(model, duration, precision=precision) @ (2.3 * rho)
        assert_allclose(_matrix(weighted, basis), 2.3 * expected, atol=3*tolerance, rtol=tolerance)
        assert hb.trace(weighted) == pytest.approx(2.3, rel=tolerance)

    # Original channel zero is the excited-sector amplitude. Suppressing its
    # recycling retains both channels' loss terms and the original ordering.
    expected_quiet = _propagate(_generator(h, channels, (0,)), x, duration)
    for selector in (0, excited_jump):
        quiet = hb.evolution_map(separate, duration, no_jump=selector, precision=precision) @ rho
        assert_allclose(_matrix(quiet, basis), expected_quiet, atol=tolerance, rtol=tolerance)
    all_quiet = hb.evolution_map(separate, duration, no_jump=(0, 1), precision=precision) @ rho
    expected_all = _propagate(_generator(h, channels, (0, 1)), x, duration)
    assert_allclose(_matrix(all_quiet, basis), expected_all, atol=tolerance, rtol=tolerance)
    assert 0 < hb.trace(all_quiet).real < hb.trace(quiet).real < 1


class _Draws:
    def __init__(self, *values):
        self.values = iter(values)
        self.count = 0

    def random(self):
        self.count += 1
        return next(self.values)


@pytest.mark.parametrize("precision,tolerance", [("fp32", 3e-5), ("fp64", 3e-9)])
@pytest.mark.parametrize("mixed", [False, True])
def test_shared_jump_uses_one_joint_survival_threshold_for_kets_and_densities(precision, tolerance, mixed):
    ground, excited, nucleus, space, basis = _system()
    n0, n1 = nucleus.basis
    gamma, splitting, jump_at, duration = .9, 1.7, .27, .61
    local_jump = sqrt(gamma) * (n0 @ hb.dag(n1))
    # A sector-dependent excited-state phase makes the final inter-sector
    # coherence depend on the actual event time, not merely on jump count.
    model = hb.coherent(splitting * (hb.identity(excited) @ (n1 @ hb.dag(n1)))) + hb.dissipator(local_jump)
    amplitudes = np.array([sqrt(.2), sqrt(.3), 1j*sqrt(.1), -1j*sqrt(.4)])
    x = np.outer(amplitudes, amplitudes.conj())
    if mixed:
        x = .6*x + .1*np.eye(4)
        initial = hb.density(_operator(x, space, basis))
    else:
        initial = hb.ket(amplitudes, space=space, basis=basis)
    bright = (x[1, 1] + x[3, 3]).real
    threshold = 1 - bright + bright * exp(-gamma * jump_at)
    draws = _Draws(threshold, .37, .1)
    sampled = hb.sample_evolution(initial, model, duration, rng=draws, precision=precision)
    assert draws.count == 3
    assert isinstance(sampled, hb.DensityOperator if mixed else hb.Ket)

    no_jump = np.diag([1, exp(-gamma*jump_at/2), 1,
                       exp(-gamma*jump_at/2) * np.exp(-1j*splitting*jump_at)])
    collapse = np.kron(np.eye(2), np.array([[0, sqrt(gamma)], [0, 0]]))
    if mixed:
        expected = collapse @ no_jump @ x @ no_jump.conj().T @ collapse.conj().T
        expected /= np.trace(expected)
        assert_allclose(_matrix(sampled, basis), expected, atol=tolerance, rtol=tolerance)
    else:
        expected = collapse @ no_jump @ amplitudes
        expected /= np.linalg.norm(expected)
        assert_allclose(hb.matrix(sampled, target_basis=basis).ravel(), expected,
                        atol=tolerance, rtol=tolerance)

    # The same joint survival law has a no-event branch. Only one threshold
    # is drawn even though the physical N appears in both configurations.
    draws = _Draws(.1)
    quiet = hb.sample_evolution(initial, model, duration, rng=draws, precision=precision)
    assert draws.count == 1
    no_jump = np.diag([1, exp(-gamma*duration/2), 1,
                       exp(-gamma*duration/2) * np.exp(-1j*splitting*duration)])
    if mixed:
        expected = no_jump @ x @ no_jump.conj().T
        expected /= np.trace(expected)
        assert_allclose(_matrix(quiet, basis), expected, atol=tolerance, rtol=tolerance)
    else:
        expected = no_jump @ amplitudes
        expected /= np.linalg.norm(expected)
        assert_allclose(hb.matrix(quiet, target_basis=basis).ravel(), expected,
                        atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("precision,tolerance", [("fp32", 3e-5), ("fp64", 3e-9)])
def test_tensor_local_trajectory_batches_configurations_under_the_same_threshold(precision, tolerance):
    _, _, nucleus, space, basis = _system()
    n0, n1 = nucleus.basis
    gamma, splitting, jump_at, duration = .9, .41, .27, .61
    model = hb.coherent(splitting * (n0 @ hb.dag(n0) - n1 @ hb.dag(n1)))
    model += hb.dissipator(sqrt(gamma) * (n0 @ hb.dag(n1)))
    amplitudes = np.array([sqrt(.2), sqrt(.3), 1j*sqrt(.1), -1j*sqrt(.4)])
    initial = hb.ket(amplitudes, space=space, basis=basis)
    draws = _Draws(.3 + .7*exp(-gamma*jump_at), .37, .1)
    sampled = hb.sample_evolution(initial, model, duration, rng=draws, precision=precision)
    assert draws.count == 3
    expected = np.array([sqrt(.3), 0, -1j*sqrt(.4), 0]) / sqrt(.7)
    expected *= np.exp(1j * splitting * (2*jump_at-duration))
    assert_allclose(hb.matrix(sampled, target_basis=basis).ravel(), expected,
                    atol=tolerance, rtol=tolerance)
