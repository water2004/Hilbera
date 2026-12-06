from math import exp

import numpy as np
import pytest

from hilbera import (
    NATIVE, QUTIP, HilbertSpace, Ket, OperatorSpace, at_time, coherent, dag, density,
    dissipator, evolution_map, evolve, evolve_once, harmonic, identity, matrix, trace,
)


@pytest.mark.parametrize("backend", (NATIVE, QUTIP), ids=lambda backend: backend.name)
def test_conditional_map_keeps_the_probability_until_explicit_normalization(backend):
    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    photon = g @ dag(e)
    model = dissipator(photon)
    initial = density(e)
    quiet = evolution_map(model, 0.7, no_jump=(photon,), backend=backend)
    total = evolution_map(model, 0.7, backend=backend)
    click = total - quiet
    np.testing.assert_allclose(trace(quiet @ initial), exp(-0.7))
    np.testing.assert_allclose(trace(click @ initial), 1 - exp(-0.7))
    both_quiet = quiet @ quiet @ initial
    np.testing.assert_allclose(trace(both_quiet), exp(-1.4))
    with pytest.raises(ValueError, match="distinct collapse"):
        evolution_map(model, 0.7, no_jump=(g @ dag(e),))
    np.testing.assert_allclose(matrix(evolve(initial, model, 0.7, layout=OperatorSpace(space), backend=backend)),
                               matrix(total @ initial))


def test_harmonic_coefficient_can_be_sampled_as_an_ordinary_operator():
    a, b = Ket(), Ket()
    space = HilbertSpace(a, b)
    projector = b @ dag(b)
    unitary = identity(space) - projector + harmonic(2) * projector
    at_boundary = at_time(unitary, 0.35)
    np.testing.assert_allclose(matrix(at_boundary), np.diag([1, np.exp(0.7j)]))
    np.testing.assert_allclose(matrix(dag(at_boundary) @ at_boundary), np.eye(2), atol=1e-13)


def test_harmonic_native_trajectory_matches_time_dependent_reference():
    a, b, spectator = Ket(), Ket(), Ket()
    HilbertSpace(a, b, spectator)
    from hilbera import time_coefficient

    exchange = a @ dag(b)
    h_fast = 2200 * (spectator @ dag(spectator))
    radiative = np.sqrt(0.8) * (a @ dag(spectator))
    # The callback version deliberately bypasses the finite-harmonic faster path.
    drives = [harmonic(4), time_coefficient(lambda t: np.exp(4j * t))]
    results = []
    initial = (b + 0.1 * spectator) / np.sqrt(1.01)
    for drive in drives:
        term = 3 * drive * exchange
        dynamics = coherent(h_fast + term + dag(term)) + dissipator(radiative)
        results.append(evolve_once(initial, dynamics, 0.12, start=0.31,
                                   rng=np.random.default_rng(93), backend=NATIVE))
    np.testing.assert_allclose(matrix(results[0]), matrix(results[1]), atol=1e-8, rtol=0)
