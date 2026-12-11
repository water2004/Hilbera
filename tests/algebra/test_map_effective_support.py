"""Full map domains and input-dependent execution share the same linear action."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import hilbera as hb
from hilbera.numerics.support import support


def four_levels():
    g0, g1, e0, e1 = (hb.Ket() for _ in range(4))
    ground, excited = hb.HilbertSpace(g0, g1), hb.HilbertSpace(e0, e1)
    system = ground | excited
    ground_states = tuple(system.inclusion(ground) @ state for state in (g0, g1))
    excited_states = tuple(system.inclusion(excited) @ state for state in (e0, e1))
    return system, ground_states + excited_states, (g0 @ hb.dag(e0), g1 @ hb.dag(e1))


@pytest.mark.parametrize("precision,tolerance", [("fp32", 2e-6), ("fp64", 2e-10)])
def test_one_map_uses_each_inputs_coherences_and_retains_full_endpoints(precision, tolerance):
    system, (g0, g1, e0, e1), (l0, l1) = four_levels()
    jump = l0 + l1
    model = hb.dissipator(jump)
    total = hb.evolution_map(model, .37, space=system, precision=precision)
    quiet = hb.evolution_map(model, .37, no_jump=jump, space=system, precision=precision)
    survive = np.exp(-.37)
    coherence = (2 - 3j) * (e0 @ hb.dag(e1))
    expected = survive * coherence + (1 - survive) * (2 - 3j) * (g0 @ hb.dag(g1))
    first = total @ coherence
    assert first.source == first.target == total.source == total.target == system
    assert_allclose(hb.matrix(first), hb.matrix(expected), atol=tolerance, rtol=0)
    assert support(first._expression) == frozenset({(0, 1), (2, 3)})
    conditional = quiet @ coherence
    assert_allclose(hb.matrix(conditional), survive * hb.matrix(coherence), atol=tolerance, rtol=0)
    assert support(conditional._expression) == frozenset({(2, 3)})
    second = total @ (3j * hb.density(e0))
    expected = 3j * (survive * hb.density(e0) + (1 - survive) * hb.density(g0))
    assert_allclose(hb.matrix(second), hb.matrix(expected), atol=tolerance, rtol=0)
    assert support(second._expression) == frozenset({(0, 0), (2, 2)})
    assert hb.trace(second) == pytest.approx(3j, abs=tolerance)


def test_matrix_and_solve_keep_all_columns_after_restricted_state_applications():
    system, (g0, g1, e0, e1), (l0, l1) = four_levels()
    model = hb.dissipator(l0 + l1)
    mapping = hb.evolution_map(model, .23, space=system)
    sparse = (2 + 1j) * (e0 @ hb.dag(e1))
    rhs = mapping @ sparse
    jump = hb.matrix(l0 + l1, space=system)
    loss = -.5 * jump.conj().T @ jump
    liouvillian = np.kron(np.eye(4), loss) + np.kron(loss.conj(), np.eye(4)) + np.kron(jump.conj(), jump)
    expected = expm(.23 * liouvillian)
    assert_allclose(hb.matrix(mapping), expected, atol=3e-11, rtol=0)
    assert_allclose(hb.matrix(hb.solve(mapping, rhs)), hb.matrix(sparse), atol=3e-10, rtol=0)
    dense = np.arange(16).reshape(4, 4) + 1j * np.eye(4)
    actual = mapping @ hb.operator(dense, source=system)
    assert_allclose(hb.matrix(actual).ravel(order="F"), expected @ dense.ravel(order="F"), atol=3e-10, rtol=0)


def test_map_composition_expands_support_after_kraus_contraction_and_new_drive():
    system, (g0, g1, e0, e1), (l0, l1) = four_levels()
    f0, f1 = hb.Ket(), hb.Ket()
    field = hb.HilbertSpace(f0, f1)
    joint = .2 * hb.density(hb.joint(e0, f1))
    read = hb.kraus_map(hb.dag(f1))
    decay = hb.evolution_map(hb.dissipator(l0 + l1), .19, space=system)
    drive = hb.evolution_map(hb.coherent(g1 @ hb.dag(g0) + g0 @ hb.dag(g1)), .31, space=system)
    composed = drive @ decay @ read
    result = composed @ joint
    unitary = expm(-.31j * hb.matrix(g1 @ hb.dag(g0) + g0 @ hb.dag(g1)))
    decayed = np.diag([.2 * (1 - np.exp(-.19)), 0, .2 * np.exp(-.19), 0])
    assert_allclose(hb.matrix(result), unitary @ decayed @ unitary.conj().T, atol=3e-10, rtol=0)
    assert result.source == result.target == system
    assert hb.trace(result) == pytest.approx(.2, abs=3e-10)
    assert support(result._expression) == frozenset({(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)})
    zero = drive @ (0 * decay) @ read @ joint
    assert_allclose(hb.matrix(zero), np.zeros((4, 4)), atol=0)
    assert support(zero._expression) == frozenset()


def test_timed_parts_of_one_jump_preserve_their_cross_terms():
    system, (g0, g1, e0, e1), (l0, l1) = four_levels()
    jump = hb.cos(hb.t) * l0 + hb.sin(hb.t) * l1
    model = hb.dissipator(jump)
    initial = hb.density((e0 + 1j * e1) / np.sqrt(2))
    mapping = hb.evolution_map(model, .4, start=.1, space=system, max_step=.03)
    result = mapping @ initial
    first, second = hb.matrix(l0, space=system), hb.matrix(l1, space=system)

    def derivative(time, value):
        rho = value.reshape(4, 4)
        amplitude = np.cos(time) * first + np.sin(time) * second
        loss = amplitude.conj().T @ amplitude
        return (amplitude @ rho @ amplitude.conj().T - .5 * (loss @ rho + rho @ loss)).ravel()

    reference = solve_ivp(derivative, (.1, .5), hb.matrix(initial).ravel(), rtol=2e-12, atol=2e-14).y[:, -1].reshape(4, 4)
    assert_allclose(hb.matrix(result), reference, atol=3e-10, rtol=0)
    assert abs(hb.matrix(result)[0, 1]) > .01
    assert support(result._expression) == frozenset((i, j) for block in ((0, 1), (2, 3)) for i in block for j in block)
