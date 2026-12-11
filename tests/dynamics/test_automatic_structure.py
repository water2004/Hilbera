"""Independent references for input-dependent exact evolution coordinates."""

from math import exp, log, sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import hilbera as hb


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def _unit(n, row, col):
    result = np.zeros((n, n), dtype=complex)
    result[row, col] = 1
    return result


def _generator(h, channels, silent=()):
    eye = np.eye(len(h))
    drift = -1j * h
    for amplitude in channels:
        drift = drift - .5 * amplitude.conj().T @ amplitude
    result = np.kron(eye, drift) + np.kron(drift.conj(), eye)
    for index, amplitude in enumerate(channels):
        if index not in silent:
            result += np.kron(amplitude.conj(), amplitude)
    return result


def _reference(generator, operator, duration):
    return (expm(duration * generator) @ operator.ravel(order="F")).reshape(operator.shape, order="F")


def _effective(model, state, silent=()):
    from hilbera.numerics.effective_space import effective_coordinates

    return effective_coordinates(model._on(state.space), state._expression, silent=silent)


@pytest.mark.parametrize("precision,tolerance", [("fp64", 3e-10), ("fp32", 3e-5)])
def test_irregular_reachable_coordinates_keep_full_physical_space(precision, tolerance):
    space = _space(4)
    a, unused, b, sink = space.basis
    h = .7 * (a @ hb.dag(b) + b @ hb.dag(a))
    jump = sqrt(.4) * (sink @ hb.dag(b))
    model = hb.coherent(h) + hb.dissipator(jump)
    initial = hb.density(a)
    coordinates = _effective(model, initial)
    assert set(coordinates._positions) == {0, 2, 8, 10, 15}
    assert coordinates.dim == 5
    expected = _reference(_generator(.7 * (_unit(4, 0, 2) + _unit(4, 2, 0)),
                                    (sqrt(.4) * _unit(4, 3, 2),)), _unit(4, 0, 0), .61)
    result = hb.evolve(initial, model, .61, backend="native", precision=precision)
    assert result.space == space
    assert_allclose(hb.matrix(result), expected, atol=tolerance, rtol=tolerance)
    assert_allclose(hb.matrix(result)[1], 0, atol=0)
    assert_allclose(hb.matrix(result)[:, 1], 0, atol=0)


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-11), ("fp32", 4e-5)])
def test_coherent_channel_creates_cross_sector_coherence_even_for_tiny_component(precision, tolerance):
    space = _space(4)
    first, second, excited, unused = space.basis
    weak = 2.**-35
    first_path = first @ hb.dag(excited)
    second_path = 1j * weak * (second @ hb.dag(excited))
    shared = hb.dissipator(first_path + second_path)
    separate = hb.dissipator(first_path) + hb.dissipator(second_path)
    initial = hb.density(excited)
    assert _effective(shared, initial).dim == 5
    assert _effective(separate, initial).dim == 3
    result = hb.matrix(hb.evolve(initial, shared, .4, precision=precision, backend="native"))
    classical = hb.matrix(hb.evolve(initial, separate, .4, precision=precision, backend="native"))
    expected = -1j * weak * (1 - exp(-(1 + weak**2)*.4)) / (1 + weak**2)
    assert_allclose(result[0, 1], expected, rtol=tolerance, atol=0)
    assert classical[0, 1] == 0
    assert result[3, 3] == 0


def test_loss_cross_terms_survive_suppressed_recycling_and_channel_identity():
    space = _space(4)
    ground, first, second, unused = space.basis
    amplitude = ground @ hb.dag(first) + 1j * (ground @ hb.dag(second))
    model = hb.dissipator(amplitude)
    initial = hb.density(first)
    assert _effective(model, initial).dim == 5
    assert _effective(model, initial, (0,)).dim == 4
    l = _unit(4, 0, 1) + 1j * _unit(4, 0, 2)
    expected = _reference(_generator(np.zeros((4, 4)), (l,), (0,)), _unit(4, 1, 1), .53)
    for selector in (0, amplitude):
        quiet = hb.evolution_map(model, .53, no_jump=selector, space=space)
        result = quiet @ initial
        assert result.source == result.target == space
        assert_allclose(hb.matrix(result), expected, atol=2e-11)
        assert abs(hb.matrix(result)[1, 2]) > .1
        assert 0 < hb.trace(result).real < 1


def test_large_shared_record_proves_local_waits_without_splitting_the_jump():
    from hilbera import _core
    from hilbera.numerics.execution import execution

    A, B, first, second = _space(64), _space(64), _space(3), _space(3)
    a0, a1 = A.basis[:2]
    b0, b1 = B.basis[:2]
    v1, a_path1, b_path1 = first.basis
    v2, a_path2, b_path2 = second.basis
    L_A, L_B = a0 @ hb.dag(a1), b0 @ hb.dag(b1)
    P_empty2 = v2 @ hb.dag(v2)
    P_occupied1 = a_path1 @ hb.dag(a_path1) + b_path1 @ hb.dag(b_path1)
    P_occupied2 = a_path2 @ hb.dag(a_path2) + b_path2 @ hb.dag(b_path2)
    L_first = L_A @ (a_path1 @ hb.dag(v1)) @ P_empty2 + L_B @ (b_path1 @ hb.dag(v1)) @ P_empty2
    L_second = L_A @ P_occupied1 @ (a_path2 @ hb.dag(v2)) + L_B @ P_occupied1 @ (b_path2 @ hb.dag(v2))
    H = .35 * (a1 @ hb.dag(a1)) + .6 * (b1 @ hb.dag(b1))
    model = hb.coherent(H)
    for L in (L_first, L_second, L_A @ P_occupied2, L_B @ P_occupied2):
        model += hb.dissipator(L)
    space = A & B & first & second
    native = execution("native", precision="fp64")._native
    kernel = _core.prepare_native(native, model._native, space._native).full
    assert [axes for (axes,) in kernel.factor_modes] == [[0], [1]]

    # One joint jump with a fixed survival threshold produces a coherent
    # superposition of the two paths, including the relative waiting phase.
    initial = hb.joint(hb.joint(((hb.joint(a1, b0)) + (hb.joint(a0, b1))) / sqrt(2), v1), v2)
    jump_time = -log(.9)
    expected = hb.joint(hb.joint(hb.joint(a0, b0), (np.exp(-.35j*jump_time) * a_path1
                             + np.exp(-.6j*jump_time) * b_path1) / sqrt(2)), v2)
    rng = SimpleNamespace(random=iter((.9, .2, .9, .9)).__next__)
    result = hb.sample_evolution(initial, model, .21, backend="native", precision="fp64", rng=rng)
    assert_allclose(hb.scalar_value(hb.dag(expected) @ result), 1, atol=1e-9)


def test_each_map_application_uses_its_own_support_and_matrix_remains_full():
    space = _space(4)
    a, b, c, d = space.basis
    h = .6 * (a @ hb.dag(b) + b @ hb.dag(a)) + .3 * (c @ hb.dag(c))
    jump = sqrt(.7) * (d @ hb.dag(c))
    model = hb.coherent(h) + hb.dissipator(jump)
    first, second = hb.density(a), hb.density(c)
    assert _effective(model, first).dim == 4
    assert _effective(model, second).dim == 2
    endpoint = hb.evolution_map(model, .29, space=space)
    expected_generator = _generator(.6 * (_unit(4, 0, 1) + _unit(4, 1, 0)) + .3*_unit(4, 2, 2),
                                    (sqrt(.7)*_unit(4, 3, 2),))
    for value in (first, second, first):
        expected = _reference(expected_generator, hb.matrix(value), .29)
        assert_allclose(hb.matrix(endpoint @ value), expected, atol=2e-11)
    assert endpoint.source == endpoint.target == space
    assert_allclose(hb.matrix(endpoint), expm(.29*expected_generator), atol=2e-11)
    assert hb.matrix(endpoint).shape == (16, 16)
    # Non-Hermitian, weighted complex right-hand sides still solve the full
    # equation. A reachable support does not establish a restricted inverse.
    rhs = (2-3j) * (a @ hb.dag(c)) + .17j * (d @ hb.dag(b))
    solved = hb.solve(endpoint, rhs)
    assert_allclose(hb.matrix(endpoint @ solved), hb.matrix(rhs), atol=2e-11)


def test_reachable_component_rectangle_does_not_add_hermitian_partner():
    space = _space(4)
    a, b, c, d = space.basis
    h = .6*(a@hb.dag(b)+b@hb.dag(a)) + .9*(c@hb.dag(d)+d@hb.dag(c))
    model = hb.coherent(h)
    value = (2-3j)*(a@hb.dag(c))
    from hilbera.numerics.effective_space import effective_coordinates

    coordinates = effective_coordinates(model._on(space), value._expression)
    assert set(coordinates._positions) == {8, 9, 12, 13}
    h_array = .6*(_unit(4,0,1)+_unit(4,1,0)) + .9*(_unit(4,2,3)+_unit(4,3,2))
    expected = _reference(_generator(h_array, ()), (2-3j)*_unit(4,0,2), .37)
    actual = hb.matrix(hb.evolution_map(model,.37,space=space)@value)
    assert_allclose(actual, expected, atol=2e-12)
    assert_allclose(actual[2:, :2], 0, atol=0)


def test_multistage_support_expands_after_new_coherent_connection():
    space = _space(4)
    a, b, c, sink = space.basis
    local = hb.coherent(.5 * (a @ hb.dag(b) + b @ hb.dag(a)))
    initial = hb.density(a)
    first = hb.evolve(initial, local, .4)
    assert _effective(local, first).dim == 4
    coupled = local + hb.coherent(.8 * (b @ hb.dag(c) + c @ hb.dag(b)))
    coupled += hb.dissipator(.6 * (sink @ hb.dag(c)))
    assert _effective(coupled, first).dim == 10
    second = hb.evolve(first, coupled, .31)
    h1 = .5 * (_unit(4, 0, 1) + _unit(4, 1, 0))
    h2 = h1 + .8 * (_unit(4, 1, 2) + _unit(4, 2, 1))
    expected_first = _reference(_generator(h1, ()), _unit(4, 0, 0), .4)
    expected = _reference(_generator(h2, (.6*_unit(4, 3, 2),)), expected_first, .31)
    assert second.space == space
    assert_allclose(hb.matrix(second), expected, atol=3e-11)


@pytest.mark.parametrize("opaque", [False, True])
def test_time_coefficient_zero_at_initial_time_does_not_remove_future_coupling(opaque):
    space = _space(4)
    a, unused, b, unused2 = space.basis
    drive = hb.time_coefficient(lambda value: value) if opaque else hb.t
    model = hb.coherent(drive * (a @ hb.dag(b) + b @ hb.dag(a)))
    initial = hb.density(a)
    result = hb.evolve(initial, model, .7, max_step=.05)
    angle = .7**2/2
    expected = hb.density(np.cos(angle)*a - 1j*np.sin(angle)*b)
    assert_allclose(hb.matrix(result), hb.matrix(expected), atol=3e-10)


def test_piecewise_callback_keeps_known_discontinuity_and_future_support():
    space = _space(3)
    a, unused, b = space.basis
    callback = hb.time_coefficient(lambda value: 0 if value < .3 else .8)
    model = hb.coherent(callback * (a @ hb.dag(b) + b @ hb.dag(a)))
    result = hb.evolve(hb.density(a), model, .7, breakpoints=(.3,))
    expected = hb.density(np.cos(.32)*a - 1j*np.sin(.32)*b)
    assert_allclose(hb.matrix(result), hb.matrix(expected), atol=3e-10)


def test_fourier_channel_uses_all_cross_frequencies_at_absolute_time():
    space = _space(4)
    a, b, excited, unused = space.basis
    amplitude = a @ hb.dag(excited) + hb.harmonic(5) * (b @ hb.dag(excited))
    model = hb.coherent(.7 * (b @ hb.dag(b))) + hb.dissipator(amplitude)
    initial = hb.density(excited)
    coordinates = _effective(model, initial)
    assert set(coordinates._positions) == {0, 1, 4, 5, 10}
    start, duration = .17, .49
    h = .7 * _unit(4, 1, 1)

    def rhs(time, vector):
        l = _unit(4, 0, 2) + np.exp(5j*time)*_unit(4, 1, 2)
        return _generator(h, (l,)) @ vector

    reference = solve_ivp(rhs, (start, start+duration), _unit(4, 2, 2).ravel(order="F"),
                          method="DOP853", rtol=3e-13, atol=1e-15)
    assert reference.success
    result = hb.evolve(initial, model, duration, start=start)
    assert_allclose(hb.matrix(result).ravel(order="F"), reference.y[:, -1], atol=3e-10)


def test_weighted_kraus_contraction_and_partial_trace_keep_future_dynamics():
    system, field = _space(3), _space(2)
    a, b, c = system.basis
    vacuum, photon = field.basis
    joint = ((hb.joint(a, vacuum)) + 1j*(hb.joint(b, photon))) / sqrt(2)
    weighted = hb.kraus_map(hb.dag(photon)) @ hb.density(joint)
    assert weighted.source == weighted.target == system
    assert hb.trace(weighted).real == pytest.approx(.5)
    model = hb.coherent(b @ hb.dag(c) + c @ hb.dag(b))
    result = hb.evolution_map(model, .23) @ weighted
    expected = .5 * hb.density(np.cos(.23)*b - 1j*np.sin(.23)*c)
    assert_allclose(hb.matrix(result), hb.matrix(expected), atol=2e-11)
    reduced = hb.partial_trace(hb.density(joint), over=field)
    assert reduced.space == system
    result = hb.evolve(reduced, model, .23)
    assert_allclose(hb.matrix(result), hb.matrix(.5*hb.density(a) + expected), atol=2e-11)


def test_zero_duration_pure_to_density_keeps_both_support_indices():
    space = _space(3)
    a, b, c = space.basis
    initial = (a+1j*b)/sqrt(2)
    model = hb.dissipator(a@hb.dag(c))
    density = hb.evolve(initial, model, 0)
    assert isinstance(density, hb.DensityOperator)
    assert _effective(model, density).dim == 4
    expected = hb.matrix(hb.density(initial))
    assert_allclose(hb.matrix(hb.evolve(density, model, .2)), expected, atol=1e-13)


def test_density_roundoff_symmetrization_keeps_the_partner_coordinate():
    space = _space(3)
    a, b, c = space.basis
    entries = np.diag([.5, .5, 0]).astype(complex)
    entries[0,1] = 1e-10j
    density = hb.density(hb.operator(entries, source=space))
    model = hb.coherent(hb.zero(space))
    result = hb.evolve(density, model, .2)
    expected = (entries+entries.conj().T)/2
    assert_allclose(hb.matrix(result), expected, atol=1e-15, rtol=1e-12)
    assert_allclose(hb.matrix(hb.evolve(result, model, .2)), expected, atol=1e-15, rtol=1e-12)


def test_old_numeric_layout_options_are_not_part_of_public_mathematics():
    assert not hasattr(hb, "OperatorSpace")
    space = _space(2)
    model = hb.coherent(hb.identity(space))
    with pytest.raises(TypeError, match="layout"):
        hb.evolve(hb.density(space.basis[0]), model, .1, layout=space)
    with pytest.raises(TypeError, match="layout"):
        hb.evolution_map(model, .1, layout=space)
    endpoint = hb.evolution_map(model, .1, space=space)
    for operation, args in ((hb.matrix, (endpoint,)), (hb.solve, (endpoint, hb.density(space.basis[0])))):
        with pytest.raises(TypeError, match="layout"):
            operation(*args, layout=space)
    assert not hasattr(endpoint, "source_layout")
    assert not hasattr(endpoint, "target_layout")
