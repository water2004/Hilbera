"""Local slice closure and exact tensor execution of compact operator inputs."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import solve_ivp

import hilbera as hb
from hilbera.backends.structured_density import DensityFlow, _TensorDensityChoice
from hilbera.dynamics.preparation import operator_flow, prepare_dynamics
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.density_coordinates import DensityCoordinates
from hilbera.numerics.effective_space import effective_coordinates
from hilbera.numerics.execution import execution


OPTIONS = dict(rtol=1e-10, atol=1e-12, max_step=None)


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def _local(n, blocks):
    h, jump = np.zeros((n, n), complex), np.zeros((n, n), complex)
    for block in blocks:
        for i in block:
            h[i, i] = .17 * i
        for i, j in zip(block[:-1], block[1:]):
            h[i, j] = h[j, i] = .3 + .07 * i
        if len(block) > 1:
            jump[block[0], block[-1]] = .6
    return h, jump


def _model(a, b, h_a, h_b, l_a, l_b):
    return (hb.coherent(hb.operator(h_a, source=a) + hb.operator(h_b, source=b)) +
            hb.dissipator(hb.operator(l_a, source=a)) + hb.dissipator(hb.operator(l_b, source=b)))


def _reference(value, h, channels, duration, silent=()):
    d = len(h)
    eye = sparse.eye(d, format="csr")
    drift = sparse.csr_matrix(-1j * h)
    for channel in channels:
        drift -= .5 * sparse.csr_matrix(channel.conj().T @ channel)
    generator = sparse.kron(eye, drift) + sparse.kron(drift.conjugate(), eye)
    for i, channel in enumerate(channels):
        if i not in silent:
            generator += sparse.kron(sparse.csr_matrix(channel.conjugate()), channel)
    return expm_multiply(duration * generator, value.ravel(order="F")).reshape(value.shape, order="F")


def _run(model, value, space, *, precision="fp64", silent=(), columns=1):
    exe = execution("native", precision=precision)
    expression = hb.operator(value, source=space)
    coordinates = effective_coordinates(model._on(space), expression._expression, silent=silent)
    flow = operator_flow(prepare_dynamics(model, space, exe), coordinates, silent)
    packed = coordinates._pack(value)
    inputs = np.column_stack([(1 + .2j * i) * packed for i in range(columns)])
    options = OPTIONS if precision == "fp64" else dict(rtol=2e-5, atol=2e-7, max_step=None)
    result = export_array(exe, flow.apply(upload_array(exe, inputs), .13, .37, **options))
    return flow, coordinates, np.stack([coordinates._unpack(result[:, i]) for i in range(columns)])


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-10), ("fp32", 5e-5)])
@pytest.mark.parametrize("kind", ["entangled", "complex"])
def test_local_restrictions_preserve_all_spectator_coherences(precision, tolerance, kind):
    a, b = _space(6), _space(7)
    ha, la = _local(a.dim, (tuple(range(3)),))
    hb_, lb = _local(b.dim, (tuple(range(3)),))
    model = _model(a, b, ha, hb_, la, lb)
    space = a & b
    value = np.zeros((space.dim, space.dim), complex)
    if kind == "entangled":
        state = np.zeros(space.dim, complex)
        state[[0, b.dim + 1, 2 * b.dim + 2]] = [1, 1j, -.3 + .4j]
        state /= np.linalg.norm(state)
        value = np.outer(state, state.conj())
    else:
        # Both partial traces vanish. Their supports would therefore lose
        # this entire nonzero complex joint operator.
        value[0, b.dim + 1] = 2 - 3j
        value[1, b.dim] = -2 + 3j
    flow, coordinates, results = _run(model, value, space, precision=precision, columns=3)
    assert coordinates.dim == 81
    assert isinstance(flow, _TensorDensityChoice)
    assert flow.selected == "tensor-restricted"
    assert flow.propagation_dimensions == (9, 9)
    assert all(spec[4].size == 81 for spec in flow.specifications)
    h = np.kron(ha, np.eye(b.dim)) + np.kron(np.eye(a.dim), hb_)
    channels = (np.kron(la, np.eye(b.dim)), np.kron(np.eye(a.dim), lb))
    expected = _reference(value, h, channels, .37)
    for i, result in enumerate(results):
        assert_allclose(result, (1 + .2j * i) * expected, atol=tolerance, rtol=tolerance)


def test_noncartesian_correlations_and_silent_channel_keep_exact_operator():
    a, b = _space(6), _space(6)
    ha, la = _local(a.dim, ((0, 1), (3, 4)))
    hb_, lb = _local(b.dim, ((0, 1), (3, 4)))
    model = _model(a, b, ha, hb_, la, lb)
    space = a & b
    value = np.zeros((space.dim, space.dim), complex)
    value[0, b.dim + 1] = 1 + .7j
    value[3 * b.dim + 3, 4 * b.dim + 4] = -.4j
    flow, coordinates, (actual,) = _run(model, value, space, silent=(1,))
    assert coordinates.dim == 32
    if isinstance(flow, _TensorDensityChoice):
        assert all(spec[4].size == 64 for spec in flow.specifications)
    h = np.kron(ha, np.eye(b.dim)) + np.kron(np.eye(a.dim), hb_)
    channels = (np.kron(la, np.eye(b.dim)), np.kron(np.eye(a.dim), lb))
    assert_allclose(actual, _reference(value, h, channels, .37, (1,)), atol=2e-10)


def test_nearly_full_selection_retains_original_tensor_propagation():
    a, b = _space(5), _space(6)
    ha, _ = _local(a.dim, (tuple(range(a.dim - 1)),))
    hb_, _ = _local(b.dim, (tuple(range(b.dim - 1)),))
    model = hb.coherent(hb.operator(ha, source=a) + hb.operator(hb_, source=b))
    space = a & b
    random = np.random.default_rng(816)
    value = random.normal(size=(space.dim, space.dim)) + 1j * random.normal(size=(space.dim, space.dim))
    value[-1, -1] = 0
    flow, coordinates, (actual,) = _run(model, value, space)
    assert coordinates.dim == space.dim**2 - 1
    assert isinstance(flow, _TensorDensityChoice)
    assert not flow.compact
    assert flow.selected == "tensor-full"
    h = np.kron(ha, np.eye(b.dim)) + np.kron(np.eye(a.dim), hb_)
    assert_allclose(actual, _reference(value, h, (), .37), atol=2e-9)


def test_tiny_joint_problem_avoids_tensor_plan_overhead():
    a, b = _space(4), _space(4)
    ha, _ = _local(a.dim, ((0, 1),))
    hb_, _ = _local(b.dim, ((0, 1),))
    model = hb.coherent(hb.operator(ha, source=a) + hb.operator(hb_, source=b))
    value = np.zeros((16, 16), complex)
    value[0, 0] = 1
    flow, coordinates, _ = _run(model, value, a & b)
    assert coordinates.dim == 16
    assert isinstance(flow, DensityFlow)


def test_noninvariant_private_selection_cannot_drop_local_leakage():
    a, b = _space(5), _space(6)
    ha, _ = _local(a.dim, (tuple(range(a.dim)),))
    hb_, _ = _local(b.dim, (tuple(range(b.dim)),))
    model = hb.coherent(hb.operator(ha, source=a) + hb.operator(hb_, source=b))
    space = a & b
    rows = tuple(range(6))
    layout = DensityCoordinates(space, tuple(i + space.dim * j for j in rows for i in rows))
    exe = execution("native")
    with pytest.raises(ValueError, match="not invariant|leakage"):
        flow = operator_flow(prepare_dynamics(model, space, exe), layout, ())
        flow.apply(upload_array(exe, np.ones((layout.dim, 1), complex)), 0., .2, **OPTIONS)


@pytest.mark.parametrize("opaque", [False, True])
def test_local_time_evolution_keeps_absolute_time_and_complex_slices(opaque):
    a, b = _space(4), _space(5)
    ha, la = _local(a.dim, ((0, 1, 2),))
    hb_, lb = _local(b.dim, ((0, 1, 2),))
    coefficient = hb.time_coefficient(lambda time: time) if opaque else hb.t
    model = hb.coherent(coefficient * hb.operator(ha, source=a) + hb.operator(hb_, source=b))
    model += hb.dissipator(hb.operator(la, source=a)) + hb.dissipator(hb.operator(lb, source=b))
    space = a & b
    value = np.zeros((space.dim, space.dim), complex)
    value[0, b.dim + 1] = 1 + .3j
    value[2, 2 * b.dim] = -.8j
    flow, coordinates, (actual,) = _run(model, value, space)
    assert coordinates.dim == 81
    if opaque:
        # An opaque H coefficient is not proved real. Preserve the original
        # joint Hermiticity check instead of assigning unchecked local flows.
        assert isinstance(flow, DensityFlow)
    else:
        assert isinstance(flow, _TensorDensityChoice)
        assert flow.selected == "tensor-restricted"
    left = np.kron(ha, np.eye(b.dim))
    right = np.kron(np.eye(a.dim), hb_)
    channels = (np.kron(la, np.eye(b.dim)), np.kron(np.eye(a.dim), lb))

    def rhs(time, values):
        x = values.reshape(value.shape, order="F")
        h = time * left + right
        result = -1j * (h @ x - x @ h)
        for jump in channels:
            loss = jump.conj().T @ jump
            result += jump @ x @ jump.conj().T - .5 * (loss @ x + x @ loss)
        return result.ravel(order="F")

    reference = solve_ivp(rhs, (.13, .5), value.ravel(order="F"), method="DOP853", rtol=2e-12, atol=2e-14)
    assert reference.success
    assert_allclose(actual.ravel(order="F"), reference.y[:, -1], atol=2e-9)


def test_restricted_grouped_nonadjacent_axes_preserve_complex_input():
    a, b, c = _space(3), _space(4), _space(3)
    active = a & c
    hac, lac = _local(active.dim, ((0, 1, 3, 4),))
    hb_, lb = _local(b.dim, ((0, 1, 2),))
    model = _model(active, b, hac, hb_, lac, lb)
    space = a & b & c
    value = np.zeros((space.dim, space.dim), complex)
    value[0, (1 * b.dim + 2) * c.dim + 1] = 2 - .7j
    flow, coordinates, (actual,) = _run(model, value, space)
    assert coordinates.dim == 144
    assert isinstance(flow, _TensorDensityChoice)
    assert flow.selected == "tensor-restricted"
    assert any(spec[0] == (0, 2) for spec in flow.specifications)
    h = np.einsum("acAC,bB->abcABC", hac.reshape(3, 3, 3, 3), np.eye(4)).reshape(36, 36)
    h += np.kron(np.eye(3), np.kron(hb_, np.eye(3)))
    channels = (np.einsum("acAC,bB->abcABC", lac.reshape(3, 3, 3, 3), np.eye(4)).reshape(36, 36),
                np.kron(np.eye(3), np.kron(lb, np.eye(3))))
    assert_allclose(actual, _reference(value, h, channels, .37), atol=2e-10)
