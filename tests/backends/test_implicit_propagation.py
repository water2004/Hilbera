"""Native endpoint integration and its event/certification boundaries."""
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera import _core
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import execution


def _diagonal_generator(precision, verified=True):
    context = execution("native", precision=precision)
    runtime = context.runtime
    const = getattr(_core.ScalarOp, "const")
    code = [_core.Instruction(const, 0, 0, 1.),
            _core.Instruction(_core.ScalarOp.time, 0, 0, 0.),
            _core.Instruction(_core.ScalarOp.mul, 1, 1, 0.)]
    decay = np.array([1., 12., 1e6])
    frequencies = np.array([.7, -.2, .4])
    def term(value, register):
        return _core.OperatorTerm(_core.OperatorAction(upload_array(context, value)), register, register)
    generator = _core.Generator(runtime, code,
        [[term(np.diag(frequencies), 2)], [term(np.diag(np.sqrt(2*decay)), 0)]], [], verified,
        dissipative_proof=verified)
    return context, generator, decay, frequencies


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_implicit_batch_endpoint_absolute_time_and_branch_weight(precision):
    context, generator, decay, frequencies = _diagonal_generator(precision)
    start, duration = .37, .09
    rtol, atol = (2e-7, 2e-10) if precision == "fp64" else (1e-3, 1e-4)
    initial = np.array([[.3, .2j], [.4j, -.1], [.2, .5]], complex)
    if precision == "fp32":
        # All numerical solves retain their existing underflow contract. A
        # populated mode decaying below FP32 range is covered by fallback.
        initial[2] = 0
    options = _core.Options(start, duration, rtol, atol, .015)
    output = export_array(context, generator.amplitude(upload_array(context, initial), options))
    exact = np.exp(-decay*duration-1j*frequencies*((start+duration)**3-start**3)/3)[:, None]*initial
    assert_allclose(output, exact, rtol=2e-5 if precision == "fp64" else .01,
                    atol=1e-8 if precision == "fp64" else 4e-4)
    statistics = generator.implicit_statistics
    assert statistics.used
    assert statistics.accepted > 0
    assert statistics.factorizations >= 2*statistics.accepted
    assert statistics.largest_stage_budget_ratio <= 1.
    assert statistics.workspace_bytes > 0
    # An endpoint is unnormalized: no hidden projection can restore its norm.
    assert np.linalg.norm(output) < np.linalg.norm(initial)


def test_implicit_noncommuting_rotating_dissipation_against_exact_solution():
    context = execution("native", precision="fp64")
    runtime = context.runtime
    const = getattr(_core.ScalarOp, "const")
    code = [_core.Instruction(const, 0, 0, 1.), _core.Instruction(_core.ScalarOp.time, 0, 0, 0.),
            _core.Instruction(_core.ScalarOp.cos, 1, 0, 0.), _core.Instruction(_core.ScalarOp.sin, 1, 0, 0.)]
    j = np.array([[0., -1.], [1., 0.]])
    decay = np.diag([1., 2e5])
    loss = np.diag(np.sqrt(2*np.diag(decay)))
    def term(value, register):
        return _core.OperatorTerm(_core.OperatorAction(upload_array(context, value)), register, register)
    # R'=J R and L=sqrt(2D) R^T, hence A=J-R D R^T. These
    # matrices at different times do not commute, but their solution is exact.
    generator = _core.Generator(runtime, code,
        [[term(1j*j, 0)], [term(loss, 2), term(-loss@j, 3)]], [], True, dissipative_proof=True)
    start, duration = .43, .06
    initial = np.array([[.3+.2j], [.4-.1j]])
    rotation = lambda t: np.eye(2)*math.cos(t)+j*math.sin(t)
    expected = rotation(start+duration)@np.diag(np.exp(-np.diag(decay)*duration))@rotation(start).T@initial
    result = generator.amplitude(upload_array(context, initial), _core.Options(start, duration, 1e-7, 1e-9, .01))
    assert generator.implicit_statistics.used
    assert generator.implicit_statistics.largest_stage_budget_ratio <= 1.
    assert_allclose(export_array(context, result), expected, rtol=2e-5, atol=3e-7)


def test_implicit_is_not_selected_from_pointwise_hamiltonian_validation():
    context, generator, _, _ = _diagonal_generator("fp64", verified=False)
    state = upload_array(context, np.array([[1.], [0.], [0.]]))
    generator.amplitude(state, _core.Options(.3, .02, 1e-6, 1e-8, .001))
    assert not generator.implicit_statistics.used


def test_no_jump_flow_event_search_keeps_original_random_threshold_and_explicit_flow():
    context, generator, _, _ = _diagonal_generator("fp64")
    state = upload_array(context, np.array([[1.], [0.], [0.]]))
    flow = _core.NoJumpFlow(context.runtime, 3, generator)
    options = _core.Options(.4, .01, 1e-6, 1e-8, .002)
    flow.propagate(state, options)
    assert generator.implicit_statistics.used
    calls = []
    def uniform():
        calls.append(1)
        return .2
    output = generator.once(state, options, False, uniform, flow)
    assert calls == [1]
    assert not generator.implicit_statistics.used
    assert_allclose(np.linalg.norm(export_array(context, output)), 1., atol=2e-12)


def test_public_no_jump_map_uses_exact_hamiltonian_certificate_and_preserves_weight():
    from scipy.integrate import solve_ivp

    context = execution("native", precision="fp64")
    context._native.clear()
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(3)))
    h0 = np.array([[.1, .2, .03], [.2, -.1, .04], [.03, .04, .3]])
    h1 = np.array([[.2, .1, .04], [.1, .3, .02], [.04, .02, -.1]])
    decay = np.array([1., 12., 1e6])
    collapse = hb.operator(np.diag(np.sqrt(2*decay)), source=space)
    model = hb.coherent(hb.operator(h0, source=space)+hb.t**2*hb.operator(h1, source=space))
    model += hb.dissipator(collapse)
    prepared = _core.prepare_native(context._native, model._native)
    initial = np.array([.3+.1j, .4-.2j, .1+.5j])
    ket = hb.ket(initial, space=space)
    start, duration = .37, .06
    # Trajectories use the same prepared generator, but never the implicit
    # endpoint algorithm. Save the exact proof for the stiff solve below.
    hb.sample_evolution(hb.normalize(ket), model, 1e-8, start=start,
                        rng=np.random.default_rng(73), precision="fp64", backend="native")
    assert not prepared.full.core.implicit_statistics.used
    assert "exact_hermitian_proof_ns_calls" not in prepared.full.analysis.diagnostics
    quiet = hb.evolution_map(model, duration, start=start, no_jump=(collapse,),
                             rtol=2e-7, atol=2e-9, max_step=.01, precision="fp64")
    output = hb.matrix(quiet@hb.density(ket))
    def matrix(t):
        return -np.diag(decay)-1j*(h0+t*t*h1)
    def rhs(t, y):
        z = matrix(t)@(y[:3]+1j*y[3:])
        return np.r_[z.real, z.imag]
    def jac(t, _):
        a = matrix(t)
        return np.block([[a.real, -a.imag], [a.imag, a.real]])
    reference = solve_ivp(rhs, (start, start+duration), np.r_[initial.real, initial.imag],
                          method="Radau", jac=jac, rtol=2e-12, atol=2e-14)
    assert reference.success
    exact = reference.y[:3, -1]+1j*reference.y[3:, -1]
    assert prepared.full.core.implicit_statistics.used
    assert prepared.full.analysis.diagnostics["exact_hermitian_proof_ns_calls"] == 1
    assert_allclose(output, np.outer(exact, exact.conj()), rtol=3e-5, atol=2e-7)
    assert np.trace(output).real < np.vdot(initial, initial).real


def test_fp32_underflow_declines_implicit_without_clipping_stage_components():
    context, generator, decay, frequencies = _diagonal_generator("fp32")
    initial = np.array([[.3], [.4j], [.5]])
    start, duration = .37, .09
    result = generator.amplitude(upload_array(context, initial), _core.Options(start, duration, 1e-3, 1e-4, .015))
    stats = generator.implicit_statistics
    assert stats.declined and not stats.used
    expected = np.exp(-decay*duration-1j*frequencies*((start+duration)**3-start**3)/3)[:, None]*initial
    assert_allclose(export_array(context, result), expected, rtol=.004, atol=3e-4)
