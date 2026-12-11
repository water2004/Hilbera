"""Finite outer sums are proved by construction, including local density factors."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


@pytest.fixture(params=["fp64", "fp32"])
def numerical(request):
    precision = request.param
    hb.configure(backend="native", precision=precision, cpu_threads=1)
    context = execution("native", precision=precision)._native
    context.clear()
    yield precision, context, 4e-5 if precision == "fp32" else 3e-12
    hb.configure(backend="native", precision="fp64")


def raw_inner(context, left, right):
    return hb._core.product_factor_inner(context, left._native_expression, right._native_expression)


def outer_sum(source, target, left, right, coefficients):
    terms = [c*(hb.ket(u, space=target) @ hb.dag(hb.ket(v, space=source)))
             for u, v, c in zip(left.T, right.T, coefficients, strict=True)]
    return sum(terms[1:], terms[0])


def test_complex_rectangular_outer_gram_and_adjoint(numerical):
    _, context, tolerance = numerical
    source, target = space(31), space(43)
    rng = np.random.default_rng(91)
    arrays = [rng.normal(size=shape)+1j*rng.normal(size=shape)
              for shape in ((43, 3), (31, 3), (43, 2), (31, 2))]
    weights = [np.array([.2+.7j, -.3, 1.1j]), np.array([-.5j, .8+.2j])]
    x = outer_sum(source, target, *arrays[:2], weights[0])
    y = outer_sum(source, target, *arrays[2:], weights[1])
    xm = (arrays[0]*weights[0]) @ arrays[1].conj().T
    ym = (arrays[2]*weights[1]) @ arrays[3].conj().T
    assert_allclose(raw_inner(context, x, y), np.vdot(xm, ym), rtol=tolerance)
    assert_allclose(raw_inner(context, x, x), np.vdot(xm, xm), rtol=tolerance)
    assert_allclose(raw_inner(context, hb.dag(x), hb.dag(y)), np.vdot(xm.conj().T, ym.conj().T), rtol=tolerance)
    assert context.materializations.get((43, 31), 0) == 0
    assert context.materializations.get((31, 43), 0) == 0


def test_trace_and_mixed_dense_inner_do_not_construct_outer_matrix(numerical):
    _, context, tolerance = numerical
    system = space(67)
    rng = np.random.default_rng(92)
    u, v = [rng.normal(size=67)+1j*rng.normal(size=67) for _ in range(2)]
    dense = rng.normal(size=(67, 67))+1j*rng.normal(size=(67, 67))
    x = (.3+.4j)*(hb.ket(u, space=system) @ hb.dag(hb.ket(v, space=system)))
    y = hb.operator(dense, source=system)
    expected = (.3+.4j)*np.outer(u, v.conj())
    assert_allclose(hb.trace(x), np.trace(expected), rtol=tolerance)
    assert_allclose(raw_inner(context, x, y), np.vdot(expected, dense), rtol=tolerance)
    assert_allclose(raw_inner(context, y, x), np.vdot(dense, expected), rtol=tolerance)
    # One dense import is legitimate; x itself needs no 67-by-67 array.
    assert context.materializations.get((67, 67), 0) <= 2


@pytest.mark.parametrize("outer_terms", [2, 16])
def test_local_outer_spectator_solve_keeps_complete_residual_without_density_arrays(numerical, outer_terms):
    precision, context, tolerance = numerical
    a, b = space(3), space(128)
    vector = np.exp(.13j*np.arange(128))/np.sqrt(128)
    other = np.exp(.21j*np.arange(128))/np.sqrt(128)
    mixture = .7*hb.density(hb.ket(vector, space=b))+.3*hb.density(hb.ket(other, space=b))
    if outer_terms != 2:
        rng = np.random.default_rng(941)
        factors = rng.normal(size=(128, outer_terms))+1j*rng.normal(size=(128, outer_terms))
        factors /= np.linalg.norm(factors, axis=0)
        weights = np.arange(1, outer_terms+1, dtype=float)
        weights /= weights.sum()
        components = [p*hb.density(hb.ket(u, space=b)) for p, u in zip(weights, factors.T, strict=True)]
        mixture = sum(components[1:], components[0])
    rho = hb.joint(hb.density(a.basis[0]), mixture)
    k = np.array([[.7, .1j, .05], [.2, .8, 0], [.1j, .05, .6]])
    mapping = hb.identity_map(a & b)-.2*hb.kraus_map(hb.operator(k, source=a))
    for _ in range(3):
        result = hb.solve(mapping, rho, precision=precision)
        assert len(product_terms(result._expression).groups) == 2
    assert context.materializations.get((128, 128), 0) == 0
    assert context.materializations.get((384, 384), 0) == 0
    assert_allclose(hb.matrix(mapping @ result), hb.matrix(rho), atol=tolerance, rtol=tolerance)


def test_coarse_kraus_and_normalization_keep_finite_outer_sum(numerical):
    precision, context, tolerance = numerical
    system = space(64)
    vector = np.exp(.13j*np.arange(64))/8
    psi = hb.ket(vector, space=system)
    z = hb.operator(sparse.diags(np.where(np.arange(64) % 2, -1., 1.), format="csr"), source=system)
    instrument = hb.Instrument({"all": (np.sqrt(.3)*hb.identity(system), np.sqrt(.7)*z)})
    outcome, = hb.measurement_outcomes(psi, instrument, precision=precision)
    assert outcome.probability == pytest.approx(1., abs=tolerance)
    info = hb._core.state_storage_info(outcome.state._native_expression)
    assert info["resident_elements"] <= 128
    assert context.materializations.get((64, 64), 0) == 0
    p = np.outer(vector, vector.conj())
    sign = np.where(np.arange(64) % 2, -1., 1.)
    expected = .3*p+.7*sign[:, None]*p*sign[None, :]
    normalized = hb.normalize((1e-30 if precision == "fp32" else 1e-250)*outcome.state,
                              precision=precision)
    assert context.materializations.get((64, 64), 0) == 0
    assert_allclose(hb.matrix(normalized), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("kept_first", [True, False])
def test_entangled_pure_partial_trace_retains_actual_mixed_rank_and_shared_storage(numerical, kept_first):
    precision, context, tolerance = numerical
    first, second = space(64 if kept_first else 2), space(2 if kept_first else 64)
    kept, discarded = (first, second) if kept_first else (second, first)
    rng = np.random.default_rng(93)
    amplitudes = rng.normal(size=(first.dim, second.dim))+1j*rng.normal(size=(first.dim, second.dim))
    amplitudes /= np.linalg.norm(amplitudes)
    psi = hb.ket(amplitudes.reshape(-1), space=first & second)
    reduced = hb.partial_trace(psi, over=discarded, precision=precision)
    assert reduced.space == kept
    assert context.materializations.get((128, 128), 0) == 0
    assert context.materializations.get((64, 64), 0) == 0
    info = hb._core.state_storage_info(reduced._native_expression)
    # Both output factors are column views of the same 128-element allocation.
    # Counting only one view would incorrectly report 64 elements.
    assert info["resident_elements"] == 128
    expected = amplitudes@amplitudes.conj().T if kept_first else amplitudes.T@amplitudes.conj()
    assert np.linalg.matrix_rank(expected, tol=1e-10) == 2
    assert_allclose(hb.matrix(reduced), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("columns", [(0,), (0, 1), (2,)])
def test_shared_array_views_charge_the_complete_retained_owner_once(numerical, columns):
    precision, context, _ = numerical
    from hilbera.algebra.linear import from_native
    from hilbera.algebra.spaces import UNIT
    from hilbera.numerics.coordinates import upload_array
    from hilbera.numerics.resident import CoordinateData

    system = space(19)
    exe = execution("native", precision=precision)
    batch = upload_array(exe, np.arange(57).reshape(19, 3).astype(complex))
    factors = []
    for column in columns:
        # Include a nested reshape so a view cannot forget the unseen part of
        # its owner. The first column alone still retains all three columns.
        selected = batch.view(57, 1).view(19, 1, 19*column)
        factors.append(from_native(context.buffer(CoordinateData(selected),
            UNIT._native, system._native)))
    value = sum(factors[1:], factors[0])
    info = hb._core.state_storage_info(value._native_expression)
    assert info["resident_elements"] == 57
    assert info["resident_bytes"] == 57*(8 if precision == "fp32" else 16)


def test_strong_outer_cancellation_uses_stable_coordinate_fallback(numerical):
    precision, context, tolerance = numerical
    system = space(32)
    delta = 1e-3 if precision == "fp32" else 1e-9
    rng = np.random.default_rng(94)
    u = rng.normal(size=32)+1j*rng.normal(size=32)
    v = rng.normal(size=32)+1j*rng.normal(size=32)
    w = u+delta*(rng.normal(size=32)+1j*rng.normal(size=32))
    x = (hb.ket(u, space=system) @ hb.dag(hb.ket(v, space=system))
         - hb.ket(w, space=system) @ hb.dag(hb.ket(v.copy(), space=system)))
    # Different vector declarations have no equality proof. In particular the
    # Gram sum cannot certify exact zero from a nearly cancelling positive sum.
    actual = raw_inner(context, x, x)
    stored = np.complex64 if precision == "fp32" else np.complex128
    expected = np.outer(u.astype(stored), v.astype(stored).conj())-np.outer(w.astype(stored), v.astype(stored).conj())
    assert actual.real > 0
    assert_allclose(actual, np.vdot(expected, expected), rtol=3e-4 if precision == "fp32" else 2e-7)


@pytest.mark.parametrize("dimension", [128, 257])
def test_gram_batch_preserves_all_complex_cross_terms(numerical, dimension):
    _, context, tolerance = numerical
    system = space(dimension)
    rng = np.random.default_rng(95)
    u = rng.normal(size=(dimension, 16))+1j*rng.normal(size=(dimension, 16))
    v = rng.normal(size=(dimension, 16))+1j*rng.normal(size=(dimension, 16))
    coefficients = rng.normal(size=16)+1j*rng.normal(size=16)
    x = outer_sum(system, system, u, v, coefficients)
    expected = (u*coefficients) @ v.conj().T
    assert_allclose(raw_inner(context, x, x), np.vdot(expected, expected), rtol=tolerance)
    assert context.materializations.get((dimension, dimension), 0) == 0


def test_coherent_evolution_uses_existing_amplitude_flow_for_outer_factors(numerical):
    precision, context, tolerance = numerical
    system = space(73)
    vector = np.exp(.13j*np.arange(73))/np.sqrt(73)
    other = np.exp(.23j*np.arange(73))/np.sqrt(73)
    initial = hb.density(.4*hb.density(hb.ket(vector, space=system))
                         +.6*hb.density(hb.ket(other, space=system)))
    energies = np.linspace(-.7, 1.3, 73)
    model = hb.coherent(hb.operator(sparse.diags(energies, format="csr"), source=system))
    result = hb.evolve(initial, model, .43, precision=precision,
                       rtol=1e-4 if precision == "fp32" else 1e-9)
    info = hb._core.state_storage_info(result._native_expression)
    assert info["resident_elements"] <= 2*73
    assert context.materializations.get((73, 73), 0) == 0
    phase = np.exp(-.43j*energies)
    expected = phase[:, None]*(.4*np.outer(vector, vector.conj())+.6*np.outer(other, other.conj()))*phase.conj()[None, :]
    assert_allclose(hb.matrix(result), expected, atol=tolerance, rtol=tolerance)


def test_recycling_can_increase_density_rank(numerical):
    precision, _, tolerance = numerical
    system = space(2)
    ground, excited = system.basis
    model = hb.dissipator(ground @ hb.dag(excited))
    result = hb.evolve(hb.density(excited), model, .7, precision=precision)
    expected = np.diag([1-np.exp(-.7), np.exp(-.7)])
    assert_allclose(hb.matrix(result), expected, atol=tolerance, rtol=tolerance)
    assert np.linalg.matrix_rank(hb.matrix(result), tol=1e-5) == 2


def test_unproved_resident_outer_cancellation_cannot_certify_zero_residual(numerical):
    precision, context, _ = numerical
    a, b = space(2), space(1025)
    vector = np.exp(.13j*np.arange(b.dim))/np.sqrt(b.dim)
    first = hb.evolve(hb.ket(vector, space=b), hb.coherent(hb.zero(b)), 0., precision=precision)
    second = hb.evolve(hb.ket(vector.copy(), space=b), hb.coherent(hb.zero(b)), 0., precision=precision)
    # Equal stored numbers are separate numerical facts, not an exact proof
    # that two amplitudes or their outer products are identical.
    x = hb.operator([[1., .2j], [.3, 1.]], source=a)
    z = hb.operator([[1., .2j], [.3, 1.]], source=a)
    rhs = hb.identity_map(a & b) @ (x @ hb.density(first)-z @ hb.density(second))
    mapping = hb.kraus_map(hb.operator([[1.2, .3j], [.2, 1.1]], source=a))
    context.clear()
    with pytest.raises((ValueError, RuntimeError), match="numerically unresolved|cancellation"):
        hb.solve(mapping, rhs, precision=precision)
    assert context.materializations.get((2050, 2050), 0) == 0
