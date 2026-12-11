"""Shared Schur factors and complete-domain Bartels--Stewart solves."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.coordinates import export_array, upload_array


@pytest.fixture(params=["fp64", "fp32"])
def context(request):
    hb.configure(backend="native", precision=request.param, cpu_threads=1)
    yield execution("native", precision=request.param)
    hb.configure(backend="native", precision="fp64")


@pytest.mark.parametrize("complex_input", [False, True])
def test_schur_validates_unitary_coordinates_without_eigenvector_inverse(context, complex_input):
    rng = np.random.default_rng(1211)
    a = rng.normal(size=(13, 13))
    if complex_input:
        a = a + 1j * rng.normal(size=a.shape)
    result = context.runtime.schur(upload_array(context, a))
    q = export_array(context, result.vectors)
    t = export_array(context, result.triangular)
    tolerance = 2e-5 if context.precision == "fp32" else 2e-13
    assert_allclose(q.conj().T @ q, np.eye(len(a)), rtol=tolerance, atol=tolerance)
    assert_allclose(q @ t @ q.conj().T, a, rtol=tolerance, atol=tolerance)
    assert np.all(np.tril(t, -1) == 0)
    assert result.dimension == len(a)
    assert result.bytes >= 2*a.size*(8 if context.precision == "fp32" else 16)
    assert result.relative_residual < tolerance
    assert result.orthogonality_error < tolerance


def test_schur_retains_defective_jordan_structure(context):
    a = (1+0.7j)*np.eye(7) + np.diag(np.full(6, 3.0), 1)
    result = context.runtime.schur(upload_array(context, a))
    q = export_array(context, result.vectors)
    t = export_array(context, result.triangular)
    tolerance = 2e-6 if context.precision == "fp32" else 2e-14
    assert_allclose(q @ t @ q.conj().T, a, rtol=tolerance, atol=tolerance)
    assert np.count_nonzero(np.diag(t, 1)) == 6


@pytest.mark.parametrize("complex_input", [False, True])
def test_rectangular_sylvester_reuses_schur_factors_for_multiple_rhs(context, complex_input):
    rng = np.random.default_rng(743)
    m, n = 9, 6
    a = rng.normal(size=(m, m))*.2 + 2*np.eye(m)
    b = rng.normal(size=(n, n))*.2 + 3*np.eye(n)
    if complex_input:
        a = a + 1j*rng.normal(size=a.shape)*.2
        b = b + 1j*rng.normal(size=b.shape)*.2
    answers = rng.normal(size=(3, m, n)) + 1j*rng.normal(size=(3, m, n))
    scales = np.array([1., 1e-25, 1e25])
    rhs = np.column_stack([(a @ x + x @ b).reshape(-1, order="F") for x in answers]) * scales
    factor = context.runtime.sylvester_factor(upload_array(context, a), upload_array(context, b))
    assert (factor.rows, factor.cols) == (m, n)
    assert 0 < factor.reciprocal_condition_estimate <= 1
    assert factor.bytes >= 3*(m*m+n*n)*(8 if context.precision == "fp32" else 16)
    expected = np.column_stack([x.reshape(-1, order="F") for x in answers])
    tolerance = 3e-5 if context.precision == "fp32" else 3e-13
    for _ in range(2):
        result = export_array(context, context.runtime.sylvester_solve(factor, upload_array(context, rhs)))
        assert_allclose(result/scales, expected, rtol=tolerance, atol=tolerance)


def test_sylvester_and_lyapunov_nonnormal_defects(context):
    a = -3*np.eye(8, dtype=complex) + np.diag(np.full(7, .8+0.4j), 1)
    b = a.conj().T
    x = np.arange(64).reshape(8, 8)*.03 + 1j*np.eye(8)
    rhs = a @ x + x @ b
    factor = context.runtime.sylvester_factor(upload_array(context, a), upload_array(context, b))
    result = context.runtime.sylvester_solve(factor, upload_array(context, rhs.reshape(-1, 1, order="F")))
    value = export_array(context, result).reshape(8, 8, order="F")
    tolerance = 6e-6 if context.precision == "fp32" else 6e-14
    assert_allclose(value, x, rtol=tolerance, atol=tolerance)
    assert_allclose(a @ value + value @ b, rhs, rtol=tolerance, atol=tolerance)


def test_sylvester_checks_unoccupied_singular_directions(context):
    a = np.diag([-1., -2.])
    b = np.diag([1., 4., 5.])
    with pytest.raises(RuntimeError, match="singular|unresolved"):
        context.runtime.sylvester_factor(upload_array(context, a), upload_array(context, b))


def test_sylvester_rejects_nonnormal_ill_conditioning_despite_separated_eigenvalues(context):
    coupling = 1e5 if context.precision == "fp32" else 1e9
    a = np.array([[1., coupling], [0., 1.]])
    with pytest.raises(RuntimeError, match="singular|ill-conditioned"):
        context.runtime.sylvester_factor(upload_array(context, a), upload_array(context, np.zeros((1, 1))))


@pytest.mark.parametrize("sign", [-1, 1])
def test_sylvester_extreme_common_scale_preserves_solution(context, sign):
    exponent = (90 if context.precision == "fp32" else 900) * sign
    scale = 2.**exponent
    a = np.array([[2+1j, .2], [.5j, 1.3-.7j]]) * scale
    b = np.array([[.7, .1j], [.3, 2-.4j]]) * scale
    x = np.array([[.3+2j, .1], [-.5j, .2]])
    rhs = (a@x+x@b).reshape(-1, 1, order="F")
    factor = context.runtime.sylvester_factor(upload_array(context, a), upload_array(context, b))
    result = context.runtime.sylvester_solve(factor, upload_array(context, rhs))
    tolerance = 3e-6 if context.precision == "fp32" else 3e-14
    assert_allclose(export_array(context, result).reshape(2, 2, order="F"), x, rtol=tolerance, atol=tolerance)


def test_sylvester_finite_components_need_no_finite_complex_modulus(context):
    real = np.float32 if context.precision == "fp32" else np.float64
    large = float(np.finfo(real).max)*.8
    a = np.array([[complex(large, large)]])
    factor = context.runtime.sylvester_factor(upload_array(context, a), upload_array(context, np.zeros((1, 1))))
    result = context.runtime.sylvester_solve(factor, upload_array(context, a*.5))
    tolerance = 3e-6 if context.precision == "fp32" else 3e-14
    assert_allclose(export_array(context, result), [[.5]], rtol=tolerance, atol=tolerance)


def test_sylvester_subnormal_common_scale_remains_a_finite_equation(context):
    real = np.float32 if context.precision == "fp32" else np.float64
    tiny = np.array([[float(np.finfo(real).smallest_subnormal)]])
    factor = context.runtime.sylvester_factor(upload_array(context, tiny), upload_array(context, np.zeros((1, 1))))
    result = context.runtime.sylvester_solve(factor, upload_array(context, tiny))
    assert_allclose(export_array(context, result), [[1.]], rtol=0, atol=0)


def test_sylvester_rejects_factor_reinterpretation_and_wrong_rhs(context):
    other = execution("native", precision="fp32" if context.precision == "fp64" else "fp64")
    factor = context.runtime.sylvester_factor(upload_array(context, np.eye(3)), upload_array(context, np.eye(2)))
    with pytest.raises(ValueError, match="factorization or precision"):
        other.runtime.sylvester_solve(factor, upload_array(other, np.ones((6, 1))))
    with pytest.raises(ValueError, match="RHS dimension"):
        context.runtime.sylvester_solve(factor, upload_array(context, np.ones((5, 1))))
