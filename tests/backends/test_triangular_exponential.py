"""Strict triangular numerical coordinates and stable exponential bands."""
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import execution


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("gap", [0., 1e-10, 3.])
def test_triangular_nearly_repeated_complex_diagonal(precision, gap):
    context = execution("native", precision=precision)
    value = np.array([[-1.+.4j, 1e5-2e4j], [0., -1.+gap+.4j]], complex)
    resident = upload_array(context, value)
    stored = export_array(context, resident)
    actual = export_array(context, context.runtime.expm(resident, .3))
    # Scalar integration of the off-diagonal has an analytic coincident limit.
    a, b = .3*stored[0, 0], .3*stored[1, 1]
    z = (a-b)/2
    sinhc = 1. if z == 0 else np.sinh(z)/z
    expected = np.array([[np.exp(a), .3*stored[0, 1]*np.exp((a+b)/2)*sinhc], [0., np.exp(b)]])
    assert_allclose(actual, expected, rtol=2e-7 if precision == "fp32" else 3e-15,
                    atol=1e-7 if precision == "fp32" else 1e-14)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_high_order_jordan_exponential_keeps_all_superdiagonals(precision):
    context = execution("native", precision=precision)
    n, duration = 12, .7
    value = -.4*np.eye(n)+5*np.diag(np.ones(n-1), 1)
    actual = export_array(context, context.runtime.expm(upload_array(context, value), duration))
    expected = np.zeros_like(value)
    for diagonal in range(n):
        expected += np.diag(np.full(n-diagonal, math.exp(-.4*duration)*(5*duration)**diagonal/math.factorial(diagonal)), diagonal)
    assert_allclose(actual, expected, rtol=4e-6 if precision == "fp32" else 7e-14,
                    atol=3e-6 if precision == "fp32" else 3e-14)


def test_general_schur_form_uses_shared_triangular_function():
    context = execution("native", precision="fp64")
    rng = np.random.default_rng(938)
    value = rng.normal(size=(16, 16))+1j*rng.normal(size=(16, 16))
    value *= .25
    resident = upload_array(context, value)
    decomposition = context.runtime.schur(resident)
    triangular = context.runtime.expm(decomposition.triangular, .35)
    left = context.runtime.matmul(decomposition.vectors, triangular, False, False)
    actual = export_array(context, context.runtime.matmul(left, decomposition.vectors, False, True))
    assert_allclose(actual, expm(.35*value), rtol=2e-13, atol=3e-14)


def test_small_lower_entry_is_never_discarded_by_triangular_dispatch():
    context = execution("native", precision="fp64")
    value = np.array([[-.2, 1e4], [1e-4, -.2]])
    actual = export_array(context, context.runtime.expm(upload_array(context, value), .4))
    expected = expm(.4*value)
    assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)
    assert actual[1, 0] > 0


@pytest.mark.parametrize("diagonal,coupling", [(-1000., 1e300), (-745., 1e308)])
def test_underflowing_scalar_exponential_keeps_representable_coupled_entry(diagonal, coupling):
    context = execution("native", precision="fp64")
    value = np.array([[diagonal, coupling], [0., diagonal]])
    actual = export_array(context, context.runtime.expm(upload_array(context, value), 1.))
    expected = np.array([[math.exp(diagonal), math.exp(diagonal+math.log(coupling))], [0., math.exp(diagonal)]])
    assert_allclose(actual, expected, rtol=3e-14, atol=0.)
    assert actual[0, 1] > 0


def test_divided_difference_avoids_intermediate_exponential_overflow():
    context = execution("native", precision="fp64")
    value = np.array([[709.7, 1.], [0., 709.7+1j*math.pi]], complex)
    result = export_array(context, context.runtime.expm(upload_array(context, value), 1.))
    expected = 1j*(2/math.pi)*math.exp(709.7)
    assert_allclose(result[0, 1], expected, rtol=2e-14, atol=0.)
    assert np.isfinite(result).all()


def test_extreme_scaling_preserves_small_phase_beside_large_carrier():
    context = execution("native", precision="fp64")
    diagonal = -745.+1j*1e16
    value = np.array([[diagonal, 1j*1e308], [0., diagonal]], complex)
    result = export_array(context, context.runtime.expm(upload_array(context, value), 1.))
    expected = math.exp(-745.+math.log(1e308))*np.exp(1j*1e16)*1j
    assert_allclose(result[0, 1], expected, rtol=3e-14, atol=0.)


def test_subnormal_intermediate_time_coupling_is_scaled_before_exponentiation():
    context = execution("native", precision="fp64")
    value = np.array([[7e302, 3e-24], [0., 7e302]])
    result = export_array(context, context.runtime.expm(upload_array(context, value), 1e-300))
    expected = math.exp(700.+math.log(1e-300)+math.log(3e-24))
    assert_allclose(result[0, 1], expected, rtol=3e-13, atol=0.)


def test_repeated_large_carrier_midpoint_remains_finite():
    context = execution("native", precision="fp64")
    diagonal = 1j*1e308
    value = np.array([[diagonal, 1.], [0., diagonal]], complex)
    result = export_array(context, context.runtime.expm(upload_array(context, value), 1.))
    expected = np.exp(diagonal)*np.array([[1., 1.], [0., 1.]])
    assert_allclose(result, expected, rtol=3e-15, atol=0.)
