"""Numerical complete-domain factors, scaling, precision and RHS checks."""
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


@pytest.mark.parametrize("complex_factor", [False, True])
def test_dense_lu_reuses_factor_for_scaled_complex_rhs(context, complex_factor):
    rng = np.random.default_rng(713)
    n = 37
    a = rng.normal(size=(n,n))
    if complex_factor:
        a = a + 1j*rng.normal(size=(n,n))
    a += 7*np.eye(n)
    x = rng.normal(size=(n,4)) + 1j*rng.normal(size=(n,4))
    x *= np.array([1, 1e-25, 1e25, 0])
    rt = context.runtime
    factor = rt.factor(upload_array(context,a))
    assert factor.dimension == n
    assert factor.bytes >= 2*n*n*(8 if complex_factor else 4)
    assert 0 < factor.reciprocal_condition_estimate <= 1
    for _ in range(2):
        answer = export_array(context,rt.solve(factor,upload_array(context,a@x)))
        scale = np.array([1,1e-25,1e25,1])
        assert_allclose(answer/scale,x/scale,rtol=3e-5,atol=2e-5)
        assert np.all(answer[:,-1] == 0)


@pytest.mark.parametrize("power", [-80, 80])
def test_dense_factor_common_scale_preserves_condition(context, power):
    a = np.array([[2+1j,.2],[.5j,1.3-.7j]]) * 2.**power
    x = np.array([[.3+2j],[-.5j]])
    factor = context.runtime.factor(upload_array(context,a))
    result = export_array(context,context.runtime.solve(factor,upload_array(context,a@x)))
    assert_allclose(result,x,rtol=2e-6,atol=2e-6)
    assert factor.reciprocal_condition_estimate > .1


def test_dense_factor_rejects_hidden_nullspace_before_rhs(context):
    a = np.eye(40,dtype=complex)
    a[-1] = a[-2]
    with pytest.raises(RuntimeError,match="singular"):
        context.runtime.factor(upload_array(context,a))


def test_dense_factor_rejects_unresolved_rank(context):
    a = np.array([[1.,1.],[1.,1.+2e-8]])
    if context.precision == "fp32":
        with pytest.raises(RuntimeError,match="singular"):
            context.runtime.factor(upload_array(context,a))
    else:
        factor = context.runtime.factor(upload_array(context,a))
        assert 0 < factor.reciprocal_condition_estimate < 1e-7
        value = context.runtime.solve(factor,upload_array(context,np.zeros((2,1))))
        assert np.all(export_array(context,value)==0)


def test_dense_factor_cannot_be_reinterpreted_in_other_precision(context):
    other = execution("native",precision="fp32" if context.precision=="fp64" else "fp64")
    factor = context.runtime.factor(upload_array(context,np.eye(3)))
    with pytest.raises(ValueError,match="factorization or precision"):
        other.runtime.solve(factor,upload_array(other,np.ones((3,1))))


def test_dense_lu_extreme_columns_keep_independent_scales(context):
    exponent = 100 if context.precision == "fp32" else 900
    a = np.array([[2+1j, .2], [.5j, 1.3-.7j]])
    x = np.array([[.3+2j, 1-.2j], [-.5j, .7j]])
    scales = np.array([2.**exponent, 2.**-exponent])
    factor = context.runtime.factor(upload_array(context,a))
    result = export_array(context,context.runtime.solve(factor,upload_array(context,(a@x)*scales)))
    assert_allclose(result/scales,x,rtol=3e-6,atol=3e-6)


def test_dense_lu_finite_complex_components_need_no_finite_modulus(context):
    real = np.float32 if context.precision == "fp32" else np.float64
    large = float(np.finfo(real).max)*.8
    a = np.array([[complex(large,large)]])
    factor = context.runtime.factor(upload_array(context,a))
    result = export_array(context,context.runtime.solve(factor,upload_array(context,a*.5)))
    assert_allclose(result,[[.5]],rtol=2e-6,atol=2e-6)


def test_dense_lu_reports_unrepresentable_rhs_dynamic_range(context):
    real = np.float32 if context.precision == "fp32" else np.float64
    info = np.finfo(real)
    factor = context.runtime.factor(upload_array(context,np.eye(2)))
    rhs = np.array([[info.max/2],[info.tiny]])
    with pytest.raises(RuntimeError,match="underflows"):
        context.runtime.solve(factor,upload_array(context,rhs))


def test_dense_binary_scaling_supports_subnormal_coefficients_and_finite_large_answers(context):
    real = np.float32 if context.precision == "fp32" else np.float64
    tiny = float(np.finfo(real).smallest_subnormal)
    rhs_exponent = 18 if context.precision == "fp32" else 47
    a = 4*tiny*(np.eye(4)+np.ones((4,4)))
    rhs = np.full((4,1),2.**-rhs_exponent)
    expected = float(np.longdouble(2.)**-rhs_exponent/(np.longdouble(tiny)*20))
    factor = context.runtime.factor(upload_array(context,a))
    result = export_array(context,context.runtime.solve(factor,upload_array(context,rhs)))
    # The output multiplier 2**128 / 2**1024 itself overflows, but its
    # product with the scaled solution is finite. Preserve the scalbn path.
    assert_allclose(result/expected,np.ones((4,1)),rtol=3e-6,atol=3e-6)


def test_dense_binary_scaling_restores_representable_subnormal_solution(context):
    real = np.float32 if context.precision == "fp32" else np.float64
    tiny = float(np.finfo(real).smallest_subnormal)
    a = np.diag([2.,.5])
    rhs = np.array([[0.],[tiny]])
    factor = context.runtime.factor(upload_array(context,a))
    result = export_array(context,context.runtime.solve(factor,upload_array(context,rhs)))
    assert result[0,0] == 0
    assert result[1,0] == complex(2*tiny,0)
