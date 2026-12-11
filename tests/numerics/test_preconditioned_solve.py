"""Full-equation FGMRES with certified Sylvester principal parts."""

import numpy as np
import pytest

import hilbera as hb
from hilbera.numerics.execution import execution


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def equation(n=16):
    system = space(n)
    rng = np.random.default_rng(9207)
    raw = rng.normal(size=(n, n))
    h = (raw + raw.T) * .5
    # The one-way addition makes A nonnormal. Its Hermitian part still has
    # an exact positive row bound, irrespective of the large skew part.
    a = 2 * np.eye(n) + 2j * h + .125 * np.eye(n, k=1)
    k = .01 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    aa, kk = hb.operator(a, source=system), hb.operator(k, source=system)
    model = hb.operator_map(left=aa) + hb.operator_map(right=hb.dag(aa)) - hb.kraus_map(kk)
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rhs = a @ x + x @ a.conj().T - k @ x @ k.conj().T
    return system, model, x, rhs, a, k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_recycling_remains_in_original_equation_and_factors_reuse(precision):
    system, model, x, data, a, k = equation()
    context = execution("native", precision=precision)._native
    context.clear()
    tolerance = 7e-5 if precision == "fp32" else 3e-9
    rhs = hb.operator(data, source=system)
    solved = hb.solve(model, rhs, precision=precision)
    actual = hb.matrix(solved)
    np.testing.assert_allclose(actual, x, rtol=tolerance, atol=tolerance)
    full_residual = np.linalg.norm(a @ actual + actual @ a.conj().T - k @ actual @ k.conj().T - data)
    assert full_residual / np.linalg.norm(data) < tolerance
    # Dropping the recycling term would exceed the requested error.
    assert np.linalg.norm(a @ actual + actual @ a.conj().T - data) / np.linalg.norm(data) > 1e-4
    info = dict(context.map_cache_info)
    assert info["preconditioners"] == 1
    assert info["factorizations"] == 1
    assert info["iterations"] > 0
    assert info["iterations"] == info["preconditioner_calls"]
    assert info["matrices"] == 0
    assert not info["materializations"]
    weight = 1e-30 if precision == "fp32" else 1e-260
    tiny = hb.solve(model, weight * rhs, precision=precision)
    np.testing.assert_allclose(hb.matrix(tiny) / weight, x, rtol=tolerance, atol=tolerance)
    assert context.map_cache_info["factorizations"] == 1
    assert context.map_cache_info["iterations"] > info["iterations"]
    # A numerical inverse does not assign density/positive semantics to a
    # general signed OperatorMap or an arbitrary operator RHS.
    assert not isinstance(solved, hb.DensityOperator)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_preconditioned_local_map_batches_complete_spectator_rhs(precision):
    a, model, _, _, _, _ = equation()
    b = space(2)
    rng = np.random.default_rng(73)
    data = rng.normal(size=(a.dim*b.dim, a.dim*b.dim)) + 1j*rng.normal(size=(a.dim*b.dim, a.dim*b.dim))
    x = hb.operator(data, source=a & b)
    rhs = hb.apply(model, x, precision=precision)
    context = execution("native", precision=precision)._native
    context.clear()
    result = hb.solve(model, rhs, precision=precision)
    tolerance = 9e-5 if precision == "fp32" else 4e-9
    np.testing.assert_allclose(hb.matrix(result), data, rtol=tolerance, atol=tolerance)
    assert result.source == result.target == a & b
    assert context.map_cache_info["preconditioners"] == 1
    assert context.map_cache_info["factorizations"] == 1


@pytest.mark.parametrize("zero_rhs", [True, False])
def test_preconditioner_does_not_certify_a_hidden_nullspace(zero_rhs):
    system = space(16)
    projection = system.basis[-1] @ hb.dag(system.basis[-1])
    # The principal identity is invertible, but L has a null direction
    # absent from this RHS. rho=alpha is not a complete-domain certificate.
    model = hb.identity_map(system) - hb.kraus_map(projection)
    rhs = 0 * hb.identity(system) if zero_rhs else hb.density(system.basis[0])
    context = execution("native", precision="fp64")._native
    context.clear()
    with pytest.raises(RuntimeError, match="singular|unresolved|ill-conditioned"):
        hb.solve(model, rhs, precision="fp64")
    assert context.map_cache_info["preconditioners"] == 0


def test_local_absolute_budget_controls_the_complete_matrix_residual():
    a, model, _, _, _, _ = equation()
    b = space(4)
    rng = np.random.default_rng(201)
    data = rng.normal(size=(64, 64)) + 1j*rng.normal(size=(64, 64))
    rhs = hb.apply(model, hb.operator(data, source=a & b), precision="fp64")
    # There are 16 local matrix RHS columns. Giving each the entire 0.1
    # budget used to pass the max-entry check while the complete Frobenius
    # residual exceeded it. The budget belongs to the original equation.
    tolerance = .1
    solved = hb.solve(model, rhs, precision="fp64", rtol=0, atol=tolerance)
    residual = hb.matrix(hb.apply(model, solved, precision="fp64")) - hb.matrix(rhs)
    assert np.linalg.norm(residual) <= tolerance


def test_preconditioned_solution_weight_underflow_is_not_silent():
    system = space(16)
    a = 1e20 * (2*np.eye(16) + .125j*(np.eye(16, k=1)+np.eye(16, k=-1)))
    k = 1e9 * np.roll(np.eye(16), 1, axis=0)
    aa = hb.operator(a, source=system)
    kk = hb.operator(k, source=system)
    model = hb.operator_map(left=aa) + hb.operator_map(right=hb.dag(aa)) - hb.kraus_map(kk)
    rhs = hb.operator(1e-30*np.eye(16), source=system)
    # The normalized inverse action is representable in FP32; its restored
    # result is not. Zero cannot satisfy a nonzero relative-only equation.
    with pytest.raises(RuntimeError, match="residual|underflow|representable"):
        hb.solve(model, rhs, precision="fp32", rtol=3e-5, atol=0)
