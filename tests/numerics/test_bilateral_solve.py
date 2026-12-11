"""Complete physical-domain bilateral maps and automatic Sylvester solves."""
import pickle

import numpy as np
import pytest
from scipy.linalg import solve_sylvester

import hilbera as hb
from hilbera.numerics.execution import execution


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-11), ("fp32", 8e-5)])
def test_bilateral_rectangular_endpoints_and_adjoint(precision, tolerance):
    source, target = space(5), space(3)
    rng = np.random.default_rng(127)
    a = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    b = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    x = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    left = hb.operator(a, source=source, target=target)
    right = hb.operator(b, source=target, target=source)
    model = hb.operator_map(left=left, right=right)
    assert model.source == source and model.target == target
    result = hb.apply(model, hb.operator(x, source=source), precision=precision)
    np.testing.assert_allclose(hb.matrix(result), a @ x @ b, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(hb.matrix(model, precision=precision), np.kron(b.T, a), rtol=tolerance, atol=tolerance)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(hb.matrix(restored), np.kron(b.T, a), atol=2e-14)


def test_bilateral_constructor_and_physical_identity():
    a, b = space(3), space(3)
    with pytest.raises((ValueError, TypeError)):
        hb.operator_map(np.eye(9), source=a, left=hb.identity(a))
    with pytest.raises(TypeError):
        hb.operator_map()
    with pytest.raises((TypeError, ValueError)):
        hb.operator_map(left=True)
    invalid = hb.operator_map(left=hb.identity(a), right=hb.identity(b))
    with pytest.raises((ValueError, TypeError)):
        hb.matrix(invalid, space=a)
    x = hb.operator(np.arange(9).reshape(3, 3), source=a)
    np.testing.assert_array_equal(hb.matrix(hb.operator_map(left=2) @ x), 2 * hb.matrix(x))


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-10), ("fp32", 5e-5)])
def test_complete_sylvester_automatic_and_reused(precision, tolerance):
    system = space(12)
    rng = np.random.default_rng(417)
    a = 3 * np.eye(12) + .09 * (rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12)))
    b = 2 * np.eye(12) + .07 * (rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12)))
    x = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
    aa, bb = hb.operator(a, source=system), hb.operator(b, source=system)
    model = .25 * (hb.operator_map(left=aa) + hb.operator_map(right=bb))
    rhs = hb.operator(.25 * (a @ x + x @ b), source=system)
    context = execution("native", precision=precision)._native
    context.clear()
    result = hb.solve(model, rhs, precision=precision)
    actual = hb.matrix(result)
    np.testing.assert_allclose(actual, x, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(actual, solve_sylvester(.25*a, .25*b, hb.matrix(rhs)), rtol=tolerance, atol=tolerance)
    assert np.linalg.norm(hb.matrix(model @ result) - hb.matrix(rhs)) / np.linalg.norm(hb.matrix(rhs)) < tolerance
    prepared = dict(context.map_cache_info)
    assert prepared["sylvester_factors"] == 1
    assert prepared["matrices"] == 0
    again = hb.solve(model, (1e-20 if precision == "fp32" else 1e-240) * rhs, precision=precision)
    weight = 1e-20 if precision == "fp32" else 1e-240
    np.testing.assert_allclose(hb.matrix(again) / weight, x, rtol=tolerance, atol=tolerance)
    assert context.map_cache_info["factorizations"] == prepared["factorizations"]


def test_sylvester_from_kraus_polarization_and_composition():
    system = space(9)
    rng = np.random.default_rng(91)
    a = np.diag(np.linspace(1, 2, 9)).astype(complex)
    a[np.arange(8), np.arange(1, 9)] = .2 + .3j
    aa, identity = hb.operator(a, source=system), hb.identity(system)
    # The cancelled AXA† and X terms are removed by exact coefficients on
    # the shared mathematical action, never by tolerance on coordinates.
    lyapunov = hb.kraus_map(aa + identity) - hb.kraus_map(aa) - hb.identity_map(system)
    x = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    rhs = hb.operator(a @ x + x @ a.conj().T, source=system)
    bound = lyapunov._native.bind(system._native)
    assert len(hb._core.map_sylvester_form(bound)) == 2
    result = hb.solve(lyapunov, rhs, precision="fp64")
    np.testing.assert_allclose(hb.matrix(result), x, rtol=1e-10, atol=1e-10)
    left_product = hb.operator_map(left=aa) @ hb.operator_map(left=aa)
    equation = left_product + hb.operator_map(right=identity)
    assert len(hb._core.map_sylvester_form(equation._native.bind(system._native))) == 2
    np.testing.assert_allclose(hb.matrix(hb.solve(equation, hb.operator(a @ a @ x + x, source=system))), x, atol=1e-10)
    genuine = hb.operator_map(left=aa, right=aa)
    assert not hb._core.map_sylvester_form(genuine._native.bind(system._native))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_sylvester_checks_unoccupied_singular_modes_and_zero_rhs(precision):
    system = space(8)
    a = np.diag(np.arange(8, dtype=float))
    model = hb.operator_map(left=hb.operator(a, source=system))
    for x in (np.zeros((8, 8)), np.eye(8, k=1)):
        with pytest.raises(RuntimeError, match="singular|unresolved|ill-conditioned"):
            hb.solve(model, hb.operator(x, source=system), precision=precision)


def test_bilateral_local_spectators_and_low_rank_output():
    a, b = space(9), space(65)
    rng = np.random.default_rng(31)
    left = hb.operator(np.diag(np.linspace(1, 2, 9)), source=a)
    right = hb.operator(np.diag(np.linspace(2, 3, 9)) + .1j * np.eye(9, k=1), source=a)
    model = hb.operator_map(left=left, right=right)
    psi_a = hb.ket(rng.normal(size=9) + 1j * rng.normal(size=9), space=a)
    psi_b = hb.ket(rng.normal(size=65) + 1j * rng.normal(size=65), space=b)
    rho = hb.joint(hb.density(psi_a), hb.density(psi_b))
    result = model @ rho
    expected = np.kron(hb.matrix(left) @ hb.matrix(hb.density(psi_a)) @ hb.matrix(right),
                       hb.matrix(hb.density(psi_b)))
    np.testing.assert_allclose(hb.matrix(result), expected, rtol=1e-12, atol=1e-12)
    storage = hb._core.state_storage_info(result._native_expression)
    assert storage["resident_bytes"] < 16 * 585 * 585
