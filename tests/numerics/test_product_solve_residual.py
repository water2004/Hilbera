"""A structured inverse checks the whole equation, including interference."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n=2):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def local_problem(a, b, delta):
    amplitude = np.array([[1.2, .3j], [.2, 1.1]])
    mapping = hb.kraus_map(hb.operator(amplitude, source=a))
    x = hb.operator([[1, .2j], [.3, 1]], source=a)
    z = hb.operator([[1, (.2 + delta)*1j], [.3, 1]], source=a)
    y = hb.operator([[1, .1], [.1, 2]], source=b)
    w = hb.operator([[1, .1], [.1, 2 + delta]], source=b)
    rhs = hb.identity_map(a & b) @ (x @ y - z @ w)
    return mapping, rhs, x, z


@pytest.mark.parametrize("precision,delta,local_tolerance", [
    ("fp32", 1e-4, 3e-5), ("fp64", 1e-10, 1e-9),
])
def test_successful_local_equations_do_not_validate_a_cancelling_product_sum(
        precision, delta, local_tolerance):
    a, b = space(), space()
    mapping, rhs, x, z = local_problem(a, b, delta)
    assert len(product_terms(rhs._expression).terms) == 2
    # Both full-domain local equations meet their tolerance. Their errors are
    # amplified relative to the small RHS when the two products cancel.
    for part in (x, z):
        solved = hb.solve(mapping, part, precision=precision)
        residual = hb.matrix(hb.apply(mapping, solved, precision=precision)) - hb.matrix(part)
        assert np.linalg.norm(residual) < local_tolerance*np.linalg.norm(hb.matrix(part))
    with pytest.raises(RuntimeError, match="complete product original map residual Frobenius tolerance"):
        hb.solve(mapping, rhs, precision=precision)


@pytest.mark.parametrize("precision,scale,tolerance", [
    ("fp32", 1e-30, 3e-6), ("fp64", 1e-250, 3e-13),
])
def test_product_residual_balances_tiny_and_large_weights_without_joint_arrays(
        precision, scale, tolerance):
    a, b = space(), space()
    amplitude = np.array([[1.2, .3j], [.2, 1.1]])
    inverse = np.linalg.inv(amplitude)
    x = np.array([[1, .2j], [.3, 1]])
    z = np.array([[.8, .3j], [.1, 1.2]])
    y = np.array([[1, .1], [.1, 2]])
    w = np.array([[1, .2], [.2, 1.2]])
    rhs = hb.identity_map(a & b) @ (
        hb.operator(x, source=a) @ hb.operator(y, source=b)
        - .3*hb.operator(z, source=a) @ hb.operator(w, source=b))
    expected = (np.kron(inverse @ x @ inverse.conj().T, y)
                - .3*np.kron(inverse @ z @ inverse.conj().T, w))
    mapping = hb.kraus_map(hb.operator(amplitude, source=a))
    context = execution("native", precision=precision)._native
    for weight in (scale, 1/scale):
        context.clear()
        result = hb.solve(mapping, weight*rhs, precision=precision)
        assert len(product_terms(result._expression).groups) == 2
        assert context.materializations.get((4, 4), 0) == 0
        assert_allclose(hb.matrix(result)/weight, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_unresolved_large_resident_cancellation_fails_without_hidden_joint_array(precision):
    a, b = space(), space(513)

    def resident_identity(system):
        # Numerically equal resident leaves are deliberately distinct; they do
        # not supply a strict equality or zero certificate.
        declared = hb.operator(sparse.eye(system.dim, dtype=complex, format="csr"), source=system)
        return hb.apply(hb.kraus_map(hb.identity(system)), declared, precision=precision)

    x, z = resident_identity(a), resident_identity(a)
    y, w = resident_identity(b), resident_identity(b)
    rhs = hb.identity_map(a & b) @ (x @ y - z @ w)
    view = product_terms(rhs._expression)
    assert len(view.groups) == 2 and len(view.terms) == 2
    # Even in FP32, a complete 1026 x 1026 array exceeds the 8 MiB
    # diagnostic fallback allowance, while each factor stays compact.
    assert view.full_elements*8 > 8 << 20
    mapping = hb.kraus_map(hb.operator([[1.2, .3j], [.2, 1.1]], source=a))
    context = execution("native", precision=precision)._native
    context.clear()
    with pytest.raises(ValueError, match="Frobenius norm is numerically unresolved within the materialization budget"):
        hb.solve(mapping, rhs, precision=precision)
    assert context.materializations.get((1026, 1026), 0) == 0


def test_local_inverse_still_checks_singular_unoccupied_domain():
    a, b = space(), space(8)
    projection = a.basis[0] @ hb.dag(a.basis[0])
    rhs = hb.joint(hb.density(a.basis[0]), hb.density(b.basis[0]))
    with pytest.raises((ValueError, RuntimeError), match="singular|invertible|rank"):
        hb.solve(hb.kraus_map(projection), rhs)
