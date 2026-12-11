"""Normalization removes weights before execution and diagnoses cancellation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n=2):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


@pytest.mark.parametrize("precision,small,large,atol", [
    ("fp32", 1e-30, 1e30, 3e-6),
    ("fp64", 1e-250, 1e250, 3e-13),
])
def test_local_weights_are_removed_before_their_products_underflow(precision, small, large, atol):
    A = space()
    a = hb.ket([1, 2j], space=A)
    expected = np.array([1, 2j])/np.sqrt(5)
    for scale in (small, large):
        psi = scale*(scale*a)
        result = hb.normalize(psi, precision=precision)
        assert_allclose(hb.matrix(result).ravel(), expected, atol=atol)
        assert hb.matrix(result).dtype == (np.complex64 if precision == "fp32" else np.complex128)
        assert_allclose(hb.matrix(hb.normalize(hb.dag(psi), precision=precision)),
                        hb.matrix(hb.dag(result)), atol=atol)
        # The rank-one expression must balance its ket before the outer product.
        for rho in (hb.density(scale*a), scale*(scale*hb.density(a))):
            assert_allclose(hb.matrix(hb.normalize(rho, precision=precision)),
                            np.outer(expected, expected.conj()), atol=atol)
    if precision == "fp64":
        with pytest.raises(OverflowError, match="below floating point range"):
            hb.norm(small*(small*a), precision=precision)
        with pytest.raises(OverflowError, match="range"):
            hb.norm(large*(large*a), precision=precision)
    else:
        expected_norm = small*small*np.sqrt(5)
        assert hb.norm(small*(small*a), precision=precision) == pytest.approx(expected_norm, rel=atol, abs=0)


@pytest.mark.parametrize("precision,magnitude,atol", [("fp32", 3e38, 5e-6), ("fp64", 1.7e308, 3e-13)])
def test_finite_complex_components_do_not_require_a_representable_modulus(precision, magnitude, atol):
    A = space()
    z = complex(magnitude, magnitude)
    for psi in (z*A.basis[0], hb.ket([z, 0], space=A)):
        result = hb.normalize(psi, precision=precision)
        assert_allclose(hb.matrix(result).ravel(), [np.exp(.25j*np.pi), 0], atol=atol)
        assert_allclose(hb.matrix(hb.normalize(hb.density(psi), precision=precision)),
                        np.diag([1, 0]), atol=atol)


@pytest.mark.parametrize("amplitude", [1e-250, 1e250])
def test_host_coordinates_balance_before_a_narrower_precision_cast(amplitude):
    A = space()
    psi = hb.ket([amplitude, 2j*amplitude], space=A)
    assert hb.norm(psi, precision="fp32") == pytest.approx(amplitude*np.sqrt(5), rel=3e-6)
    result = hb.normalize(psi, precision="fp32")
    assert hb.matrix(result).dtype == np.complex64
    assert_allclose(hb.matrix(result).ravel(), np.array([1, 2j])/np.sqrt(5), atol=3e-6)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("coefficients", [(-1, -1), (1j, -1j), (-2, -.5)])
def test_invalid_joint_density_inputs_cannot_cancel_their_trace_signs(precision, coefficients):
    A, B = space(), space()
    a, b = coefficients
    rho = hb.joint(hb.density(a*hb.identity(A)), hb.density(b*hb.identity(B)))/4
    for operation in (
        lambda: hb.normalize(rho, precision=precision),
        lambda: hb.evolve(rho, hb.coherent(hb.zero(A & B)), 0, precision=precision),
        lambda: hb.measurement_outcomes(rho, hb.Instrument({0: hb.identity(A & B)}), precision=precision),
        lambda: hb.partial_trace(rho, over=B, precision=precision),
        lambda: hb.apply(hb.kraus_map(hb.identity(A & B)), rho, precision=precision),
        lambda: hb.solve(.5*hb.identity_map(A & B), rho, precision=precision),
    ):
        with pytest.raises(ValueError, match="positive real trace"):
            operation()


@pytest.mark.parametrize("precision,atol", [("fp32", 4e-6), ("fp64", 4e-13)])
def test_zero_density_inputs_remain_legal_terms_in_a_positive_sum(precision, atol):
    A, B = space(), space()
    a = hb.density(A.basis[0])
    zero = hb.density(a-a)
    rho = hb.joint(zero, hb.density(B.basis[1])) + hb.joint(a, hb.density(B.basis[0]))
    result = hb.normalize(rho, precision=precision)
    assert_allclose(hb.matrix(result), np.diag([1, 0, 0, 0]), atol=atol)


@pytest.mark.parametrize("precision,large,atol", [("fp32", 1e100, 4e-6), ("fp64", 1e200, 4e-13)])
def test_strict_coordinate_recovery_precedes_joint_gram_materialization(precision, large, atol):
    A, B = space(), space()
    p = hb.joint(hb.ket([1, 0], space=A), hb.ket([1, 0], space=B))
    other = hb.joint(hb.ket([1, 0], space=A), hb.ket([1, 0], space=B))
    q = hb.joint(A.basis[1], B.basis[1])
    state = large*p + q - large*other
    context = execution("native", precision=precision)._native
    context.clear()
    assert hb.norm(state, precision=precision) == pytest.approx(1, abs=atol)
    result = hb.normalize(state, precision=precision)
    assert context.materializations.get((4, 1), 0) == 0
    assert_allclose(hb.matrix(result).ravel(), [0, 0, 0, 1], atol=atol)
    assert hb.norm(p-other, precision=precision) == 0
    with pytest.raises(ValueError, match="zero"):
        hb.normalize(p-other, precision=precision)


def test_resident_cancellation_rebalances_the_residual_before_squaring():
    A, B = space(), space()
    def resident(S):
        return hb.evolve(hb.ket([1, 0], space=S), hb.coherent(hb.zero(S)), 0)
    p = hb.joint(resident(A), resident(B))
    other = hb.joint(resident(A), resident(B))
    q = hb.joint(A.basis[1], B.basis[1])
    state = 1e200*p + q - 1e200*other
    assert hb.norm(state) == pytest.approx(1, rel=3e-13)
    assert_allclose(hb.matrix(hb.normalize(state)).ravel(), [0, 0, 0, 1], atol=3e-13)
    # No exact coordinate certificate is inferred from two rounded arrays.
    with pytest.raises(ValueError, match="cancellation is numerically unresolved"):
        hb.norm(1e200*p-other*1e200)


@pytest.mark.parametrize("precision,atol", [("fp32", 4e-6), ("fp64", 4e-13)])
def test_regular_structured_normalization_keeps_factors_and_device_precision(precision, atol):
    A, B = space(32), space(33)
    a = hb.evolve(hb.ket(np.ones(32)/np.sqrt(32), space=A), hb.coherent(hb.zero(A)), 0, precision=precision)
    b = hb.evolve(hb.ket(np.ones(33)/np.sqrt(33), space=B), hb.coherent(hb.zero(B)), 0, precision=precision)
    context = execution("native", precision=precision)._native
    for state in (hb.joint(2*a, 3*b), hb.joint(2*hb.density(a), 3*hb.density(b)),
                  hb.joint(a, b)+hb.joint(A.basis[1], B.basis[1])):
        context.clear()
        result = hb.normalize(state)
        assert len(product_terms(result._expression).groups) == 2
        assert context.materializations.get((1056, 1), 0) == 0
        assert context.materializations.get((1056, 1056), 0) == 0
        assert (hb.norm(result) if isinstance(result, hb.Ket) else hb.trace(result)) == pytest.approx(1, abs=atol)


def test_normalizing_an_operator_action_does_not_prepare_a_complete_operator():
    A = space(1024)
    matrix = sparse.diags([np.ones(1023), 2*np.ones(1024), np.ones(1023)], [-1, 0, 1], format="csr")
    operator = hb.operator(matrix, source=A)
    psi = hb.ket(np.ones(1024), space=A)
    context = execution("native")._native
    context.clear()
    result = hb.normalize((1e-250*operator) @ (1e-250*psi))
    assert context.operator_materializations.get((1024, 1024), 0) == 0
    assert context.materializations.get((1024, 1024), 0) == 0
    expected = matrix @ np.ones(1024)
    assert_allclose(hb.matrix(result).ravel(), expected/np.linalg.norm(expected), atol=3e-13)
