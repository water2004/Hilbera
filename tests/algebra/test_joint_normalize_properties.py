"""Physical state roles, evidence and scaled structured reductions share Native DAGs."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera import _core
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def facts(value):
    return _core.expression_properties(value._native_expression)


@pytest.mark.parametrize("precision,atol", [("fp32", 3e-6), ("fp64", 3e-13)])
def test_joint_preserves_internal_entanglement_and_weight(precision, atol):
    A, B, C = space(2), space(2), space(3)
    pair = hb.ket([2, 0, 0, 2j], space=A & B)
    psi = hb.joint(pair, 3*C.basis[1])
    assert psi.space == A & B & C
    assert hb.norm(psi, precision=precision)**2 == pytest.approx(72, abs=100*atol)
    assert_allclose(hb.matrix(hb.joint(hb.dag(pair), 3*hb.dag(C.basis[1]))), hb.matrix(hb.dag(psi)))
    rho = hb.joint(hb.density(pair), hb.density(3*C.basis[1]))
    assert isinstance(rho, hb.DensityOperator)
    assert hb.trace(rho, precision=precision) == pytest.approx(72, abs=100*atol)
    assert_allclose(hb.matrix(rho), hb.matrix(hb.density(psi)))
    normalized = hb.normalize(rho, precision=precision)
    view = product_terms(normalized._expression)
    assert view is not None and {s for _, s in view.groups} == {A & B, C}
    assert_allclose(hb.matrix(normalized), hb.matrix(rho)/72, atol=atol)
    assert hb.trace(hb.partial_trace(normalized, over=C)) == pytest.approx(1, abs=atol)


def test_joint_type_and_identity_contracts_and_removed_operator():
    A, B = space(2), space(2)
    a, b = A.basis[0], B.basis[0]
    for values in ((), (a, hb.density(b)), (hb.identity(A), hb.identity(B))):
        with pytest.raises((ValueError, TypeError)):
            hb.joint(*values)
    with pytest.raises(hb.SpaceError):
        hb.joint(a, a)
    with pytest.raises(hb.SpaceError):
        hb.joint(hb.joint(a, b), a)
    with pytest.raises(TypeError):
        a & b
    with pytest.raises(TypeError):
        hb.dag(a) & hb.dag(b)
    assert A & B == B & A
    assert hb.joint(a).space == A
    # The preserved direct-sum vector algebra still has its own meaning.
    assert (a | b).space == A | B


@pytest.mark.parametrize("precision,small,atol", [("fp32", 1e-30, 3e-6), ("fp64", 1e-250, 3e-13)])
def test_normalization_balances_extreme_product_weights_without_joint_materialization(precision, small, atol):
    A, B = space(32), space(33)
    a = hb.evolve(hb.ket(np.ones(32)/np.sqrt(32), space=A), hb.coherent(hb.zero(A)), 0, precision=precision)
    b = hb.evolve(hb.ket(np.ones(33)/np.sqrt(33), space=B), hb.coherent(hb.zero(B)), 0, precision=precision)
    context = execution("native", precision=precision)._native
    psi = hb.joint(small*a, small*b)
    context.clear()
    result = hb.normalize(psi)
    assert context.materializations.get((1056, 1), 0) == 0
    assert hb.norm(result) == pytest.approx(1, abs=atol)
    assert product_terms(result._expression).groups == product_terms(psi._expression).groups
    assert_allclose(hb.matrix(result).ravel(), np.ones(1056)/np.sqrt(1056), atol=atol)
    assert hb.matrix(result).dtype == (np.complex64 if precision == "fp32" else np.complex128)
    # A density may have a trace far below double's range before normalization.
    rho = hb.joint(hb.density(a)*small, hb.density(b)*small)
    context.clear()
    normalized = hb.normalize(rho)
    assert context.materializations.get((1056, 1056), 0) == 0
    assert hb.trace(normalized) == pytest.approx(1, abs=atol)


@pytest.mark.parametrize("precision,atol", [("fp32", 5e-6), ("fp64", 5e-13)])
def test_finite_product_sum_normalization_keeps_gram_interference(precision, atol):
    A, B = space(4), space(5)
    psi = hb.joint(A.basis[0]+A.basis[1], B.basis[0]) + (1+2j)*hb.joint(A.basis[1], B.basis[0]+B.basis[2])
    reference = hb.matrix(psi)
    result = hb.normalize(psi, precision=precision)
    assert len(product_terms(result._expression).terms) == 2
    assert_allclose(hb.matrix(result), reference/np.linalg.norm(reference), atol=atol)
    assert_allclose(hb.matrix(hb.normalize(hb.dag(psi), precision=precision)), hb.matrix(hb.dag(result)), atol=atol)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_zero_nonfinite_negative_and_unproved_density_are_checked(precision):
    A = space(2)
    for value in (0*A.basis[0], hb.density(hb.zero(A)), hb.density(-hb.identity(A)),
                  hb.density(hb.operator([[2, 0], [0, -1]], source=A))):
        with pytest.raises((ValueError, RuntimeError)):
            hb.normalize(value, precision=precision)
    with pytest.raises(ValueError, match="finite"):
        hb.ket([np.inf, 0], space=A)
    assert hb.norm(0*A.basis[0]) == 0
    for value in (hb.identity(A), hb.density(A.basis[0])):
        with pytest.raises(TypeError):
            hb.norm(value)
    with pytest.raises(TypeError):
        hb.normalize(hb.identity(A))
    rho = hb.density(hb.operator([[2, .1j], [-.1j, 1]], source=A))
    assert facts(rho)["positive"] == "declared"
    result = hb.normalize(rho, precision=precision)
    assert facts(result)["positive"] == "validated"
    assert hb.trace(result) == pytest.approx(1, abs=2e-6)


def test_complete_congruence_and_cp_chain_preserve_density_but_not_general_maps():
    A = space(2)
    rho = hb.density(A.basis[0])
    K = hb.operator([[.4, .2j], [0, .8]], source=A)
    assert type(K @ rho) is hb.Operator
    result = K @ rho @ hb.dag(K)
    assert isinstance(result, hb.DensityOperator)
    assert facts(result)["positive"] == "proved"
    assert isinstance(result+rho, hb.DensityOperator)
    assert type(result-rho) is hb.Operator
    assert type(1j*result) is hb.Operator
    assert isinstance(.25*result, hb.DensityOperator)
    branch = hb.kraus_map(K) @ rho
    assert isinstance(branch, hb.DensityOperator)
    assert hb.trace(branch) == pytest.approx(.16)
    assert_allclose(hb.matrix(branch), hb.matrix(result))
    assert isinstance(hb.evolve(hb.normalize(branch), hb.coherent(hb.zero(A)), .1), hb.DensityOperator)
    arbitrary = hb.operator_map(np.eye(4)[[0, 2, 1, 3]], source=A)
    assert type(arbitrary @ rho) is hb.Operator
    assert type((-hb.identity_map(A)) @ rho) is hb.Operator
    restored = pickle.loads(pickle.dumps(K @ rho @ hb.dag(K)))
    assert isinstance(restored, hb.DensityOperator)
    assert facts(restored)["positive"] == "proved"


def test_state_space_does_not_gain_spectators_but_preparation_and_contraction_work():
    A, B = space(2), space(2)
    rho = hb.density(A.basis[0])
    for operation in (lambda: hb.identity_map(A & B) @ rho,
                      lambda: hb.evolve(rho, hb.coherent(hb.identity(A & B)), .1),
                      lambda: hb.measurement_outcomes(rho, hb.Instrument({0: hb.identity(A & B)}))):
        with pytest.raises((hb.SpaceError, ValueError)):
            operation()
    prepared = hb.kraus_map(B.basis[1]) @ rho
    assert prepared.space == A & B
    assert isinstance(prepared, hb.DensityOperator)
    contracted = hb.kraus_map(hb.dag(B.basis[1])) @ prepared
    assert contracted.space == A and isinstance(contracted, hb.DensityOperator)
    assert_allclose(hb.matrix(contracted), hb.matrix(rho))


def test_channel_identity_across_rounding_is_not_exact_adjoint_equality():
    A = space(2)
    imported = hb.operator([[1.234567891+.1987654321j, 0], [.333333333333+.111111111111j, 1]], source=A)
    K = hb.apply(hb.operator_map(np.eye(4), source=A), imported, precision="fp64")
    rounded = hb.transfer(K, precision="fp32")
    cross = K @ hb.density(A.basis[0]) @ hb.dag(rounded)
    assert type(cross) is hb.Operator
    assert facts(cross)["positive"] == "unknown"
    coordinates = hb.matrix(cross, precision="fp64")
    assert np.max(np.abs(coordinates-coordinates.conj().T)) > 1e-9


def test_precision_cast_reproves_algebra_without_restoring_old_numerical_validation():
    A = space(2)
    psi = hb.normalize(hb.ket([1, 2], space=A), precision="fp64")
    rho = hb.density(psi)
    changed = hb.transfer(rho, precision="fp32")
    assert isinstance(changed, hb.DensityOperator)
    assert facts(changed)["positive"] == "proved"
    assert facts(changed)["normalized"] == "unknown"
    assert facts(changed)["projection"] == "unknown"
    assert hb.trace(hb.normalize(changed)) == pytest.approx(1, abs=2e-6)


def test_property_proofs_bound_work_on_shared_composition_dags():
    A = space(2)
    expression = hb.operator([[.8, .2j], [.1, .5]], source=A)
    for _ in range(30):
        expression = expression @ expression
    assert facts(expression)["positive"] == "unknown"
    assert facts(expression @ hb.dag(expression))["positive"] == "proved"


def test_map_evidence_visits_shared_composition_dags_once():
    A = space(2)
    branch = .5 * hb.identity_map(A)
    for _ in range(30):
        branch = branch @ branch
    evidence = _core.map_properties(branch._native)
    assert evidence == {"completely_positive": "proved", "trace_preserving": "unknown",
                        "trace_nonincreasing": "proved"}
    assert _core.map_properties((branch + branch)._native)["trace_nonincreasing"] == "unknown"


def test_local_congruence_resolves_joint_state_and_preserves_physical_role():
    A, B, C = space(2), space(4), space(3)
    a0, a1 = A.basis
    rho = hb.joint(.6*hb.density(a0)+.4*hb.density(a1), hb.density(B.basis[2]))
    K = .8*(a0 @ hb.dag(a0)) + .4*(a1 @ hb.dag(a1))
    result = K @ rho @ hb.dag(K)
    assert isinstance(result, hb.DensityOperator)
    assert result.space == A & B
    assert facts(result)["positive"] == "proved"
    assert hb.trace(result) == pytest.approx(.448)
    assert hb.joint(hb.normalize(result), hb.density(C.basis[0])).space == A & B & C
    transition = C.basis[1] @ hb.dag(a1)
    moved = transition @ rho @ hb.dag(transition)
    assert isinstance(moved, hb.DensityOperator) and moved.space == B & C
    assert hb.trace(moved) == pytest.approx(.4)


def test_unresolved_local_isometries_do_not_prove_global_unitarity_or_trace():
    A, B = space(2), space(3)
    product = hb.identity(A) @ hb.identity(B)
    assert facts(product)["unitary"] == "unknown"
    assert facts(product)["isometry"] == "unknown"
    assert_allclose(hb.matrix(product, space=A | B), np.zeros((5, 5)))
    assert_allclose(hb.matrix(product, space=A & B), np.eye(6))
    rho = hb.density(A.basis[0])
    expanded = hb.identity(A & B) @ rho @ hb.identity(A & B)
    assert facts(expanded)["normalized"] == "unknown"
    assert hb.trace(expanded) == pytest.approx(3)
