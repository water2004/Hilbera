"""Known local structure survives public operations, including small systems."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def resident_ket(values, system, precision):
    return hb.evolve(hb.ket(values, space=system), hb.coherent(hb.zero(system)),
                     0, precision=precision)


def leaf_for(value, system):
    view = product_terms(value._expression)
    assert view is not None and len(view.terms) == 1
    return next(part._native for part in view.terms[0][1] if part.target == system)


@pytest.mark.parametrize("precision,atol", [("fp64", 3e-13), ("fp32", 4e-6)])
def test_small_local_measurement_retains_spectator_leaf_and_conditional_phase(precision, atol):
    A, B = space(2), space(2)
    av = np.array([np.sqrt(.3), 1j*np.sqrt(.7)])
    bv = np.array([.6, .8j], complex)
    a, b = resident_ket(av, A, precision), resident_ket(bv, B, precision)
    initial = hb.joint(a, b)
    # Four stored elements equal the complete dimension: the old profitability
    # gate discarded this exact product before the next stage could use it.
    assert not product_terms(initial._expression).profitable()
    k = np.diag([.4, .8j])
    reject = np.diag(np.sqrt(1-np.abs(np.diag(k))**2))
    instrument = hb.Instrument({"kept": hb.operator(k, source=A),
                                "rest": hb.operator(reject, source=A)})
    context = execution("native", precision=precision)._native
    context.clear()
    outcomes = hb.measurement_outcomes(initial, instrument, precision=precision)
    assert context.materializations.get((4, 1), 0) == 0
    for outcome, matrix in zip(outcomes, (k, reject), strict=True):
        expected = np.kron(matrix @ av, bv)
        probability = np.vdot(expected, expected).real
        assert outcome.probability == pytest.approx(probability, abs=atol)
        assert leaf_for(outcome.state, B) is b._native_expression
        assert_allclose(hb.matrix(outcome.state).ravel(), expected/np.sqrt(probability), atol=atol)

    class Stream:
        calls = 0

        def random(self):
            self.calls += 1
            return 0.

    stream = Stream()
    label, selected = hb.measure(initial, instrument, precision=precision, rng=stream)
    assert label == "kept" and stream.calls == 1
    assert leaf_for(selected, B) is b._native_expression
    assert_allclose(hb.matrix(selected), hb.matrix(outcomes[0].state), atol=atol)

    # Coarse graining mixes complete Kraus branches on A. The common B
    # projector must remain one shared factor, including FP32's norm rounding.
    coarse = hb.Instrument({"all": (np.sqrt(.3)*hb.identity(A),
        np.sqrt(.7)*hb.operator(np.diag([1, -1]), source=A))})
    mixed, = hb.measurement_outcomes(initial, coarse, precision=precision)
    mixed_view = product_terms(mixed.state._expression)
    assert mixed_view is not None and len(mixed_view.terms) == 1
    ra = np.outer(av, av.conj())
    z = np.diag([1, -1])
    expected = np.kron(.3*ra+.7*z@ra@z, np.outer(bv, bv.conj()))
    assert_allclose(hb.matrix(mixed.state), expected, atol=atol)


@pytest.mark.parametrize("precision,atol", [("fp64", 5e-13), ("fp32", 5e-6)])
def test_finite_sum_survives_rectangular_action_then_destructive_measurement(precision, atol):
    A, B, C, D = space(2), space(2), space(2), space(3)
    a, b = A.basis, B.basis
    c = resident_ket([0, 1], C, precision)
    raw = hb.joint((hb.joint(a[0], b[0]+.2j*b[1])) + (.3+.4j)*(hb.joint(a[0]+a[1], b[1])), c)
    initial = raw / np.linalg.norm(hb.matrix(raw))
    isometry = np.array([[1, 0], [0, 0], [0, 1j]], complex)
    K = hb.operator(isometry, source=A, target=D)
    reference = np.einsum("da,abc->bcd", isometry,
                          hb.matrix(initial).reshape(2, 2, 2)).reshape(-1)
    outcome, = hb.measurement_outcomes(initial, hb.Instrument({"all": K}), precision=precision)
    view = product_terms(outcome.state._expression)
    assert view is not None and len(view.terms) == 2
    assert {target for _, target in view.groups} == {B, C, D}
    assert_allclose(hb.matrix(outcome.state).ravel(), reference, atol=atol)
    branches = hb.measurement_outcomes(
        outcome.state, hb.Instrument({i: hb.dag(v) for i, v in enumerate(D.basis)}),
        precision=precision)
    for i, branch in enumerate(branches):
        expected = reference.reshape(2, 2, 3)[:, :, i].reshape(-1)
        probability = np.vdot(expected, expected).real
        assert branch.probability == pytest.approx(probability, abs=atol)
        if not probability:
            assert branch.state is None
            continue
        assert product_terms(branch.state._expression) is not None
        assert_allclose(hb.matrix(branch.state).ravel(), expected/np.sqrt(probability), atol=atol)


@pytest.mark.parametrize("precision,atol", [("fp64", 3e-13), ("fp32", 4e-6)])
def test_general_local_map_coarsens_only_opaque_active_factor(precision, atol):
    A, B, C, D = space(2), space(2), space(2), space(3)
    rng = np.random.default_rng(19)
    matrices = [rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)) for n in (4, 2, 3)]
    systems = [A & B, C, D]
    values = [hb.apply(hb.kraus_map(hb.identity(s)), hb.operator(m, source=s), precision=precision)
              for s, m in zip(systems, matrices, strict=True)]
    initial = hb.identity(A & B & C & D) @ values[0] @ values[1] @ values[2]
    # Transpose is an arbitrary linear operator map, so this also exercises
    # the general spectator-pair batches instead of a Kraus-only shortcut.
    transpose = hb.operator_map(np.eye(4)[[0, 2, 1, 3]], source=A)
    context = execution("native", precision=precision)._native
    context.clear()
    out = hb.apply(transpose, initial, precision=precision)
    assert context.materializations.get((24, 24), 0) == 0
    view = product_terms(out._expression)
    assert view is not None and len(view.terms) == 1
    assert {target for _, target in view.groups} == {A & B, C, D}
    assert leaf_for(out, C) is values[1]._native_expression
    assert leaf_for(out, D) is values[2]._native_expression
    paired = matrices[0].reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4)
    assert_allclose(hb.matrix(out), np.kron(np.kron(paired, matrices[1]), matrices[2]), atol=atol, rtol=atol)


def test_kraus_insertion_and_contraction_preserve_opaque_spectator():
    A, B, C = space(2), space(2), space(2)
    pair = np.array([1, 0, 0, 1j], complex)/np.sqrt(2)
    initial = hb.kraus_map(hb.identity(A & B)) @ hb.density(hb.ket(pair, space=A & B))
    c = resident_ket([0, 1], C, "fp64")
    context = execution()._native
    context.clear()
    inserted = hb.kraus_map(c) @ initial
    assert context.materializations.get((8, 8), 0) == 0
    assert leaf_for(inserted, A & B) is initial._native_expression
    assert_allclose(hb.matrix(inserted), np.kron(np.outer(pair, pair.conj()), np.diag([0, 1])), atol=2e-15)
    contracted = hb.kraus_map(hb.dag(c)) @ inserted
    assert_allclose(hb.matrix(contracted), hb.matrix(initial), atol=2e-15)


@pytest.mark.parametrize("precision,atol", [("fp64", 3e-13), ("fp32", 4e-6)])
def test_partial_trace_preserves_remaining_groups_and_precision(precision, atol):
    A, B, C, D = space(2), space(2), space(2), space(3)
    pair = np.array([.3, .4j, .1+.2j, .5], complex)
    pair /= np.linalg.norm(pair)
    cv, dv = np.array([.6, .8j]), np.array([0, 1, 0], complex)
    ket = (hb.joint(hb.joint(resident_ket(pair, A & B, precision), resident_ket(cv, C, precision)), resident_ket(dv, D, precision)))
    context = execution("native", precision=precision)._native
    context.clear()
    out = hb.partial_trace(ket, over=B, precision=precision)
    assert context.materializations.get((24, 24), 0) == 0
    view = product_terms(out._expression)
    assert view is not None and len(view.terms) == 1
    assert {target for _, target in view.groups} == {A, C, D}
    reduced = pair.reshape(2, 2) @ pair.reshape(2, 2).conj().T
    expected = np.kron(np.kron(reduced, np.outer(cv, cv.conj())), np.outer(dv, dv.conj()))
    assert_allclose(hb.matrix(out), expected, atol=atol)
    moved = hb.transfer(out, precision="fp32" if precision == "fp64" else "fp64")
    assert len(product_terms(moved._expression).groups) == 3
    assert_allclose(hb.matrix(moved), expected, atol=max(atol, 4e-7))
    target_precision = "fp32" if precision == "fp64" else "fp64"
    evolved = hb.evolve(hb.density(out), hb.coherent(hb.identity(A)), .13, precision=target_precision)
    assert len(product_terms(evolved._expression).groups) == 3
    for _, parts in product_terms(evolved._expression).terms:
        for part in parts:
            owners, _ = hb._core.storage_info(part._native)
            assert owners and all(owner.precision == target_precision for owner in owners)
    assert_allclose(hb.matrix(evolved), expected, atol=max(atol, 4e-7))


def test_complex_arithmetic_density_and_export_leave_original_product_graph_intact():
    A, B = space(2), space(2)
    a, b = A.basis, B.basis
    first = hb.joint(a[0], b[0]+.3j*b[1])
    second = hb.joint(a[0]+.7*a[1], b[1])
    psi = first + (.2+.5j)*second
    root = psi._native_expression
    view = product_terms(psi._expression)
    assert len(view.terms) == 2
    dense = hb.matrix(psi)
    rho = hb.density(psi)
    assert product_terms(rho._expression) is not None
    assert_allclose(hb.matrix(rho), dense @ dense.conj().T, atol=3e-15)
    weighted = (1.2-.7j)*rho - .4*hb.dag(rho)
    assert_allclose(hb.matrix(weighted), (.8-.7j)*(dense @ dense.conj().T), atol=3e-15)
    assert psi._native_expression is root
    assert product_terms(psi._expression)._native is view._native
    moved = hb.transfer(psi, precision="fp32")
    assert len(product_terms(moved._expression).terms) == 2
    assert_allclose(hb.matrix(moved), dense, atol=3e-7)
