"""Independent references for exact products, coherent sums and map contracts."""

import gc
import weakref

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import (
    factor_action, factor_normalized, inner_products, product_terms,
)
from hilbera.numerics.lowering import storage_owners


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def coupling(system, strength):
    a, b = system.basis[:2]
    return strength * (a @ hb.dag(b) + b @ hb.dag(a))


def test_immutable_product_views_reuse_alignment_without_retaining_the_root():
    A, B = space(12), space(13)
    a, b = A.basis, B.basis
    state = (hb.joint(a[0] + .3j*a[1], b[0] + .2*b[1]))
    first = product_terms(state._expression)
    aligned = product_terms(state._expression, (A, B))
    assert product_terms(state._expression)._native is first._native
    assert product_terms(state._expression, (A, B))._native is aligned._native
    # Both views only refer to operands. Keeping them does not keep the root
    # expression/Python mathematical wrapper alive.
    root = weakref.ref(state._expression._native)
    del state
    gc.collect()
    assert root() is None


@pytest.mark.parametrize("precision,tolerance", [("fp64", 3e-11), ("fp32", 3e-5)])
def test_product_validation_and_plans_do_not_reuse_another_states_values(precision, tolerance):
    A, B = space(12), space(13)
    a, b = A.basis, B.basis
    H = coupling(A, .3) + coupling(B, .6)
    model = hb.coherent(H)
    left = (hb.joint(a[0], b[1]))
    right = (hb.joint(a[0] + 1j*a[1], b[0] - b[1])) / 2
    reference_left, reference_right = hb.matrix(left), hb.matrix(right)
    ha = hb.matrix(coupling(A, .3)); hb_ = hb.matrix(coupling(B, .6))
    for _ in range(3):
        left = hb.evolve(left, model, .2, precision=precision)
        right = hb.evolve(right, model, .2, precision=precision)
    propagator = np.kron(expm(-.6j*ha), expm(-.6j*hb_))
    assert_allclose(hb.matrix(left), propagator @ reference_left, atol=tolerance)
    assert_allclose(hb.matrix(right), propagator @ reference_right, atol=tolerance)
    with pytest.raises(ValueError, match="unit norm"):
        hb.evolve(2*right, model, .2, precision=precision)


def test_product_view_cache_does_not_hide_a_self_capturing_callback():
    class Coefficient:
        def __call__(self, time):
            return 1.

    A, B = space(8), space(9)
    callback = Coefficient()
    callback.root = hb.time_coefficient(callback) * (hb.joint(A.basis[0], B.basis[0]))
    view = product_terms(callback.root._expression)
    assert view is not None
    reference = weakref.ref(callback)
    del callback, view
    gc.collect()
    assert reference() is None


def test_consecutive_product_normalizations_do_not_retain_the_stage_history():
    A, B = space(16), space(17)
    a, b = A.basis, B.basis
    raw = (hb.joint(a[0], b[0]+.2j*b[1])) + (.3+.7j)*(hb.joint(a[0]+a[1], b[1]))
    initial = raw / np.linalg.norm(hb.matrix(raw))
    model = hb.coherent(coupling(A,.3)+coupling(B,.5))
    first = hb.evolve(initial,model,.01)
    result = first
    for _ in range(19):
        result = hb.evolve(result,model,.01)
    first_nodes = hb._core.state_storage_info(first._expression._native)["expression_nodes"]
    final_nodes = hb._core.state_storage_info(result._expression._native)["expression_nodes"]
    assert final_nodes <= first_nodes+4
    propagator = np.kron(expm(-.2j*hb.matrix(coupling(A,.3))),expm(-.2j*hb.matrix(coupling(B,.5))))
    assert_allclose(hb.matrix(result),propagator @ hb.matrix(initial),atol=3e-11)
    assert len(product_terms(result._expression).terms) == 2


@pytest.mark.parametrize("precision,atol", [("fp64", 2e-11), ("fp32", 2e-5)])
def test_public_product_evolution_never_builds_joint_ket(precision, atol):
    A, B = space(64), space(64)
    rng = np.random.default_rng(673)
    a, b = (rng.normal(size=64) + 1j * rng.normal(size=64) for _ in range(2))
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    ha = np.diag(np.linspace(-.4, .7, 64)) + np.diag(np.full(63, .2), 1) + np.diag(np.full(63, .2), -1)
    hb_ = np.diag(np.linspace(.6, -.2, 64)) + np.diag(np.full(63, .3), 1) + np.diag(np.full(63, .3), -1)
    model = hb.coherent(hb.operator(ha, source=A) + hb.operator(hb_, source=B))
    psi = hb.joint(hb.ket(b, space=B), hb.ket(a, space=A))
    context = execution("native", precision=precision)._native
    context.clear()
    out = hb.evolve(psi, model, .3, precision=precision)
    out = hb.evolve(out, model, .2)
    assert context.materializations.get((4096, 1), 0) == 0
    assert context.materializations.get((4096, 4096), 0) == 0
    view = product_terms(out._expression)
    assert view is not None and len(view.terms) == 1 and view.elements == 128
    reference = np.kron(expm(-.5j * ha) @ a, expm(-.5j * hb_) @ b)
    assert_allclose(hb.matrix(out).ravel(), reference, atol=atol)


def test_three_factors_survive_construction_order_and_joined_active_group():
    A, B, C = space(4), space(5), space(8)
    a, b, c = A.basis, B.basis, C.basis
    paired = (hb.joint(a[0], b[0])) @ hb.dag(hb.joint(a[1], b[1]))
    H = paired + hb.dag(paired)
    model = hb.coherent(H + coupling(C, .3))
    psi = hb.joint(c[0], hb.joint(b[0], a[0]))
    out = hb.evolve(psi, model, .4)
    view = product_terms(out._expression)
    assert view is not None and len(view.groups) == 2
    assert view.elements == 4  # two reachable amplitudes in each active group
    reference = np.kron(expm(-.4j * hb.matrix(H)) @ hb.matrix(hb.joint(a[0], b[0])),
                        expm(-.4j * hb.matrix(coupling(C, .3))) @ hb.matrix(c[0]))
    assert_allclose(hb.matrix(out), reference, atol=2e-11)


def test_opaque_entangled_factor_coarsens_independent_generators_without_joint_array():
    A, B, C = space(4), space(5), space(32)
    AB, joint = A & B, A & B & C
    rng = np.random.default_rng(731)
    pair = rng.normal(size=AB.dim) + 1j * rng.normal(size=AB.dim)
    spectator = rng.normal(size=C.dim) + 1j * rng.normal(size=C.dim)
    pair, spectator = pair / np.linalg.norm(pair), spectator / np.linalg.norm(spectator)
    ha, hb_, hc = coupling(A, .3), coupling(B, .4), coupling(C, .5)
    pair_model = hb.coherent(ha + hb_)
    opaque = hb.evolve(hb.ket(pair, space=AB), pair_model, .13)
    assert opaque._expression.operation == "buffer"
    initial = hb.joint(opaque, hb.ket(spectator, space=C))
    model = pair_model + hb.coherent(hc)
    mapping = hb.evolution_map(model, .27, space=joint)
    context = execution()._native
    context.clear()
    out = hb.evolve(initial, model, .27)
    mapped = mapping @ hb.density(initial)
    assert context.materializations.get((joint.dim, 1), 0) == 0
    assert context.materializations.get((joint.dim, joint.dim), 0) == 0
    for result in (out, mapped):
        view = product_terms(result._expression)
        assert view is not None and len(view.terms) == 1
        assert {target for _, target in view.groups} == {AB, C}
    assert product_terms(out._expression).elements == AB.dim + C.dim
    upair = np.kron(expm(-.4j * hb.matrix(ha)), expm(-.4j * hb.matrix(hb_)))
    reference = np.kron(upair @ pair, expm(-.27j * hb.matrix(hc)) @ spectator)
    assert_allclose(hb.matrix(out).ravel(), reference, atol=2e-11)
    assert_allclose(hb.matrix(mapped), np.outer(reference, reference.conj()), atol=2e-11)


def test_nonorthogonal_finite_sum_uses_full_complex_gram_and_relative_phase():
    A, B = space(16), space(17)
    a, b = A.basis, B.basis
    u, v = a[0] + .3j * a[1], b[0] + .7 * b[1]
    raw = (hb.joint(u, b[0])) + (.2 + .5j) * (hb.joint(a[0], v))
    reference = hb.matrix(raw)
    norm = np.linalg.norm(reference)
    psi = raw / norm
    view = product_terms(psi._expression)
    assert len(view.terms) == 2
    assert inner_products(view, view, execution()) == pytest.approx(1)
    H = coupling(A, .4) + coupling(B, .6)
    out = hb.evolve(psi, hb.coherent(H), .27)
    U = np.kron(expm(-.27j * hb.matrix(coupling(A, .4))), expm(-.27j * hb.matrix(coupling(B, .6))))
    assert_allclose(hb.matrix(out), U @ reference / norm, atol=2e-11)
    assert len(product_terms(out._expression).terms) == 2
    assert hb.scalar_value(hb.dag(out) @ out) == pytest.approx(1)
    reduced = hb.partial_trace(out, over=B)
    ket = (U @ reference / norm).reshape(16, 17)
    assert_allclose(hb.matrix(reduced), ket @ ket.conj().T, atol=2e-11)


def test_public_local_mixed_product_keeps_local_effective_coordinates():
    A, B = space(8), space(9)
    a, b = A.basis, B.basis
    ra = .2 * hb.density(a[0]) + .8 * hb.density(a[1])
    rb = .6 * hb.density(b[0]) + .4 * hb.density(b[1])
    initial = hb.density(hb.identity(A & B) @ ra @ rb)
    model = hb.coherent(coupling(A, .5) + coupling(B, .7)) + hb.dissipator(.8 * a[0] @ hb.dag(a[1]))
    out = hb.evolve(initial, model, .2)
    out = hb.evolve(out, model, .1)
    view = product_terms(out._expression)
    assert len(view.terms) == 1 and view.elements == 8
    x = np.array([[0, .5], [.5, 0]], complex)
    l = np.array([[0, .8], [0, 0]], complex)
    loss = l.conj().T @ l
    generator = -1j * (np.kron(np.eye(2), x) - np.kron(x.T, np.eye(2)))
    generator += np.kron(l.conj(), l) - .5 * np.kron(np.eye(2), loss) - .5 * np.kron(loss.T, np.eye(2))
    left = (expm(.3 * generator) @ np.diag([.2, .8]).ravel(order="F")).reshape(2, 2, order="F")
    ub = expm(-.3j * np.array([[0, .7], [.7, 0]]))
    right = ub @ np.diag([.6, .4]) @ ub.conj().T
    padded_a, padded_b = np.zeros((8, 8), complex), np.zeros((9, 9), complex)
    padded_a[:2, :2], padded_b[:2, :2] = left, right
    assert_allclose(hb.matrix(out), np.kron(padded_a, padded_b), atol=2e-11)


def test_complete_collective_amplitude_retains_interference_and_local_contraction():
    A, B = space(16), space(17)
    a, b = A.basis, B.basis
    psi = (hb.joint(a[0] + a[1], b[0] + 1j * b[1])) / 2
    L = (a[0] @ hb.dag(a[1]) + (0.4 + .2j) * b[0] @ hb.dag(b[1]))
    acted = L @ psi
    # Composition resolves the complete physical endpoints of the amplitude.
    operator = acted._expression.args[0]
    out = factor_action(operator, psi._expression, execution())
    assert out is not None and len(product_terms(out._expression).terms) == 2
    reference = hb.matrix(L, space=A & B) @ hb.matrix(psi)
    view = product_terms(out._expression)
    probability = inner_products(view, view, execution()).real
    assert probability == pytest.approx(np.vdot(reference, reference).real)
    conditioned = factor_normalized(out, probability, execution())
    assert_allclose(hb.matrix(conditioned), reference / np.linalg.norm(reference), atol=2e-12)
    reduced = hb.partial_trace(conditioned, over=B)
    arr = (reference / np.linalg.norm(reference)).reshape(16, 17)
    assert_allclose(hb.matrix(reduced), arr @ arr.conj().T, atol=2e-12)


def test_general_complex_product_operator_maps_and_full_domain_solve():
    A, B = space(3), space(4)
    a, b = A.basis, B.basis
    X = (1.3 - .7j) * ((hb.joint(a[0], b[1])) @ hb.dag(hb.joint(a[1], b[0] + .2j * b[2])))
    H = coupling(A, .4) + coupling(B, .7)
    model = hb.coherent(H)
    E = hb.evolution_map(model, .23, space=A & B)
    K = hb.kraus_map(hb.identity(A) + .1j * a[0] @ hb.dag(a[1]), source=A, target=A)
    out = E @ (K @ (E @ X))
    U = expm(-.23j * hb.matrix(H, space=A & B))
    km = np.kron(np.eye(3) + .1j * hb.matrix(a[0] @ hb.dag(a[1])), np.eye(4))
    expected = U @ km @ U @ hb.matrix(X) @ U.conj().T @ km.conj().T @ U.conj().T
    assert_allclose(hb.matrix(out), expected, atol=2e-11)
    assert product_terms(out._expression) is not None
    combined = (E + (.3 + .2j) * hb.identity_map(A & B)) @ X
    assert_allclose(hb.matrix(combined), U @ hb.matrix(X) @ U.conj().T + (.3 + .2j) * hb.matrix(X), atol=2e-11)
    matrix = hb.matrix(E)
    assert matrix.shape == (144, 144)
    assert_allclose(matrix, np.kron(U.conj(), U), atol=2e-11)
    assert_allclose(hb.matrix(hb.solve(E, E @ X)), hb.matrix(X), atol=2e-11)


def test_product_precision_transfer_and_tiny_branch_scale_preserve_weight():
    A, B = space(16), space(17)
    a, b = A.basis, B.basis
    model = hb.coherent(coupling(A, .2) + coupling(B, .3))
    out = hb.evolve(hb.joint(a[0], b[1]), model, .2)
    moved = hb.transfer(out, precision="fp32")
    assert all(owner.fp32 for owner in storage_owners(moved._expression))
    assert product_terms(moved._expression).elements == 4
    assert_allclose(hb.matrix(moved), hb.matrix(out), atol=8e-8)

    exe = execution("native", precision="fp32")
    small = hb.joint(hb.ket(np.eye(16, dtype=complex)[:, 0] * 1e-40, space=A), b[0])
    view = product_terms(small._expression)
    probability = inner_products(view, view, exe).real
    assert 0 < probability < 1e-79
    normalized = factor_normalized(small, probability, exe)
    assert_allclose(hb.matrix(normalized), hb.matrix(hb.joint(a[0], b[0])), atol=2e-7)


def test_factor_partial_trace_migrates_kept_leaves_and_rechecks_positivity():
    A, B = space(16), space(17)
    initial = hb.joint(A.basis[0], B.basis[1])
    model = hb.coherent(coupling(A, .2) + coupling(B, .3))
    state = hb.density(hb.evolve(initial, model, .2, precision="fp64"))
    assert state._positive_by_construction
    assert all(owner.precision == "fp64" for owner in storage_owners(state._expression))

    same = hb.partial_trace(state, over=B)
    moved = hb.partial_trace(state, over=B, precision="fp32")
    assert same._positive_by_construction
    assert not moved._positive_by_construction
    owners = storage_owners(moved._expression)
    assert owners and all(owner.precision == "fp32" for owner in owners)
    assert_allclose(hb.matrix(moved), hb.matrix(same), atol=2e-7)


def test_high_gram_cost_does_not_erase_unchanged_local_product_sum():
    A, B = space(4), space(5)
    a, b = A.basis, B.basis
    psi = ((hb.joint(a[0], b[0])) + 1j * (hb.joint(a[1], b[1])) + (hb.joint(a[2], b[2]))) / np.sqrt(3)
    assert not product_terms(psi._expression).profitable()
    H = coupling(A, .3) + coupling(B, .4)
    out = hb.evolve(psi, hb.coherent(H), .2)
    result = product_terms(out._expression)
    assert result is not None and len(result.groups) == 2
    assert len(result.terms) == 3
    U = np.kron(expm(-.2j * hb.matrix(coupling(A, .3))), expm(-.2j * hb.matrix(coupling(B, .4))))
    assert_allclose(hb.matrix(out), U @ hb.matrix(psi), atol=2e-11)


def test_heterogeneous_zero_map_materialization_keeps_full_columns():
    system = space(3)
    single = hb.kraus_map(hb.identity(system), precision="fp32")
    double = hb.kraus_map(hb.identity(system), precision="fp64")
    mapping = (0 * single) @ double
    assert_allclose(hb.matrix(mapping), np.zeros((9, 9)), atol=0)
    rhs = hb.density(system.basis[0])
    with pytest.raises((ValueError, RuntimeError)):
        hb.solve(mapping, rhs)


def test_large_cancelling_gram_coefficients_use_exact_coordinate_fallback():
    A, B = space(64), space(64)
    a = np.eye(64, dtype=complex)[:, 0]
    x = hb.joint(hb.ket(a, space=A), hb.ket(a, space=B))
    y = hb.joint(hb.ket(a.copy(), space=A), hb.ket(a.copy(), space=B))
    z = hb.joint(A.basis[1], B.basis[1])
    psi = 1e200 * x - 1e200 * y + z
    view = product_terms(psi._expression)
    assert view.profitable()
    assert inner_products(view, view, execution()) == pytest.approx(1)
    out = hb.evolve(psi, hb.coherent(hb.identity(A) + hb.identity(B)), .1)
    assert_allclose(hb.matrix(out), np.exp(-.2j) * hb.matrix(z), atol=2e-11)


def test_exact_shared_factor_is_retained_without_numeric_rank_detection():
    A, B = space(16), space(17)
    a, b = A.basis, B.basis
    state = ((hb.joint(a[0], b[0])) + 1j * (hb.joint(a[0], b[1]))) / np.sqrt(2)
    view = product_terms(state._expression)
    assert len(view.terms) == 1
    out = hb.evolve(state, hb.coherent(coupling(A, .3) + coupling(B, .4)), .2)
    assert len(product_terms(out._expression).terms) == 1
    reference = np.kron(expm(-.2j * hb.matrix(coupling(A, .3))) @ hb.matrix(a[0]),
                        expm(-.2j * hb.matrix(coupling(B, .4))) @ hb.matrix((b[0] + 1j*b[1])/np.sqrt(2)))
    assert_allclose(hb.matrix(out), reference, atol=2e-11)


def test_normalized_product_keeps_support_of_a_rounded_scalar_zero():
    from hilbera.numerics.support import support

    a, b = space(16), space(17)
    coefficient = (hb.sin(0) + 1e16 + 1) - 1e16
    assert hb.scalar_value(coefficient) == 0
    state = (hb.joint(a.basis[0], b.basis[0])) + coefficient * (hb.joint(a.basis[1], b.basis[1]))
    result = factor_normalized(state, 1., execution())
    assert support(result._expression) == support(state._expression)
    assert (18, 0) in support(result._expression)
    assert_allclose(hb.matrix(result), hb.matrix(hb.joint(a.basis[0], b.basis[0])), atol=0)
