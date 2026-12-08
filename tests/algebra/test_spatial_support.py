import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import HilbertSpace, Ket, SpaceError, at_time, dag, density, harmonic, identity, matrix, on, operator, partial_trace, reorder, swap
from hilbera.algebra.linear import from_node
from hilbera.algebra.placement import local_terms, tensor_lift
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import execution
from hilbera.numerics.lowering import DeviceLowerer


def _space(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def test_bound_lift_retains_local_expression_and_ordered_ambient_positions():
    A, S, F = _space(2), _space(3), _space(4)
    joint = A & (S & F)
    entries = np.arange(64).reshape(8, 8) + 1j * np.eye(8)
    op = operator(entries, source=A & F, target=A & F)
    bound = on(op, joint).expression
    assert (bound.operation, bound.args) == ("lift", (op.expression, (0, 2)))
    assert bound.source == bound.target == joint
    expected = np.einsum("afbg,st->asfbtg", entries.reshape(2, 4, 2, 4), np.eye(3))
    assert_allclose(matrix(from_node(bound)), expected.reshape(24, 24))

    # Every leaf can be active even when the local and ambient tensor groupings differ.
    regrouped = (A & S) & F
    op = operator(expected.reshape(24, 24), source=regrouped, target=regrouped)
    assert on(op, joint).expression.args == (op.expression, (0, 1, 2))
    assert_allclose(matrix(on(op, joint)), matrix(op))


def test_local_terms_find_same_union_for_coherent_sum_and_keep_collapse_sum():
    A, S, F, T = _space(2), _space(3), _space(4), _space(2)
    joint = (A & S) & (F & T)
    a0, a1 = A.basis
    f0, f1, *_ = F.basis
    la, lf = a0 @ dag(a1), f0 @ dag(f1)
    ha, hf = la + dag(la), lf + dag(lf)
    collapse = la + 1j * lf
    expected_support = (0, 2), A & F
    assert local_terms(joint, ((ha + hf).expression,), ())[:2] == expected_support
    assert local_terms(joint, (ha.expression, hf.expression), ())[:2] == expected_support

    def extract(terms):
        return local_terms(joint, (term.expression for term in terms), (collapse.expression,))

    axes, active, (combined,), (channel,) = extract((ha + hf,))
    separate_axes, separate_active, separate, (other_channel,) = extract((ha, hf))
    assert (axes, active) == (separate_axes, separate_active) == expected_support
    assert_allclose(matrix(from_node(combined)), sum(matrix(from_node(term)) for term in separate))
    assert channel.operation == other_channel.operation == "add"
    assert_allclose(matrix(from_node(channel)), np.kron(matrix(la), np.eye(F.dim)) + 1j * np.kron(np.eye(A.dim), matrix(lf)))
    assert_allclose(matrix(from_node(tensor_lift(channel, joint, axes))), matrix(collapse, space=joint))


def test_local_terms_follow_nested_lifts_and_explicit_tensor_algebra():
    A, S, F = _space(2), _space(3), _space(4)
    a0, a1 = A.basis
    f0, f1, *_ = F.basis
    a, f = a0 @ dag(a1), f0 @ dag(f1)
    pair = A & S
    joint = pair & (F & S)
    a_joint = on(on(a, pair), joint, axes=(0, 1))
    f_joint = on(f, joint)
    wrapped = (dag(harmonic(3) * (a_joint + f_joint)) @ (a_joint + f_joint)) ** 2
    tensor = a_joint @ f_joint
    axes, active, terms, () = local_terms(joint, (wrapped.expression, tensor.expression), ())
    assert (axes, active) == ((0, 2), A & F)
    for reduced, original in zip(terms, (wrapped, tensor), strict=True):
        assert reduced.source == reduced.target == active
        assert_allclose(matrix(from_node(tensor_lift(reduced, joint, axes)), time=0.4), matrix(original, time=0.4))


def test_local_terms_do_not_treat_sector_zeros_or_explicit_permutations_as_identities():
    A, B, S = _space(2), _space(2), _space(3)
    sectors = A | B
    project = identity(A)
    axes, active, (term,), () = local_terms(sectors & S, (project.expression,), ())
    assert (axes, active) == ((0,), sectors)
    assert_allclose(matrix(from_node(term)), np.diag([1, 1, 0, 0]))
    assert local_terms(A & A, (swap(A, A).expression,), ()) is None

    # Having both a square sector transition and a rectangular replacement is ambiguous.
    transition = B.basis[0] @ dag(A.basis[0])
    with pytest.raises(SpaceError, match="also replace"):
        on(transition, A & sectors)


def test_conjugation_by_an_explicit_permutation_reorders_active_factors():
    A, S, F = _space(2), _space(3), _space(4)
    space, grouped = (A & S) & F, (F & A) & S
    P = reorder(space, grouped, order=(2, 0, 1))
    coordinates = np.arange(64).reshape(8, 8) + 1j * np.eye(8)
    active = F & A
    O = on(operator(coordinates, source=active, target=active), grouped)
    for value in ((dag(P) @ O) @ P, dag(P) @ (O @ P)):
        axes, resolved, (local,), () = local_terms(space, (value.expression,), ())
        assert (axes, resolved) == ((0, 2), A & F)
        lifted = from_node(tensor_lift(local, space, axes))
        assert_allclose(matrix(lifted), matrix(value))


def test_apply_lift_and_its_algebra_without_materializing_spectator_matrices(monkeypatch):
    A, S, F = _space(2), _space(19), _space(3)
    joint = A & (S & F)
    rng = np.random.default_rng(17)
    entries = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    op = operator(entries, source=A & F, target=A & F)
    lift = on(op, joint)
    combo = dag(harmonic(2) * lift + identity(joint)) @ (lift ** 3)
    columns = rng.standard_normal((joint.dim, 2)) + 1j * rng.standard_normal((joint.dim, 2))
    expected = matrix(combo, time=0.35) @ columns

    evaluate = DeviceLowerer._evaluate

    def no_lift(self, expr):
        if expr.operation == "lift":
            pytest.fail("applying to narrow columns materialized a spectator matrix")
        return evaluate(self, expr)

    monkeypatch.setattr(DeviceLowerer, "_evaluate", no_lift)
    exe = execution()
    fixed = at_time(combo, 0.35)
    result = DeviceLowerer(exe).apply(fixed.expression, upload_array(exe, columns))
    assert_allclose(export_array(exe, result), expected, atol=1e-10)


def test_partial_trace_does_not_descend_into_a_direct_sum_leaf():
    A, B, C, S = (_space(2) for _ in range(4))
    sectors = (A & B) | C
    state = (sectors.left @ (A.basis[0] & B.basis[0])) & S.basis[1]
    with pytest.raises(SpaceError, match="occur once"):
        partial_trace(state, over=A & B)
    with pytest.raises(SpaceError, match="path does not exist"):
        partial_trace(state, over=(0, 0))
    for selection in (sectors, (0,)):
        assert_allclose(matrix(partial_trace(state, over=selection)), matrix(density(S.basis[1])))


def test_zero_operators_keep_resident_precision_and_validate_scope():
    from hilbera import coherent, evolve, zero
    from hilbera.numerics.lowering import storage_owners

    a, b = _space(2), _space(2)
    stored = evolve(density(a.basis[0]), coherent(zero(a)), .1, precision="fp32")
    owners = storage_owners(stored.expression)
    sector_product = on(stored @ identity(b), a | b)
    for value in (stored**0, on((stored + identity(b))**0, a | b), sector_product):
        assert storage_owners(value.expression) == owners
    assert_allclose(matrix(stored**0, space=a | b), np.diag([1, 1, 0, 0]))
    assert_allclose(matrix(sector_product), np.zeros((4, 4)))
