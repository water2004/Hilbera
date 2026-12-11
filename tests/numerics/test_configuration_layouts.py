"""Independent coordinate references for shared factors and configuration blocks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.expression import evaluate_scalar
from hilbera.algebra.placement import place
from hilbera.algebra.spaces import UNIT, factors
from hilbera.numerics.fourier import operator_terms
from hilbera.numerics.tensor_drift import factorized_drift
from hilbera.numerics.tensor_support import independent_terms, local_terms


def _space(dim):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dim)))


def _electronic_basis(ground, excited):
    total = ground | excited
    return tuple(total.inclusion(part) @ vector
                 for part in (ground, excited) for vector in part.basis)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_partial_trace_shared_factor_keeps_cross_configuration_coherence(precision):
    # Declare N first: its numerical axis precedes the electronic sum, whereas
    # the independently chosen input basis below orders electron, field, N.
    nuclear, ground, excited, field = (_space(n) for n in (2, 2, 1, 2))
    electronic = ground | excited
    source = (ground & nuclear & field) | (excited & nuclear & field)
    kept = electronic & field
    electronic_vectors = _electronic_basis(ground, excited)
    input_basis = hb.Basis(*(hb.joint(hb.joint(e, f), n) for e in electronic_vectors
                             for f in field.basis for n in nuclear.basis))
    output_basis = hb.Basis(*(hb.joint(e, f) for e in electronic_vectors for f in field.basis))
    rng = np.random.default_rng(138)
    amplitudes = (rng.normal(size=source.dim) + 1j * rng.normal(size=source.dim)) / 9
    psi = hb.ket(amplitudes, space=source, basis=input_basis)
    expected = amplitudes.reshape(kept.dim, nuclear.dim)
    expected = expected @ expected.conj().T
    # Both electronic cross blocks are nonzero, so a per-sector trace fails.
    assert np.linalg.norm(expected[:ground.dim * field.dim, ground.dim * field.dim:]) > .01
    for state in (psi, hb.density(psi)):
        reduced = hb.partial_trace(state, over=nuclear, precision=precision)
        assert reduced.space == kept
        assert isinstance(reduced, hb.DensityOperator)
        actual = hb.matrix(reduced, source_basis=output_basis, target_basis=output_basis)
        assert_allclose(actual, expected, rtol=8e-6, atol=2e-7)
        assert hb.trace(reduced) == pytest.approx(np.vdot(amplitudes, amplitudes).real, rel=5e-6)

    entries = rng.normal(size=(source.dim, source.dim)) + 1j * rng.normal(size=(source.dim, source.dim))
    general = hb.operator(entries, source=source, source_basis=input_basis, target_basis=input_basis)
    reduced = hb.partial_trace(general, over=nuclear, precision=precision)
    expected = entries.reshape(kept.dim, nuclear.dim, kept.dim, nuclear.dim).trace(axis1=1, axis2=3)
    assert type(reduced) is hb.Operator
    assert_allclose(hb.matrix(reduced, source_basis=output_basis, target_basis=output_basis),
                    expected, rtol=8e-6, atol=3e-7)


def test_partial_trace_composite_sum_factor_and_unit():
    nuclear, ground, excited = _space(2), _space(1), _space(2)
    electronic = ground | excited
    source = (ground & nuclear) | (excited & nuclear)
    electronic_vectors = _electronic_basis(ground, excited)
    basis = hb.Basis(*(hb.joint(e, n) for e in electronic_vectors for n in nuclear.basis))
    entries = np.arange(source.dim**2).reshape(source.dim, source.dim) + 1j * np.eye(source.dim)
    general = hb.operator(entries, source=source, source_basis=basis, target_basis=basis)
    reduced = hb.partial_trace(general, over=electronic)
    assert reduced.source == reduced.target == nuclear
    expected = entries.reshape(electronic.dim, nuclear.dim, electronic.dim, nuclear.dim).trace(axis1=0, axis2=2)
    assert_allclose(hb.matrix(reduced), expected)
    assert_allclose(hb.matrix(hb.partial_trace(general, over=UNIT)), hb.matrix(general))
    assert hb.scalar_value(hb.partial_trace(general, over=source)) == pytest.approx(np.trace(entries))


def test_empty_configuration_keeps_coherence_until_explicit_projection():
    nuclear, occupied = _space(2), _space(1)
    electronic = UNIT | occupied
    source = nuclear | (occupied & nuclear)
    vacuum = electronic.inclusion(UNIT)
    present = electronic.inclusion(occupied) @ occupied.basis[0]
    electronic_basis = hb.Basis(vacuum, present)
    basis = hb.Basis(*(hb.joint(e, n) for e in (vacuum, present) for n in nuclear.basis))
    amplitudes = np.array([1, 2j, 3 - 1j, -2]) / 7
    psi = hb.ket(amplitudes, space=source, basis=basis)
    reduced = hb.partial_trace(psi, over=nuclear)
    expected = amplitudes.reshape(2, 2) @ amplitudes.reshape(2, 2).conj().T
    assert reduced.space == electronic
    assert_allclose(hb.matrix(reduced, source_basis=electronic_basis, target_basis=electronic_basis), expected)
    projectors = (vacuum @ hb.dag(vacuum), present @ hb.dag(present))
    projected = hb.kraus_map(projectors, source=electronic) @ reduced
    assert_allclose(hb.matrix(projected, source_basis=electronic_basis, target_basis=electronic_basis),
                    np.diag(np.diag(expected)))


def test_partial_trace_rejects_absent_or_partial_configuration_factor():
    nuclear, ground, excited, unrelated = (_space(2) for _ in range(4))
    source = (ground & nuclear) | excited
    value = hb.operator(np.eye(source.dim), source=source)
    for selection in (nuclear, ground, ground & nuclear, unrelated):
        with pytest.raises(hb.SpaceError, match="common tensor factor"):
            hb.partial_trace(value, over=selection)
    correlated = (ground & nuclear) | (excited & unrelated)
    value = hb.operator(np.eye(correlated.dim), source=correlated)
    with pytest.raises(hb.SpaceError, match="common tensor factor"):
        hb.partial_trace(value, over=ground | excited)


def test_explicit_sector_projection_preserves_full_mathematical_endpoints():
    nuclear, ground, excited = _space(2), _space(2), _space(1)
    total = (ground | excited) & nuclear
    sectors = (ground & nuclear, excited & nuclear)
    projectors = tuple((j := total.inclusion(sector)) @ hb.dag(j) for sector in sectors)
    dephase = hb.kraus_map(projectors, source=total, target=total)
    psi = hb.joint(ground.basis[0] | (1j * excited.basis[0]), nuclear.basis[0])
    original = hb.density(psi)
    projected = dephase @ original
    components = tuple(hb.density(total.inclusion(sector) @ state) for sector, state in zip(
        sectors, (hb.joint(ground.basis[0], nuclear.basis[0]), hb.joint(excited.basis[0], nuclear.basis[0]))))
    expected = components[0] + components[1]
    assert dephase.source == dephase.target == total
    assert projected.source == projected.target == total
    assert_allclose(hb.matrix(projected), hb.matrix(expected))
    assert np.linalg.norm(hb.matrix(projected) - hb.matrix(original)) > 1
    # A projection is a singular full-domain map, never an invertible map on
    # the old numerical block coordinates. Identity keeps every coherence.
    assert_allclose(hb.matrix(hb.identity_map(total) @ original), hb.matrix(original))
    with pytest.raises((ValueError, RuntimeError), match="singular|rank|invert"):
        hb.solve(dephase, projected)


def test_shared_factor_evolution_and_general_complex_solve_preserve_full_domain():
    nuclear, ground, excited = _space(2), _space(1), _space(1)
    total = (ground | excited) & nuclear
    g, e = ground.basis[0], excited.basis[0]
    n0, n1 = nuclear.basis
    electron_vectors = _electronic_basis(ground, excited)
    basis = hb.Basis(*(hb.joint(v, n) for v in electron_vectors for n in nuclear.basis))
    source = .4 * hb.density(total.inclusion(ground & nuclear) @ (hb.joint(g, n0)))
    source += .6 * hb.density(total.inclusion(excited & nuclear) @ (hb.joint(e, n1)))
    source = hb.density(source)
    x = n0 @ hb.dag(n1) + n1 @ hb.dag(n0)
    result = hb.evolve(source, hb.coherent(.7 * x), .3)
    theta = .7 * .3
    u = np.array([[np.cos(theta), -1j * np.sin(theta)],
                  [-1j * np.sin(theta), np.cos(theta)]])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = .4 * np.outer(u[:, 0], u[:, 0].conj())
    expected[2:, 2:] = .6 * np.outer(u[:, 1], u[:, 1].conj())
    assert_allclose(hb.matrix(result, source_basis=basis, target_basis=basis), expected, atol=2e-10)

    rhs = (2 - 3j) * source
    solved = hb.solve((1 + 2j) * hb.identity_map(total), rhs)
    assert_allclose(hb.matrix(solved), hb.matrix(rhs) / (1 + 2j))
    transition = g @ hb.dag(e)
    model = hb.coherent(transition + hb.dag(transition))
    expanded = hb.evolve(result, model, .2)
    assert expanded.space == total
    cross = hb.matrix(expanded, source_basis=basis, target_basis=basis)[:2, 2:]
    assert np.linalg.norm(cross) > .05


def test_tensor_support_recovers_shared_factors_without_splitting_channels():
    nuclear, ground, excited, field = (_space(n) for n in (2, 1, 1, 3))
    total = (ground & nuclear & field) | (excited & nuclear & field)
    lowering = nuclear.basis[0] @ hb.dag(nuclear.basis[1])
    z = nuclear.basis[0] @ hb.dag(nuclear.basis[0]) - nuclear.basis[1] @ hb.dag(nuclear.basis[1])
    placed_h, placed_l = place(z._expression, total), place(lowering._expression, total)
    axes, active, h, channels = local_terms(total, (placed_h,), (placed_l,))
    assert tuple(factors(total)[i] for i in axes) == (nuclear,)
    assert active == nuclear
    assert len(h) == len(channels) == 1
    assert channels[0] is lowering._expression
    groups = tuple(operator_terms(x, separate_summands=True) for x in (placed_h, placed_l))
    drift = factorized_drift(total, groups, evaluate_scalar)
    assert drift == ((axes, {(0, 0): -1j, (1, 1): 1j - .5}),)

    field_h = field.basis[0] @ hb.dag(field.basis[0])
    separate = independent_terms(total, (placed_h, place(field_h._expression, total)), (placed_l,))
    assert {group[1] for group in separate} == {nuclear, field}
    assert sum(len(group[3]) for group in separate) == 1


def test_sector_restricted_common_operator_retains_projector_support():
    nuclear, ground, excited, field = (_space(n) for n in (2, 1, 1, 3))
    total = (ground & nuclear & field) | (excited & nuclear & field)
    z = nuclear.basis[0] @ hb.dag(nuclear.basis[0]) - nuclear.basis[1] @ hb.dag(nuclear.basis[1])
    expr = place((hb.identity(ground) @ z)._expression, total)
    axes, active, (local,), () = local_terms(total, (expr,), ())
    assert active == (ground | excited) & nuclear
    assert set(factors(total)[i] for i in axes) == {ground | excited, nuclear}
    from hilbera.algebra.linear import from_node
    assert_allclose(hb.matrix(from_node(local)), hb.matrix(hb.identity(ground) @ z, space=active))
