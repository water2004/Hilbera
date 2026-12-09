"""Independent coordinate references for shared factors and configuration blocks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import hilbera as hb
from hilbera.algebra.expression import evaluate_scalar
from hilbera.algebra.placement import place
from hilbera.algebra.spaces import UNIT, factors
from hilbera.numerics.fourier import operator_terms
from hilbera.numerics.operator_space import includes_layout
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
    input_basis = hb.Basis(*(e & f & n for e in electronic_vectors
                             for f in field.basis for n in nuclear.basis))
    output_basis = hb.Basis(*(e & f for e in electronic_vectors for f in field.basis))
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
    basis = hb.Basis(*(e & n for e in electronic_vectors for n in nuclear.basis))
    entries = np.arange(source.dim**2).reshape(source.dim, source.dim) + 1j * np.eye(source.dim)
    general = hb.operator(entries, source=source, source_basis=basis, target_basis=basis)
    reduced = hb.partial_trace(general, over=electronic)
    assert reduced.source == reduced.target == nuclear
    expected = entries.reshape(electronic.dim, nuclear.dim, electronic.dim, nuclear.dim).trace(axis1=0, axis2=2)
    assert_allclose(hb.matrix(reduced), expected)
    assert_allclose(hb.matrix(hb.partial_trace(general, over=UNIT)), hb.matrix(general))
    assert hb.scalar_value(hb.partial_trace(general, over=source)) == pytest.approx(np.trace(entries))


def test_empty_configuration_keeps_coherence_and_can_be_a_layout_block():
    nuclear, occupied = _space(2), _space(1)
    electronic = UNIT | occupied
    source = nuclear | (occupied & nuclear)
    vacuum = electronic.inclusion(UNIT)
    present = electronic.inclusion(occupied) @ occupied.basis[0]
    electronic_basis = hb.Basis(vacuum, present)
    basis = hb.Basis(*(e & n for e in (vacuum, present) for n in nuclear.basis))
    amplitudes = np.array([1, 2j, 3 - 1j, -2]) / 7
    psi = hb.ket(amplitudes, space=source, basis=basis)
    reduced = hb.partial_trace(psi, over=nuclear)
    expected = amplitudes.reshape(2, 2) @ amplitudes.reshape(2, 2).conj().T
    assert reduced.space == electronic
    assert_allclose(hb.matrix(reduced, source_basis=electronic_basis, target_basis=electronic_basis), expected)
    layout = hb.OperatorSpace(electronic, blocks=(UNIT, occupied))
    with pytest.raises(ValueError, match="off-block"):
        layout.encode(reduced)
    assert_allclose(layout.encode(reduced, check=False), np.diag(expected))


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


def test_operator_blocks_partition_configurations_and_preserve_block_order():
    nuclear, ground, excited = _space(2), _space(2), _space(1)
    factorized = (ground | excited) & nuclear
    distributed = (ground & nuclear) | (excited & nuclear)
    blocks = ground & nuclear, excited & nuclear
    left = hb.OperatorSpace(factorized, blocks=blocks)
    right = hb.OperatorSpace(distributed, blocks=blocks)
    assert left == right and hash(left) == hash(right)
    assert left.dim == blocks[0].dim**2 + blocks[1].dim**2
    # Each local matrix uses its own canonical coordinates; block order remains
    # a declared operator-coordinate choice even when Hilbert identities agree.
    x = np.arange(blocks[0].dim**2).reshape(blocks[0].dim, blocks[0].dim) + .5j
    y = np.array([[3, 2j], [4 - 1j, 5]])
    jg, je = (factorized.inclusion(block) for block in blocks)
    value = jg @ hb.operator(x, source=blocks[0]) @ hb.dag(jg) + je @ hb.operator(y, source=blocks[1]) @ hb.dag(je)
    expected = np.concatenate((x.ravel(order="F"), y.ravel(order="F")))
    assert_allclose(left.encode(value), expected)
    assert_allclose(hb.matrix(right.decode(expected)), hb.matrix(value))
    reverse = hb.OperatorSpace(distributed, blocks=tuple(reversed(blocks)))
    assert reverse != left
    assert_allclose(reverse.encode(value), np.concatenate((y.ravel(order="F"), x.ravel(order="F"))))
    assert_array_equal(left.indices, right.indices)


def test_operator_blocks_reject_missing_overlapping_and_unrelated_configurations():
    a, b, c, d = (_space(1) for _ in range(4))
    total = (a | b) & (c | d)
    valid = (a & (c | d), b & c, b & d)
    assert hb.OperatorSpace(total, blocks=valid).dim == 6
    for blocks in ((a & c, b & c),
                   (a & (c | d), (a & d) | (b & c) | (b & d)),
                   (a & c, a & d, b & c, d)):
        with pytest.raises(hb.SpaceError, match="partition"):
            hb.OperatorSpace(total, blocks=blocks)


def test_blocked_layout_inclusions_use_configuration_subspaces():
    a, b, c, d = (_space(1) for _ in range(4))
    total = (a | b) & (c | d)
    fine = hb.OperatorSpace(total, blocks=(a & c, a & d, b & c, b & d))
    grouped = hb.OperatorSpace(total, blocks=(a & (c | d), b & (c | d)))
    crossed = hb.OperatorSpace(total, blocks=((a | b) & c, (a | b) & d))
    full = hb.OperatorSpace(total)
    assert includes_layout(grouped, fine)
    assert includes_layout(crossed, fine)
    assert includes_layout(full, grouped)
    assert not includes_layout(fine, grouped)
    assert not includes_layout(grouped, crossed)
    assert not includes_layout(crossed, grouped)
    # Explicit full-space blocks are merely a coordinate layout and are valid
    # even on an irreducible primitive or the empty configuration.
    assert includes_layout(hb.OperatorSpace(a, blocks=(a,)), hb.OperatorSpace(a))
    assert includes_layout(hb.OperatorSpace(UNIT, blocks=(UNIT,)), hb.OperatorSpace(UNIT))


def test_operator_blocks_do_not_discard_cross_configuration_coherences():
    nuclear, ground, excited = _space(2), _space(1), _space(1)
    total = (ground | excited) & nuclear
    layout = hb.OperatorSpace(total, blocks=(ground & nuclear, excited & nuclear))
    psi = (ground.basis[0] | (1j * excited.basis[0])) & nuclear.basis[0]
    value = hb.density(psi)
    with pytest.raises(ValueError, match="off-block"):
        layout.encode(value)
    projected = layout.decode(layout.encode(value, check=False))
    expected = hb.density(total.inclusion(ground & nuclear) @ (ground.basis[0] & nuclear.basis[0]))
    expected += hb.density(total.inclusion(excited & nuclear) @ (excited.basis[0] & nuclear.basis[0]))
    assert_allclose(hb.matrix(projected), hb.matrix(expected))
    with pytest.raises(ValueError, match="off-block"):
        hb.identity_map(layout) @ value


def test_blocked_evolution_proves_invariance_and_preserves_complex_solves():
    nuclear, ground, excited = _space(2), _space(1), _space(1)
    total = (ground | excited) & nuclear
    layout = hb.OperatorSpace(total, blocks=(ground & nuclear, excited & nuclear))
    g, e = ground.basis[0], excited.basis[0]
    n0, n1 = nuclear.basis
    electron_vectors = _electronic_basis(ground, excited)
    basis = hb.Basis(*(v & n for v in electron_vectors for n in nuclear.basis))
    source = hb.density(hb.operator(np.diag([.4, 0, 0, .6]), source=total,
                                   source_basis=basis, target_basis=basis))
    x = n0 @ hb.dag(n1) + n1 @ hb.dag(n0)
    result = hb.evolve(source, hb.coherent(.7 * x), .3, layout=layout)
    theta = .7 * .3
    u = np.array([[np.cos(theta), -1j * np.sin(theta)],
                  [-1j * np.sin(theta), np.cos(theta)]])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = .4 * np.outer(u[:, 0], u[:, 0].conj())
    expected[2:, 2:] = .6 * np.outer(u[:, 1], u[:, 1].conj())
    assert_allclose(hb.matrix(result, source_basis=basis, target_basis=basis), expected, atol=2e-10)

    rhs = (2 - 3j) * source
    solved = hb.solve((1 + 2j) * hb.identity_map(layout), rhs)
    assert_allclose(hb.matrix(solved), hb.matrix(rhs) / (1 + 2j))
    transition = g @ hb.dag(e)
    with pytest.raises(ValueError, match="invariant|leakage"):
        hb.evolve(source, hb.coherent(transition + hb.dag(transition)), .2, layout=layout)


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
    assert drift == ((axes[0], {(0, 0): -1j, (1, 1): 1j - .5}),)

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
