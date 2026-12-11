"""Exact support proofs never infer zeros from computed amplitudes."""

from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.placement import place_square
from hilbera.algebra.spaces import coordinate_at, coordinate_index
from hilbera.numerics.lowering import numeric_value
from hilbera.numerics.support import kraus_support, support


def _space(dimension):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dimension)))


def test_configuration_and_tensor_support_preserve_every_coherence():
    # N is declared before the electronic alternatives: written factor order
    # differs from the canonical coordinate order.
    nuclear, ground, excited = _space(3), _space(2), _space(1)
    electronic = ground | excited
    system = (ground & nuclear) | (excited & nuclear)
    g = electronic.inclusion(ground) @ ground.basis[1]
    e = electronic.inclusion(excited) @ excited.basis[0]
    psi = hb.joint(g + 1j * e, nuclear.basis[2])
    indices = {
        coordinate_index(system, coordinate_at(part, index) + coordinate_at(nuclear, 2))
        for part, index in ((ground, 1), (excited, 0))
    }
    assert support(psi._expression) == frozenset((i, 0) for i in indices)
    assert support(hb.density(psi)._expression) == frozenset((i, j) for i in indices for j in indices)


def test_boolean_algebra_keeps_cancellation_and_underflow_paths():
    system = _space(3)
    a, b, c = system.basis
    first, second = a @ hb.dag(b), b @ hb.dag(c)
    assert support((first - first)._expression) == frozenset(((0, 1),))
    assert support(((1e-300 * first) @ (1e-300 * second))._expression) == frozenset(((0, 2),))
    assert support((0 * first)._expression) == frozenset()
    assert support((first @ first)._expression) == frozenset()
    assert support(((first + second) ** 2)._expression) == frozenset(((0, 2),))


def test_time_support_never_evaluates_callbacks_or_a_time_sample():
    system = _space(2)
    a, b = system.basis

    def opaque(_):
        raise AssertionError("support must not evaluate time callbacks")

    transition = a @ hb.dag(b)
    for coefficient in (hb.sin(hb.t), hb.time_coefficient(opaque), hb.cos(2 * hb.t) - 1):
        assert support((coefficient * transition)._expression) == frozenset(((0, 1),))


def test_single_coherent_kraus_and_independent_channels_have_different_support():
    system = _space(3)
    a, b, c = system.basis
    left, right = a @ hb.dag(c), b @ hb.dag(c)
    source = frozenset(((2, 2),))
    coherent = kraus_support(((left + right)._expression,), source)
    separate = kraus_support((left._expression, right._expression), source)
    assert coherent == frozenset(((0, 0), (0, 1), (1, 0), (1, 1)))
    assert separate == frozenset(((0, 0), (1, 1)))
    # An arbitrary complex input need not carry the transposed coordinate.
    general = kraus_support(((left + right + c @ hb.dag(a))._expression,), frozenset(((2, 0),)))
    assert general == frozenset(((0, 2), (1, 2)))


def test_opaque_resident_values_need_an_explicit_proof_and_are_never_scanned():
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution

    system = _space(3)
    owner = execution("native", precision="fp32")
    values = np.zeros((3, 3), complex)
    values[0, 2] = values[2, 0] = 1e-300
    value = upload_array(owner, values)
    # FP32 storage has lost both amplitudes. The numerical buffer is opaque
    # to mathematical support: zero storage cannot establish a zero map.
    assert not export_array(owner, value).any()
    unknown = numeric_value(value, owner, system, system)
    assert support(unknown._expression) is None
    proof = frozenset(((0, 2), (2, 0)))
    known = numeric_value(value, owner, system, system, support=proof)
    assert support(known._expression) == proof
    assert known.source == known.target == system
    projection = system.basis[0] @ hb.dag(system.basis[0])
    assert support((projection @ unknown @ projection)._expression) == frozenset(((0, 0),))


def test_host_literals_use_exact_zeros_and_analysis_has_a_budget():
    system = _space(3)
    entries = np.zeros((3, 3), complex)
    entries[0, 2] = 1e-300
    value = hb.operator(entries, source=system)
    assert support(value._expression) == frozenset(((0, 2),))
    assert support(value._expression, limit=2) is None
    # The sparse ket needs one output coordinate regardless of the total
    # product dimension; there is no joint coordinate permutation allocation.
    factors = [_space(2) for _ in range(28)]
    psi = factors[-1].basis[1]
    for factor in reversed(factors[:-1]):
        psi = hb.joint(psi, factor.basis[0])
    assert psi.space.dim == 2**28
    assert support(psi._expression) == frozenset(((1, 0),))
    # A completely supported product density also has a cheap conservative
    # answer; it must not enumerate the square of the joint dimension.
    psi = factors[-1].basis[0] + factors[-1].basis[1]
    for factor in reversed(factors[:-1]):
        psi = hb.joint(psi, factor.basis[0] + factor.basis[1])
    assert support(hb.density(psi)._expression) is None


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_lift_and_rectangular_tensor_support_match_independent_coordinates(precision):
    first, second, third = _space(2), _space(3), _space(2)
    local = first.basis[1] @ hb.dag(first.basis[0])
    system = first & second & third
    placed = place_square(local._expression, system)
    expected = frozenset((6 + i, i) for i in range(6))
    assert support(placed) == expected
    operator = hb.operator([[0, 1], [0, 0]], source=third)
    inserted = first.basis[1] @ operator
    actual = hb.matrix(inserted, precision=precision)
    expected = frozenset(zip(*np.nonzero(actual)))
    assert support(inserted._expression) == expected


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_partial_trace_and_transfer_keep_proved_support(precision):
    field, ground, excited = _space(2), _space(1), _space(2)
    electronic = ground | excited
    g = electronic.inclusion(ground) @ ground.basis[0]
    e = electronic.inclusion(excited) @ excited.basis[0]
    joint = (hb.joint(g, field.basis[0])) + 1j * (hb.joint(e, field.basis[0]))
    reduced = hb.partial_trace(.3 * hb.density(joint), over=field, precision=precision)
    expected = .3 * np.array([[1, -1j, 0], [1j, 1, 0], [0, 0, 0]])
    assert_allclose(hb.matrix(reduced), expected, atol=1e-7)
    proof = frozenset((i, j) for i in range(2) for j in range(2))
    assert support(reduced._expression) == proof
    moved = hb.transfer(reduced, precision="fp64" if precision == "fp32" else "fp32")
    assert support(moved._expression) == proof
    assert moved.source == moved.target == electronic


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_measurement_preserves_branch_support_and_normalization(precision):
    system, field = _space(3), _space(2)
    a, b, c = system.basis
    zero, one = field.basis
    psi = ((hb.joint(a, zero)) + (hb.joint(b, one))) / sqrt(2)
    instrument = hb.Instrument({0: hb.dag(zero), 1: hb.dag(one)})
    branches = hb.measurement_outcomes(psi, instrument, precision=precision)
    for index, branch in enumerate(branches):
        assert branch.probability == pytest.approx(.5, abs=1e-7)
        assert support(branch.state._expression) == frozenset(((index, 0),))
        assert branch.state.space == system
    coarse = hb.Instrument({"all": (hb.dag(zero), hb.dag(one))})
    (branch,) = hb.measurement_outcomes(psi, coarse, precision=precision)
    assert support(branch.state._expression) == frozenset(((0, 0), (1, 1)))
    assert_allclose(hb.matrix(branch.state), np.diag([.5, .5, 0]), atol=1e-7)


def test_tolerance_valid_resident_support_expands_before_hermitian_normalization():
    # A zero-duration call validates a slightly non-Hermitian input but does
    # not perform the endpoint correction. The next interval must include
    # both partner coordinates, even when that buffer is marked normalized.
    from hilbera.numerics.support import support
    space = hb.HilbertSpace(hb.Ket(), hb.Ket())
    initial = hb.density(hb.operator([[1, 2e-10], [0, 0]], source=space))
    model = hb.coherent(hb.zero(space))
    resident = hb.evolve(initial, model, 0)
    endpoint = hb.evolve(resident, model, .2, breakpoints=[.1])
    assert_allclose(hb.matrix(endpoint), [[1, 1e-10], [1e-10, 0]], rtol=2e-14, atol=0)
    assert support(endpoint._expression) == frozenset(((0, 0), (0, 1), (1, 0)))
