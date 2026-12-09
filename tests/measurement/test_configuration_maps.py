"""Independent operator-coordinate references across physical configurations."""

from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb


def _sum_basis(*spaces):
    space = spaces[0]
    for other in spaces[1:]:
        space = space | other
    vectors = tuple(space.inclusion(part) @ vector for part in spaces for vector in part.basis)
    return space, hb.Basis(*vectors)


def _product_basis(left, right):
    return hb.Basis(*(a & b for a in left.vectors for b in right.vectors))


def _in_basis(entries, space, basis):
    return hb.operator(entries, source=space, source_basis=basis, target_basis=basis)


def _coordinates(value, basis):
    return hb.matrix(value, source_basis=basis, target_basis=basis)


@pytest.mark.parametrize("precision,tolerance", [("fp32", 3e-5), ("fp64", 3e-12)])
def test_general_local_map_preserves_every_configuration_coherence(precision, tolerance):
    ground = hb.HilbertSpace(hb.Ket(), hb.Ket())
    excited = hb.HilbertSpace(hb.Ket())
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    electronic, electronic_basis = _sum_basis(ground, excited)
    basis = _product_basis(electronic_basis, hb.Basis(*nucleus.basis))
    rng = np.random.default_rng(814)
    x = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    coefficients = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    local = hb.operator_map(coefficients, source=nucleus)
    expected = np.empty_like(x)
    for p in range(3):
        for q in range(3):
            rows, cols = slice(2*p, 2*p+2), slice(2*q, 2*q+2)
            expected[rows, cols] = (coefficients @ x[rows, cols].ravel(order="F")).reshape(2, 2, order="F")
    # These non-Hermitian, complex coefficients are a general linear map,
    # not a Kraus channel; off-diagonal electronic blocks are nonzero.
    for space in (electronic & nucleus, (ground & nucleus) | (excited & nucleus)):
        value = _in_basis(x, space, basis)
        acted = hb.apply(local, value, precision=precision)
        assert acted.source == acted.target == space
        assert_allclose(_coordinates(acted, basis), expected, atol=tolerance, rtol=tolerance)
        combined = hb.apply((2 - 1j) * local - local, value, precision=precision)
        assert_allclose(_coordinates(combined, basis), (1 - 1j) * expected,
                        atol=tolerance, rtol=tolerance)
        recovered = hb.solve(local, acted, precision=precision)
        assert_allclose(_coordinates(recovered, basis), x, atol=4*tolerance, rtol=4*tolerance)


def test_rectangular_general_map_keeps_coherence_between_distinct_spectator_configurations():
    excited = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    ground = hb.HilbertSpace(hb.Ket(), hb.Ket())
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    field = hb.HilbertSpace(hb.Ket())
    electronic, electronic_basis = _sum_basis(excited, ground)
    spectator, spectator_basis = _sum_basis(nucleus, field)
    space = ((excited & nucleus) | (ground & nucleus)) | ((excited & field) | (ground & field))
    assert space == electronic & spectator
    basis = _product_basis(spectator_basis, electronic_basis)
    rng = np.random.default_rng(889)
    x = rng.normal(size=(15, 15)) + 1j * rng.normal(size=(15, 15))
    coefficients = rng.normal(size=(4, 9)) + 1j * rng.normal(size=(4, 9))
    local = hb.operator_map(coefficients, source=excited, target=ground)
    expected = np.zeros_like(x)
    for p in range(3):
        for q in range(3):
            block = x[5*p:5*p+3, 5*q:5*q+3]
            expected[5*p+3:5*p+5, 5*q+3:5*q+5] = (coefficients @ block.ravel(order="F")).reshape(2, 2, order="F")
    result = local @ _in_basis(x, space, basis)
    assert result.source == result.target == space
    assert_allclose(_coordinates(result, basis), expected, atol=4e-13)


@pytest.mark.parametrize("precision,tolerance", [("fp32", 4e-6), ("fp64", 4e-13)])
def test_one_kraus_amplitude_is_not_split_into_independent_configuration_channels(precision, tolerance, monkeypatch):
    from hilbera.numerics import map_execution

    ground = hb.HilbertSpace(hb.Ket())
    excited = hb.HilbertSpace(hb.Ket())
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    electronic, electronic_basis = _sum_basis(ground, excited)
    space = (ground & nucleus) | (excited & nucleus)
    basis = _product_basis(electronic_basis, hb.Basis(*nucleus.basis))
    amplitudes = np.array([1, 2j, 3-1j, -2]) / sqrt(19)
    x = np.outer(amplitudes, amplitudes.conj())
    local_array = np.array([[.4, -.2j], [.3j, -.7]])
    local = hb.operator(local_array, source=nucleus)
    complete = np.kron(np.eye(2), local_array)
    expected = complete @ x @ complete.conj().T
    value = _in_basis(x, space, basis)
    prepare = map_execution.prepare_kraus
    prepared = []

    def record(lower, operators, **layouts):
        prepared.append(tuple((term.source, term.target) for term in operators))
        return prepare(lower, operators, **layouts)

    with monkeypatch.context() as guard:
        guard.setattr(map_execution, "prepare_kraus", record)
        one = hb.apply(hb.kraus_map(local), value, precision=precision)
    assert prepared == [((nucleus, nucleus),)]
    assert_allclose(_coordinates(one, basis), expected, atol=tolerance, rtol=tolerance)
    independent = hb.kraus_map((hb.identity(ground) @ local, hb.identity(excited) @ local))
    two = hb.apply(independent, value, precision=precision)
    expected_separate = expected.copy()
    expected_separate[:2, 2:] = expected_separate[2:, :2] = 0
    assert_allclose(_coordinates(two, basis), expected_separate, atol=tolerance, rtol=tolerance)
    assert np.linalg.norm(expected[:2, 2:]) > .01


@pytest.mark.parametrize("precision,tolerance", [("fp32", 5e-6), ("fp64", 5e-13)])
def test_kraus_insertion_contraction_and_measurement_keep_configuration_superpositions(precision, tolerance):
    ground = hb.HilbertSpace(hb.Ket(), hb.Ket())
    excited = hb.HilbertSpace(hb.Ket())
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    field = hb.HilbertSpace(hb.Ket(), hb.Ket())
    electronic, electronic_basis = _sum_basis(ground, excited)
    matter = (ground & nucleus) | (excited & nucleus)
    matter_basis = _product_basis(electronic_basis, hb.Basis(*nucleus.basis))
    joint_basis = _product_basis(matter_basis, hb.Basis(*field.basis))
    amplitudes = np.array([1, 2j, -1j, 2, -3, 1+1j]) / sqrt(21)
    x = np.outer(amplitudes, amplitudes.conj())
    coefficients = np.array([1, 2j]) / sqrt(5)
    f = hb.ket(coefficients, space=field)
    prepare = hb.kraus_map(f)
    joint = hb.apply(prepare, _in_basis(x, matter, matter_basis), precision=precision)
    embedding = np.kron(np.eye(6), coefficients.reshape(2, 1))
    assert joint.source == (ground & nucleus & field) | (excited & nucleus & field)
    assert_allclose(_coordinates(joint, joint_basis), embedding @ x @ embedding.conj().T,
                    atol=tolerance, rtol=tolerance)
    contracted = hb.apply(hb.kraus_map(hb.dag(f)), joint, precision=precision)
    assert contracted.source == matter
    assert_allclose(_coordinates(contracted, matter_basis), x, atol=tolerance, rtol=tolerance)

    instrument = hb.Instrument({0: hb.dag(nucleus.basis[0]), 1: hb.dag(nucleus.basis[1])})
    psi = hb.ket(amplitudes, space=matter, basis=matter_basis)
    for outcome in hb.measurement_outcomes(psi, instrument, precision=precision):
        column = amplitudes.reshape(3, 2)[:, outcome.outcome]
        probability = np.vdot(column, column).real
        assert outcome.probability == pytest.approx(probability, rel=tolerance)
        assert outcome.state.space == electronic
        assert_allclose(hb.matrix(outcome.state, target_basis=electronic_basis).ravel(),
                        column / sqrt(probability), atol=tolerance, rtol=tolerance)
        weighted = hb.apply(hb.instrument_map(instrument, outcome.outcome), hb.density(psi),
                            precision=precision)
        assert_allclose(_coordinates(weighted, electronic_basis), np.outer(column, column.conj()),
                        atol=tolerance, rtol=tolerance)


def test_general_map_rejects_incomplete_declared_local_domain():
    a, b, c, spectator = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(4))
    local = hb.operator_map(np.eye(16), source=a | b)
    incomplete = (a & spectator) | (c & spectator)
    with pytest.raises(hb.SpaceError):
        local @ hb.identity(incomplete)


def test_completed_map_compositions_keep_their_local_intermediate_endpoints():
    a, b, c, d, spectator = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(5))
    electronic, electronic_basis = _sum_basis(a, d)
    space = (a & spectator) | (d & spectator)
    basis = _product_basis(hb.Basis(*spectator.basis), electronic_basis)
    rng = np.random.default_rng(442)
    arrays = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(3)]
    first = hb.operator_map(arrays[0], source=a, target=b)
    second = hb.operator_map(arrays[1], source=b, target=c)
    third = hb.operator_map(arrays[2], source=c, target=d)
    coefficients = arrays[2] @ arrays[1] @ arrays[0]
    x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    expected = np.zeros_like(x)
    for p in range(2):
        for q in range(2):
            block = x[4*p:4*p+2, 4*q:4*q+2]
            expected[4*p+2:4*p+4, 4*q+2:4*q+4] = (coefficients @ block.ravel(order="F")).reshape(2, 2, order="F")
    for expression in ((third @ second) @ first, third @ (second @ first)):
        assert expression.source == a and expression.target == d
        result = expression @ _in_basis(x, space, basis)
        assert_allclose(_coordinates(result, basis), expected, atol=3e-12)


def test_multiconfiguration_local_map_uses_the_complete_shared_context_family():
    a, b, c, d, unrelated = (hb.HilbertSpace(hb.Ket()) for _ in range(5))
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    field = hb.HilbertSpace(hb.Ket())
    pieces = tuple(local & spectator for spectator in (nucleus, field) for local in (a, b, c, d))
    space = pieces[0]
    for piece in (*pieces[1:], unrelated & field):
        space = space | piece
    vectors = tuple(space.inclusion(local & spectator) @ (vector & rest)
                    for spectator in (nucleus, field)
                    for rest in spectator.basis
                    for local in (a, b, c, d)
                    for vector in local.basis)
    vectors += (space.inclusion(unrelated & field) @ (unrelated.basis[0] & field.basis[0]),)
    basis = hb.Basis(*vectors)
    rng = np.random.default_rng(719)
    coefficients = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    x = rng.normal(size=(13, 13)) + 1j * rng.normal(size=(13, 13))
    expected = np.zeros_like(x)
    for p in range(3):
        for q in range(3):
            block = x[4*p:4*p+2, 4*q:4*q+2]
            expected[4*p+2:4*p+4, 4*q+2:4*q+4] = (coefficients @ block.ravel(order="F")).reshape(2, 2, order="F")
    mapping = hb.operator_map(coefficients, source=a | b, target=c | d)
    result = mapping @ _in_basis(x, space, basis)
    assert result.source == result.target == space
    assert_allclose(_coordinates(result, basis), expected, atol=4e-13)


def test_contraction_into_one_output_adds_configuration_amplitudes_coherently():
    ground, excited = (hb.HilbertSpace(hb.Ket()) for _ in range(2))
    nucleus = hb.HilbertSpace(hb.Ket(), hb.Ket())
    electronic, electronic_basis = _sum_basis(ground, excited)
    space = (ground & nucleus) | (excited & nucleus)
    basis = _product_basis(electronic_basis, hb.Basis(*nucleus.basis))
    plus = hb.ket([1/sqrt(2), 1j/sqrt(2)], space=electronic, basis=electronic_basis)
    minus = hb.ket([1/sqrt(2), -1j/sqrt(2)], space=electronic, basis=electronic_basis)
    amplitudes = np.array([1, 1j, -2j, 2]) / sqrt(10)
    psi = hb.ket(amplitudes, space=space, basis=basis)
    x = np.outer(amplitudes, amplitudes.conj())
    contraction = np.kron(np.array([[1, -1j]]) / sqrt(2), np.eye(2))
    expected = contraction @ x @ contraction.conj().T
    branch = hb.kraus_map(hb.dag(plus)) @ hb.density(psi)
    assert branch.source == branch.target == nucleus
    assert_allclose(hb.matrix(branch), expected, atol=3e-14)
    assert_allclose(hb.matrix(hb.dag(plus) @ psi).ravel(), contraction @ amplitudes, atol=3e-14)
    read = hb.Instrument({"plus": hb.dag(plus), "minus": hb.dag(minus)})
    outcome = hb.measurement_outcomes(psi, read)[0]
    assert outcome.probability == pytest.approx(np.trace(expected).real)
    assert_allclose(hb.matrix(hb.density(outcome.state)), expected / np.trace(expected), atol=3e-14)
