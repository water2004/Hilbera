"""Independent references for unit endpoints and physical-factor Kraus maps."""

from math import sqrt
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.space_base import UNIT
from hilbera.numerics import map_execution


@pytest.mark.parametrize("precision,tolerance", [("fp32", 4e-6), ("fp64", 4e-13)])
def test_insert_contract_kraus_preserves_arbitrary_spectator_coherences(precision, tolerance, monkeypatch):
    a = hb.HilbertSpace(hb.Ket(), hb.Ket())
    field = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    b = hb.HilbertSpace(hb.Ket(), hb.Ket())
    matter = a & b
    f = hb.ket([1, 2j, -1], space=field) / sqrt(6)
    read = hb.ket([2j, 1, 3], space=field) / sqrt(14)
    rng = np.random.default_rng(82)
    x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    operator = hb.operator(x, source=matter)
    insert = hb.kraus_map(f, precision=precision)
    contract = hb.kraus_map(hb.dag(read), precision=precision)
    # Each spectator coordinate is a physical pair (a,b); the field sits in
    # the middle of the canonical numeric coordinates. This is no CP-only test.
    coefficients = np.array([1, 2j, -1]) / sqrt(6)
    embedding = np.zeros((12, 4), dtype=complex)
    for ia in range(2):
        for ib in range(2):
            for jf in range(3):
                embedding[(ia * 3 + jf) * 2 + ib, ia * 2 + ib] = coefficients[jf]
    expected = embedding @ x @ embedding.conj().T
    overlap = np.vdot(np.array([2j, 1, 3]) / sqrt(14), coefficients)

    def no_superoperator(*args):
        pytest.fail("ordinary local Kraus action materialized a superoperator")

    with monkeypatch.context() as guard:
        guard.setattr(map_execution, "coordinates", no_superoperator)
        joint = insert @ operator
        assert joint.source == joint.target == b & field & a
        assert_allclose(hb.matrix(joint), expected, atol=tolerance, rtol=tolerance)
        reduced = contract @ joint
        assert reduced.source == reduced.target == matter
        assert_allclose(hb.matrix(reduced), abs(overlap)**2 * x, atol=tolerance, rtol=tolerance)
        assert_allclose(hb.matrix((contract @ insert) @ operator), abs(overlap)**2 * x,
                        atol=tolerance, rtol=tolerance)

    assert_allclose(hb.matrix(insert, space=matter), np.kron(embedding.conj(), embedding),
                    atol=tolerance, rtol=tolerance)


def test_unit_scalar_map_and_instrument_do_not_create_a_physical_space():
    a0, a1 = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(a0, a1)
    prepare = hb.kraus_map((sqrt(.3) * a0, sqrt(.7) * a1))
    assert prepare.source is UNIT
    assert prepare.target == space
    rho = prepare @ 2
    assert_allclose(hb.matrix(rho), np.diag([.6, 1.4]))
    branch = hb.kraus_map(hb.dag(a1)) @ rho
    assert isinstance(branch, hb.Scalar)
    assert branch.source is branch.target is UNIT
    assert hb.scalar_value(branch) == pytest.approx(1.4)
    assert_allclose(hb.matrix(prepare @ branch), np.diag([.42, .98]))
    assert_allclose(hb.matrix(hb.kraus_map(1j) @ rho), hb.matrix(rho))
    assert hb.scalar_value(hb.solve(hb.kraus_map(2), branch)) == pytest.approx(.35)

    read = hb.Instrument({0: hb.dag(a0), 1: hb.dag(a1)})
    outcomes = hb.measurement_outcomes((a0 + 1j * a1) / sqrt(2), read)
    for outcome in outcomes:
        assert outcome.probability == pytest.approx(.5)
        assert isinstance(outcome.state, hb.Scalar)
        assert hb.scalar_value(outcome.state) == 1
    zero, nonzero = hb.measurement_outcomes(a1, read)
    assert zero.state is None and zero.probability == 0
    assert hb.scalar_value(nonzero.state) == 1
    new = hb.measurement_outcomes(nonzero.state, hb.Instrument({"prepare": a0}))[0]
    assert new.probability == pytest.approx(1)
    assert_allclose(hb.matrix(new.state), hb.matrix(hb.density(a0)))


def test_mixed_kraus_terms_must_share_one_physical_output():
    a, b = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(2))
    rho = hb.density(a.basis[0])
    with pytest.raises(hb.SpaceError):
        hb.kraus_map((hb.identity(a), b.basis[0])) @ rho
    with pytest.raises(hb.SpaceError):
        hb.kraus_map((hb.dag(a.basis[0]), hb.identity(a))) @ rho


def test_partial_trace_by_nonadjacent_identity_and_complete_contraction():
    a, b, c = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(3))
    rng = np.random.default_rng(931)
    x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    value = hb.operator(x, source=c & (a & b))
    expected = np.einsum("abcaec->be", x.reshape(2, 2, 2, 2, 2, 2))
    reduced = hb.partial_trace(value, over=c & a)
    assert reduced.source == reduced.target == b
    assert_allclose(hb.matrix(reduced), expected)
    total = hb.partial_trace(value, over=a & c & b)
    assert isinstance(total, hb.Scalar)
    assert hb.scalar_value(total) == pytest.approx(np.trace(x))
    psi = hb.ket(np.arange(1, 9) + 1j, space=b & c & a)
    pure_total = hb.partial_trace(psi, over=psi.space)
    assert hb.scalar_value(pure_total) == pytest.approx(np.vdot(np.arange(1, 9) + 1j, np.arange(1, 9) + 1j))
    with pytest.raises(hb.SpaceError, match="identity"):
        hb.partial_trace(value, over=(0,))


def test_unit_and_coordinate_maps_pickle_with_their_space_identity():
    a, f = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(2))
    source, output = a, a & f
    branch = hb.kraus_map(f.basis[1], source=source, target=output)
    saved = pickle.loads(pickle.dumps((a, f, branch, f.basis[1].source)))
    restored_a, restored_f, restored_map, unit = saved
    assert unit is UNIT
    assert restored_map.source == restored_a
    assert restored_map.target == restored_f & restored_a
    result = restored_map @ hb.identity(restored_a)
    assert_allclose(hb.matrix(result), np.diag([0, 1, 0, 1]))


def test_noncontiguous_sector_layout_checks_actual_hilbert_coordinates():
    a, b, c = (hb.HilbertSpace(hb.Ket()) for _ in range(3))
    space = a | b | c
    layout = hb.OperatorSpace(space, blocks=(a | c, b))
    # The first block contains rows 0 and 2 in canonical coordinates.
    x = np.array([[2, 0, 1j], [0, 3, 0], [-2j, 0, -1]], dtype=complex)
    channel = hb.kraus_map(hb.identity(space), source=layout, target=layout)
    assert_allclose(hb.matrix(channel @ hb.operator(x, source=space)), x)
    assert_allclose(layout.encode(hb.operator(x, source=space)), [2, -2j, 1j, -1, 3])
    assert_allclose(hb.matrix(layout.decode([2, -2j, 1j, -1, 3])), x)
    av, bv, cv = a.basis[0], b.basis[0], c.basis[0]
    flip = hb.identity(space) @ (av @ hb.dag(bv) + bv @ hb.dag(av) + cv @ hb.dag(cv))
    invalid = hb.kraus_map(flip, source=layout, target=layout)
    with pytest.raises(ValueError, match="off-block"):
        invalid @ hb.operator(x, source=space)


def test_fixed_local_evolution_and_global_generator_have_different_sector_actions():
    g = hb.HilbertSpace(hb.Ket())
    e = hb.HilbertSpace(hb.Ket(), hb.Ket())
    space = g | e
    duration = .37
    model = hb.coherent(2 * hb.identity(g))
    amplitudes = np.array([1, 1j, -2]) / sqrt(6)
    rho = hb.density(hb.ket(amplitudes, space=space))
    x = np.outer(amplitudes, amplitudes.conj())
    local = hb.evolution_map(model, duration, space=g)
    global_map = hb.evolution_map(model, duration, space=space)
    contextual = hb.evolution_map(model, duration)
    projector = np.diag([1, 0, 0])
    propagator = np.diag([np.exp(-2j * duration), 1, 1])
    assert_allclose(hb.matrix(local @ rho), projector @ x @ projector, atol=2e-13)
    expected = propagator @ x @ propagator.conj().T
    assert_allclose(hb.matrix(global_map @ rho), expected, atol=2e-13)
    assert_allclose(hb.matrix(contextual @ rho), expected, atol=2e-13)
    # Ordinary map composition supplies the whole input domain when an
    # expression needs a reusable, concrete mathematical endpoint.
    scoped = hb.identity_map(space) @ contextual @ hb.identity_map(space)
    assert scoped.source == scoped.target == space
    assert_allclose(hb.matrix(scoped @ rho), expected, atol=2e-13)


def test_sector_specific_destruction_preserves_shared_nucleus_without_copying_actions():
    g, e0, e1, n0, n1 = (hb.Ket() for _ in range(5))
    ground, excited, nucleus = hb.HilbertSpace(g), hb.HilbertSpace(e0, e1), hb.HilbertSpace(n0, n1)
    nuclear = (n0 + 1j * n1) / sqrt(2)
    joint = ((g & nuclear) | (2 * (e0 & n1))) / sqrt(5)
    assert joint.space == (nucleus & excited) | (nucleus & ground)
    electronic = ground | excited
    instrument = hb.Instrument({"g": hb.dag(electronic.inclusion(ground) @ g),
                                "e0": hb.dag(electronic.inclusion(excited) @ e0),
                                "e1": hb.dag(electronic.inclusion(excited) @ e1)})
    outcomes = hb.measurement_outcomes(joint, instrument)
    assert [outcome.probability for outcome in outcomes] == pytest.approx([.2, .8, 0])
    assert outcomes[0].state.space == outcomes[1].state.space == nucleus
    assert_allclose(hb.matrix(outcomes[0].state), hb.matrix(nuclear), atol=2e-14)
    branch = hb.instrument_map(instrument, "g") @ hb.density(joint)
    assert_allclose(hb.matrix(branch), .2 * np.array([[.5, -.5j], [.5j, .5]]), atol=2e-14)
    # The nucleus is one common factor. Its contraction preserves the
    # electronic output space instead of selecting an optical sector.
    reduced = hb.kraus_map(hb.dag(n0)) @ hb.density(joint)
    assert reduced.source == reduced.target == ground | excited
    assert_allclose(hb.matrix(reduced), np.diag([.1, 0, 0]), atol=2e-14)


def test_overlapping_rectangular_composition_is_associative_and_adjoint_consistent():
    rng = np.random.default_rng(534)
    a, b, c, d, e, f = (hb.HilbertSpace(*(hb.Ket() for _ in range(n))) for n in (2, 2, 3, 2, 2, 3))
    arrays = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for shape in ((4, 4), (4, 6), (6, 4))]
    first, second, third = arrays
    G = hb.operator(first, source=a & b, target=b & d)
    F = hb.operator(second, source=b & c, target=b & e)
    J = hb.operator(third, source=d & e, target=e & f)
    # The shared B index is contracted between the first two maps. The last
    # map replaces D while retaining E, with B as a coherent spectator.
    middle = np.einsum("pemc,mdab->pdeabc", second.reshape(2, 2, 2, 3),
                        first.reshape(2, 2, 2, 2)).reshape(8, 12)
    reference = np.kron(np.eye(2), third) @ middle
    x = rng.normal(size=(12, 1)) + 1j * rng.normal(size=(12, 1))
    state = hb.ket(x, space=c & a & b)
    for result in (((J @ F) @ G) @ state, (J @ (F @ G)) @ state, J @ (F @ (G @ state))):
        assert result.space == b & e & f
        assert_allclose(hb.matrix(result), reference @ x, atol=5e-13)
    concrete = hb.identity(b & e & f) @ J @ F @ G @ hb.identity(a & b & c)
    assert_allclose(hb.matrix(concrete), reference, atol=5e-13)
    assert_allclose(hb.matrix(hb.dag(concrete)), reference.conj().T, atol=5e-13)


def test_partial_input_and_output_contractions_are_adjoint_operations():
    a, r, b = (hb.HilbertSpace(*(hb.Ket() for _ in range(n))) for n in (2, 2, 3))
    vector = np.array([[1], [2j]])
    ket = hb.ket(vector, space=r)
    rng = np.random.default_rng(903)
    h = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    q = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    H = hb.operator(h, source=a & r, target=b)
    Q = hb.operator(q, source=a, target=b & r)
    input_contraction = h @ np.kron(np.eye(2), vector)
    output_contraction = np.kron(vector.conj().T, np.eye(3)) @ q
    assert_allclose(hb.matrix(H @ ket), input_contraction)
    assert_allclose(hb.matrix(hb.dag(ket) @ hb.dag(H)), input_contraction.conj().T)
    assert_allclose(hb.matrix(hb.dag(ket) @ Q), output_contraction)
    assert_allclose(hb.matrix(hb.dag(Q) @ ket), output_contraction.conj().T)
    # H consumes R; inserting R afterward is valid even though it occurred
    # in H's input. Contracting that inserted vector recovers its norm weight.
    assert_allclose(hb.matrix(ket @ H), np.kron(vector, np.eye(3)) @ h)
    assert_allclose(hb.matrix(hb.dag(ket) @ (ket @ H)), 5 * h)
    assert_allclose(hb.matrix((hb.dag(ket) @ ket) @ H), 5 * h)


def test_coordinate_map_layout_order_is_separate_from_equal_physical_space():
    a, b, c = (hb.HilbertSpace(*(hb.Ket() for _ in range(n))) for n in (1, 2, 1))
    source = hb.OperatorSpace(a | b | c, blocks=(a | c, b))
    target = hb.OperatorSpace(c | b | a, blocks=(b, c | a))
    # Both layouts contain the same operator coordinates in different orders.
    # Their shared physical space must not make their resident vectors equal.
    source_positions = np.array([0, 3, 12, 15, 5, 6, 9, 10])
    target_positions = np.array([5, 6, 9, 10, 0, 3, 12, 15])
    permutation = np.eye(8)[[4, 5, 6, 7, 0, 1, 2, 3]]
    rng = np.random.default_rng(934)
    m, n = (rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)) for _ in range(2))
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    E = hb.operator_map(m, source=source, target=target)
    F = hb.operator_map(n, source=source, target=target)
    flat = np.zeros(16, dtype=complex)
    flat[source_positions] = v
    X = hb.operator(flat.reshape(4, 4, order="F"), source=source.space)
    expected = np.zeros(16, dtype=complex)
    expected[target_positions] = m @ v
    assert_allclose(hb.matrix(E @ X), expected.reshape(4, 4, order="F"), atol=5e-13)
    assert_allclose(hb.matrix(E), m)
    assert_allclose(hb.matrix(E, layout=target), m @ permutation)
    assert_allclose(hb.matrix(E), m)
    assert_allclose(hb.matrix(F @ E), n @ permutation @ m, atol=5e-13)


@pytest.mark.parametrize("invalid,error", [
    (True, TypeError), (False, TypeError), (None, TypeError),
    (np.bool_(True), TypeError), (float("inf"), ValueError), (complex(1, float("nan")), ValueError),
])
def test_public_kraus_and_instrument_reject_invalid_single_and_grouped_terms(invalid, error):
    for value in (invalid, [invalid]):
        with pytest.raises(error):
            hb.kraus_map(value)
        with pytest.raises(error):
            hb.Instrument({"outcome": value})
    mapping = hb.identity_map()
    with pytest.raises(error):
        hb.apply(mapping, invalid)
    with pytest.raises(error):
        hb.solve(mapping, invalid)
