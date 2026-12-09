"""Exact resident coordinates across ordinary public mathematical operations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb
from hilbera.numerics.resident import CoordinateData, resident_data
from hilbera.numerics.lowering import execution_for


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-12), ("fp32", 3e-6)])
def test_map_chain_kraus_trace_and_transfer_do_not_materialize(monkeypatch, precision, tolerance):
    matter, field = _space(6), _space(3)
    a, b = matter.basis[:2]
    x = field.basis[1]
    h = .7 * (a @ hb.dag(b) + b @ hb.dag(a))
    wait = hb.evolution_map(hb.coherent(h), .3, space=matter & field)
    # A declared joint coordinate input exercises the coordinate representation;
    # a written tensor input is deliberately handled by the product executor.
    initial = hb.operator(.23 * hb.matrix(hb.density(a & x)), source=matter & field)
    first = hb.apply(wait, initial, precision=precision)
    assert isinstance(first._expression.args[1], CoordinateData)
    assert first._expression.args[1].size == 4

    def forbidden(*args):
        raise AssertionError("this operation must keep the proved coordinate storage")

    with monkeypatch.context() as patch:
        patch.setattr(CoordinateData, "materialize", forbidden)
        second = wait @ first
        selected = hb.kraus_map(hb.identity(matter) @ hb.dag(x)) @ second
        assert selected.source == selected.target == matter
        assert hb.trace(selected).real == pytest.approx(.23, abs=tolerance)
        traced = hb.partial_trace(second, over=field)
        moved = hb.transfer(traced, precision="fp64" if precision == "fp32" else "fp32")
        assert isinstance(moved._expression.args[1], CoordinateData)
        assert moved._expression.args[1].size == 4
    u = expm(-.6j * hb.matrix(h))
    expected = .23 * np.outer(u[:, 0], u[:, 0].conj())
    assert_allclose(hb.matrix(selected), expected, atol=tolerance)
    assert_allclose(hb.matrix(traced), expected, atol=tolerance)


def test_compact_complex_algebra_keeps_one_sided_coherences():
    system = _space(7)
    a, b, c, d = system.basis[:4]
    h = a @ hb.dag(b) + b @ hb.dag(a)
    value = hb.evolution_map(hb.coherent(h), .23) @ ((2-3j) * (a @ hb.dag(c)))
    assert value._expression.args[1].size == 2
    expression = (1+.2j)*value + hb.dag(value)
    exe = execution_for(expression._expression)
    compact = resident_data(expression._expression, exe)
    assert isinstance(compact, CoordinateData)
    assert compact.size == 4
    expected = (1+.2j)*hb.matrix(value) + hb.matrix(value).conj().T
    assert_allclose(hb.matrix(expression), expected, atol=2e-13)
    result = hb.kraus_map(b@hb.dag(a) + 1j*d@hb.dag(c)) @ value
    k = hb.matrix(b@hb.dag(a) + 1j*d@hb.dag(c))
    assert_allclose(hb.matrix(result), k@hb.matrix(value)@k.conj().T, atol=2e-13)
    assert result._expression.args[1].size == 1


def test_explicit_map_matrix_and_solve_keep_the_complete_domain():
    system = _space(4)
    a, b, c, d = system.basis
    model = hb.coherent(a@hb.dag(b) + b@hb.dag(a)) + hb.dissipator(d@hb.dag(c))
    mapping = hb.evolution_map(model, .2, space=system)
    compact = mapping @ hb.density(a)
    assert compact._expression.args[1].size == 4
    complete = hb.matrix(mapping)
    assert complete.shape == (16, 16)
    arbitrary = (2+1j)*(a@hb.dag(c)) - .7j*(d@hb.dag(b))
    solved = hb.solve(mapping, mapping @ arbitrary)
    assert_allclose(hb.matrix(solved), hb.matrix(arbitrary), atol=3e-13)


def test_compact_ket_outer_product_and_reordered_partial_trace(monkeypatch):
    field, matter = _space(3), _space(5)
    psi = (matter.basis[0]&field.basis[1]) + 1j*(matter.basis[3]&field.basis[1])
    pure = hb.evolve(psi/np.sqrt(2), hb.coherent(hb.zero(psi.space)), 0)
    assert isinstance(pure._expression.args[1], CoordinateData)
    with monkeypatch.context() as patch:
        patch.setattr(CoordinateData, "materialize", lambda *args: (_ for _ in ()).throw(AssertionError("expanded")))
        reduced = hb.partial_trace(pure, over=field)
        assert hb.trace(reduced) == pytest.approx(1)
    vector = np.array([1, 0, 0, 1j, 0])/np.sqrt(2)
    assert_allclose(hb.matrix(reduced), np.outer(vector, vector.conj()), atol=2e-15)


@pytest.mark.parametrize("pure", [False, True])
def test_local_measurement_preserves_compact_storage_and_rng(monkeypatch, pure):
    matter, field = _space(7), _space(3)
    a, b = matter.basis[:2]
    zero, one, two = field.basis
    initial = (a&zero) + 1j*(b&one)
    initial = hb.ket(hb.matrix(initial).ravel()/np.sqrt(2), space=matter&field)
    state = hb.evolve(initial if pure else hb.density(initial), hb.coherent(hb.zero(initial.space)), 0)
    instrument = hb.Instrument({0: hb.dag(zero), 1: hb.dag(one), 2: hb.dag(two)})
    draws = []

    class Fixed:
        def random(self):
            draws.append(.75)
            return .75

    with monkeypatch.context() as patch:
        patch.setattr(CoordinateData, "materialize", lambda *a: (_ for _ in ()).throw(AssertionError("expanded")))
        outcomes = hb.measurement_outcomes(state, instrument)
        label, selected = hb.measure(state, instrument, rng=Fixed())
    assert [branch.probability for branch in outcomes] == pytest.approx([.5, .5, 0])
    assert label == 1 and draws == [.75]
    assert isinstance(selected._expression.args[1], CoordinateData)
    expected = 1j*hb.matrix(b) if pure else hb.matrix(hb.density(b))
    assert_allclose(hb.matrix(selected), expected, atol=2e-15)
