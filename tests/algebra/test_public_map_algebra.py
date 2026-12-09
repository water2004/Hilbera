import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    HilbertSpace, Ket, SpaceError, apply, dag, identity, identity_map,
    kraus_map, matrix, operator, operator_map, solve,
)


@pytest.mark.parametrize("precision,dtype", [("fp32", np.complex64), ("fp64", np.complex128)])
def test_map_scalars_preserve_arbitrary_operators_and_stage_precision(precision, dtype, monkeypatch):
    from hilbera.numerics import map_execution

    space = HilbertSpace(Ket(), Ket())
    k = np.array([[1, 0.5j], [-2, 1]])
    stage = kraus_map(operator(k, source=space), precision=precision)
    coefficient = 0.5 - 0.25j
    result = -(coefficient * stage) / 2
    x = np.array([[1, -3], [2j, -5]])
    expected = -coefficient / 2 * (k @ x @ k.conj().T)
    value = operator(x, source=space)

    with monkeypatch.context() as guard:
        def no_matrix(*args):
            pytest.fail("scalar multiplication materialized a superoperator")
        guard.setattr(map_execution, "coordinates", no_matrix)
        actual = matrix(result @ value)
        assert actual.dtype == dtype
        assert_allclose(actual, expected)
        promoted = matrix(apply(result, value, precision="fp64"))
        assert promoted.dtype == np.complex128
        assert_allclose(promoted, expected)

    entries = matrix(result)
    assert entries.dtype == dtype
    assert_allclose(entries, -coefficient / 2 * np.kron(k.conj(), k))
    assert_allclose(matrix(solve(result, operator(expected, source=space))), x, atol=1e-5)
    for invalid in (True, np.inf, np.nan):
        with pytest.raises((TypeError, ValueError)):
            stage * invalid
    with pytest.raises(ZeroDivisionError):
        stage / 0


def test_coordinate_import_requires_the_full_declared_operator_domain():
    a = HilbertSpace(Ket(), Ket())
    b = HilbertSpace(Ket())
    joint = a | b
    # A former 9-by-5 restricted-domain matrix is not silently zero-extended.
    restricted = np.arange(45).reshape(9, 5)
    with pytest.raises(ValueError, match="shape"):
        operator_map(restricted, source=joint, target=joint)
    coefficients = np.arange(81).reshape(9, 9)
    change = operator_map(coefficients, source=joint)
    assert change.source == change.target == joint
    x = np.arange(9).reshape(3, 3) + 2j * np.eye(3)
    assert_allclose(matrix(change @ operator(x, source=joint)).ravel(order="F"), coefficients @ x.ravel(order="F"))
    for options in ({"layout": None}, {"time": None}):
        with pytest.raises(TypeError):
            matrix(change, **options)


def test_physical_identity_selects_destructive_factor_and_preserves_weight():
    a, b, c = (HilbertSpace(*(Ket() for _ in range(n))) for n in (2, 1, 2))
    joint = (a & b) & c
    left_read = kraus_map(dag(a.basis[0]))
    right_read = kraus_map(dag(c.basis[0]))
    x = np.arange(16).reshape(4, 4) + 1j * np.eye(4)
    value = operator(x, source=joint)
    assert_allclose(matrix(left_read @ value), x[:2, :2])
    assert_allclose(matrix(right_read @ value), x[::2, ::2])
    for read, expected in ((left_read, x[:2, :2]), (right_read, x[::2, ::2])):
        expression = (2 * identity_map()) @ (3 * read - read)
        assert_allclose(matrix(expression @ value), 4 * expected)
    assert_allclose(matrix(left_read @ (2 * identity_map()), space=a & b),
                    2 * matrix(left_read, space=a & b))


def test_fixed_map_acts_on_both_sides_of_each_spectator_coherence():
    a, b = (HilbertSpace(Ket(), Ket()) for _ in range(2))
    # Transposition is linear and not completely positive.
    transpose = operator_map(np.eye(4)[[0, 2, 1, 3]], source=a)
    joint = a & b
    x = np.arange(16).reshape(4, 4) + 2j * np.eye(4)
    expected = x.reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4)
    assert_allclose(matrix(transpose @ operator(x, source=joint)), expected)
    assert_allclose(matrix(transpose @ (2 * identity_map() - identity_map())), matrix(transpose))
    assert_allclose(matrix(identity_map(a)), np.eye(4))
    assert_allclose(matrix(kraus_map(identity(a))), np.eye(4))


def test_serialized_map_keeps_full_endpoints_after_a_sparse_input():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    change = operator_map(np.diag([1, 2j, 3, 4]), source=space)
    first = operator(np.diag([1, 0]), source=space)
    assert_allclose(matrix(change @ first), matrix(first))
    restored = pickle.loads(pickle.dumps(change))
    assert restored.source == restored.target == space
    x = operator([[2, 3j], [4, 5]], source=space)
    assert_allclose(matrix(restored @ x), [[2, 9j], [8j, 20]])
    assert_allclose(matrix(restored), np.diag([1, 2j, 3, 4]))


def test_map_export_rejects_overflow_and_unused_coordinate_parameters():
    space = HilbertSpace(Ket())
    huge = operator_map([[1e308]], source=space)
    with pytest.raises(ValueError, match="non-finite"):
        matrix(huge * 1e308)
    mapping = identity_map(space)
    for invalid in ("time", "source_basis", "target_basis", "layout"):
        with pytest.raises(TypeError):
            matrix(mapping, **{invalid: None})
    for invalid in (1, "native"):
        with pytest.raises(TypeError):
            identity_map(invalid)
