import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    HilbertSpace, Ket, OperatorSpace, SpaceError, apply, dag, identity, identity_map,
    kraus_map, matrix, on, operator, operator_map, solve,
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


def test_full_and_block_endpoints_of_coordinate_import_are_distinct():
    a = HilbertSpace(Ket(), Ket())
    b = HilbertSpace(Ket())
    joint = a | b
    block = OperatorSpace(joint, blocks=(a, b))
    coefficients = np.arange(45).reshape(9, 5)
    change = operator_map(coefficients, source=block, target=joint)
    assert change.source_layout is block
    assert change.target_layout == OperatorSpace(joint)
    x = np.array([2, 3j, -4, 5, 1])
    assert_allclose(matrix(change @ block.decode(x)).ravel(order="F"), coefficients @ x)
    with pytest.raises(ValueError, match="shape"):
        operator_map(coefficients, source=joint, target=joint)
    with pytest.raises(SpaceError):
        matrix(change, layout=OperatorSpace(joint))
    with pytest.raises(TypeError):
        matrix(change, time=None)


def test_target_selects_destructive_occurrence_and_preserves_weight():
    first, second = Ket(), Ket()
    a = HilbertSpace(first, second)
    b = HilbertSpace(Ket())
    joint = (a & b) & a
    read = kraus_map(dag(first))
    x = np.arange(16).reshape(4, 4) + 1j * np.eye(4)
    value = operator(x, source=joint)
    with pytest.raises(SpaceError, match="ambiguous"):
        read @ value
    assert_allclose(matrix(on(read, joint, target=b & a) @ value), x[:2, :2])
    assert_allclose(matrix(on(read, joint, target=a & b) @ value), x[::2, ::2])

    # Scaling, addition and composition with an identity preserve both endpoint choices.
    expression = (2 * identity_map()) @ (3 * read - read)
    assert_allclose(matrix(on(expression, joint, target=b & a) @ value), 4 * x[:2, :2])
    assert_allclose(matrix(on(expression, joint, target=a & b) @ value), 4 * x[::2, ::2])
    assert_allclose(matrix(read @ (2 * identity_map()), space=b & a),
                    2 * matrix(read, space=b & a))


def test_fixed_map_acts_on_both_sides_of_each_spectator_coherence():
    a, b = (HilbertSpace(Ket(), Ket()) for _ in range(2))
    # Transposition is linear and not completely positive.
    transpose = operator_map(np.eye(4)[[0, 2, 1, 3]], source=a)
    joint = a & b
    x = np.arange(16).reshape(4, 4) + 2j * np.eye(4)
    expected = x.reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4)
    assert_allclose(matrix(on(transpose, joint, target=joint) @ operator(x, source=joint)), expected)
    assert_allclose(matrix(transpose @ (2 * identity_map() - identity_map())), matrix(transpose))
    assert_allclose(matrix(identity_map(a)), np.eye(4))
    assert_allclose(matrix(kraus_map(identity(a))), np.eye(4))


def test_serialized_layout_derives_readonly_indices_and_requires_explicit_projection():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    layout = OperatorSpace(a | b, blocks=(a, b))
    assert not layout.indices.flags.writeable
    restored = pickle.loads(pickle.dumps(layout))
    assert_allclose(restored.indices, [0, 3])
    assert not restored.indices.flags.writeable
    with pytest.raises(TypeError, match="check"):
        restored.encode(identity(restored.space), check=0)


def test_map_export_rejects_overflow_and_unused_coordinate_parameters():
    space = HilbertSpace(Ket())
    huge = operator_map([[1e308]], source=space)
    with pytest.raises(ValueError, match="non-finite"):
        matrix(huge * 1e308)
    mapping = identity_map(space)
    for invalid in ("time", "source_basis", "target_basis"):
        with pytest.raises(TypeError):
            matrix(mapping, **{invalid: None})
    with pytest.raises(TypeError):
        on(mapping, space, target=None)
    for invalid in (None, 1, "native"):
        with pytest.raises(TypeError):
            on(mapping, invalid)
