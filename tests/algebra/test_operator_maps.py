import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from hilbera import operator_map, solve
from hilbera.algebra.linear import Ket, Operator, SpaceError, dag
from hilbera.algebra.spaces import HilbertSpace, identity
from hilbera.algebra.states import density
from hilbera.maps import OperatorSpace, identity_map, instrument_map, kraus_map
from hilbera.measurement.instrument import Instrument
from hilbera.numerics.coordinates import matrix, operator
from hilbera.numerics.states import trace


def test_full_layout_column_stacks_without_state_validation():
    a, b = Ket(), Ket()
    space = HilbertSpace(a, b)
    layout = OperatorSpace(space)
    assert layout.space is space
    assert layout.dim == 4
    assert_array_equal(layout.indices, [0, 1, 2, 3])
    entries = [[2, 3j], [4, 5]]
    op = operator(entries, source=space, target=space)
    assert_array_equal(layout.encode(op), [2, 4, 3j, 5])
    decoded = layout.decode(layout.encode(op))
    assert type(decoded) is Operator
    assert decoded.source is decoded.target is space
    assert_array_equal(matrix(decoded), entries)
    assert trace(identity_map(layout) @ density(2 * a)) == 4


def test_block_layout_preserves_declared_sum_and_tensor_blocks():
    a, b, c, d = (HilbertSpace(Ket()) for _ in range(4))
    grouped_sum, tensor = a | b, c & d
    space = grouped_sum | tensor
    layout = OperatorSpace(space, blocks=(grouped_sum, tensor))
    assert layout.space is space
    assert layout.blocks[0] is grouped_sum and layout.blocks[1] is tensor
    assert layout.dim == 5
    assert_array_equal(layout.indices, [0, 1, 3, 4, 8])
    with pytest.raises(ValueError):
        layout.indices.setflags(write=True)

    entries = [[2, -1j, 0], [1j, 3, 0], [0, 0, 4]]
    op = operator(entries, source=space, target=space)
    assert_array_equal(layout.encode(op), [2, 1j, -1j, 3, 4])
    decoded = layout.decode(layout.encode(op))
    assert decoded.source is decoded.target is space
    assert trace(decoded) == 9
    assert_array_equal(matrix(decoded), entries)

    split = OperatorSpace(space, blocks=(a, b, tensor))
    assert_array_equal(split.indices, [0, 4, 8])
    with pytest.raises(ValueError, match="off-block"):
        split.encode(op)
    with pytest.raises(ValueError, match="off-block"):
        identity_map(split) @ op
    assert_array_equal(matrix(split.decode(split.encode(op, check=False))), np.diag([2, 3, 4]))


def test_layout_requires_exact_partition_but_has_its_own_coordinate_order():
    a, b, c, other = (HilbertSpace(Ket()) for _ in range(4))
    space = (a | b) | c
    for blocks in ((a, b), (a, other, c), (a, a, b, c)):
        with pytest.raises(SpaceError):
            OperatorSpace(space, blocks=blocks)
    for blocks in ((b, a, c), (a, b | c), (space,), (a | c, b)):
        layout = OperatorSpace(space, blocks=blocks)
        assert_allclose(matrix(layout.decode(layout.encode(identity(space)))), np.eye(3))
    reverse = OperatorSpace(space, blocks=(c, b, a))
    assert_array_equal(reverse.indices, [8, 4, 0])
    with pytest.raises(SpaceError):
        OperatorSpace(a & b, blocks=(a, b))
    with pytest.raises(TypeError):
        OperatorSpace(space, blocks=(1, 1, 1))


def test_encode_and_decode_validate_input_even_when_projection_is_explicit():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    layout = OperatorSpace(space, blocks=(a, b))
    with pytest.raises(TypeError, match="Operator"):
        layout.encode(a.basis[0])
    assert_array_equal(layout.encode(identity(b | a), check=False), [1, 1])
    with pytest.raises(SpaceError, match="space"):
        layout.encode(space.inclusion(a), check=False)
    with pytest.raises(ValueError, match="shape"):
        layout.decode([[1], [2]])
    with pytest.raises(ValueError, match="finite"):
        layout.decode([1, np.nan])
    with pytest.raises(TypeError, match="numeric"):
        layout.decode(["1", "2"])


def test_map_orientation_composition_arithmetic_and_immutable_coefficients():
    a, b, c = (HilbertSpace(Ket()) for _ in range(3))
    s, t, u = OperatorSpace(a | b), OperatorSpace(b | c, blocks=(b, c)), OperatorSpace(c)
    coeffs = np.array([[1, 2j, 0, 3], [0, 0, -1, 2]])
    f = operator_map(coeffs, source=s, target=t)
    g = operator_map([[2, -1]], source=OperatorSpace(t.space, blocks=t.blocks), target=u)
    coeffs[:] = 0
    materialized = matrix(f)
    materialized[:] = 17
    assert_array_equal(matrix(f), [[1, 2j, 0, 3], [0, 0, -1, 2]])

    x = s.decode([2, 3, 5, 7])
    assert_array_equal(matrix(f @ x), np.diag([23 + 6j, 9]))
    composed = g @ f
    assert composed.source_layout is s and composed.target_layout is u
    assert trace(composed @ x) == trace(g @ (f @ x)) == 37 + 12j
    assert trace((g @ identity_map(t) @ f) @ x) == 37 + 12j
    assert trace((composed + composed) @ x) == 74 + 24j
    assert trace((composed - composed) @ x) == 0


def test_materialization_reuses_shared_operands_without_persistent_cache(monkeypatch):
    from hilbera import coherent, evolution_map
    from hilbera.numerics import map_execution
    from hilbera.backends.structured_density import DensityFlow

    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    step = evolution_map(coherent(e @ dag(e)), .3, space=space)
    original = DensityFlow.matrix
    calls = []

    def count(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    disabled = map_execution.ByteLRU(0, 0)
    monkeypatch.setattr(map_execution, "_matrix_cache", lambda exe: disabled)
    monkeypatch.setattr(DensityFlow, "matrix", count)
    phase = np.exp(-.3j)
    expected = np.diag([2, phase**2 + phase, phase.conjugate()**2 + phase.conjugate(), 2])
    assert_allclose(matrix(step @ step + step), expected)
    assert len(calls) == 1


def test_cached_subtree_releases_an_oversize_operand_at_last_use(monkeypatch):
    import gc
    from weakref import ref
    from hilbera.numerics import map_execution

    small = OperatorSpace(HilbertSpace(Ket()))
    wide = OperatorSpace(HilbertSpace(Ket(), Ket()))
    column = operator_map([[1], [2], [3], [4]], source=small, target=wide)
    left = operator_map([[1, 0, 0, 0]], source=wide, target=small)
    right = operator_map([[0, 1, 0, 0]], source=wide, target=small)

    # The pool retains two scalar results. The shared four-entry input
    # column is too large. Only one branch needs its value on the next call.
    pool = map_execution.ByteLRU(32, 2)
    monkeypatch.setattr(map_execution, "_matrix_cache", lambda exe: pool)
    cached = right @ column
    assert_array_equal(matrix(cached), [[2]])
    refs = []
    put = pool.put

    def record(plan, value, nbytes):
        if plan.bound.kind == "coordinates" and plan.bound.target == wide:
            refs.append(ref(value))
        return put(plan, value, nbytes)

    monkeypatch.setattr(pool, "put", record)
    enabled = gc.isenabled()
    gc.disable()
    try:
        assert_array_equal(matrix(left @ column + cached), [[3]])
        assert len(refs) == 1 and refs[0]() is None
    finally:
        if enabled:
            gc.enable()


def test_map_compatibility_is_not_inferred_from_coordinate_dimension():
    a, b, c = (HilbertSpace(Ket()) for _ in range(3))
    space = a | b
    full, block = OperatorSpace(space), OperatorSpace(space, blocks=(a, b))
    other = OperatorSpace(a | c, blocks=(a, c))
    f, g = identity_map(block), identity_map(other)
    with pytest.raises(SpaceError, match="intermediate"):
        f @ g
    with pytest.raises(SpaceError, match="intermediate"):
        f @ identity_map(full)
    with pytest.raises(SpaceError, match="addition"):
        f + g
    with pytest.raises(SpaceError, match="subtraction"):
        f - g
    with pytest.raises(TypeError, match="Space"):
        operator_map(np.eye(2), source=object(), target=block)
    with pytest.raises(ValueError, match="shape"):
        operator_map(np.zeros((2, 4)), source=block, target=full)
    with pytest.raises(ValueError, match="finite"):
        operator_map([[1, np.inf], [0, 1]], source=block)


def test_solve_uses_target_rhs_and_returns_an_unnormalized_source_operator():
    a, b, c = (HilbertSpace(Ket()) for _ in range(3))
    source = OperatorSpace(a | b, blocks=(a, b))
    target = OperatorSpace(b | c, blocks=(b, c))
    f = operator_map([[2, 1j], [0, 3]], source=source, target=target)
    rhs = target.decode([4 - 3j, -9])
    result = solve(f, rhs)
    assert result.source is result.target is source.space
    assert_allclose(source.encode(result), [2, -3])
    assert_allclose(matrix(f @ result), matrix(rhs))
    with pytest.raises(SpaceError, match="space"):
        solve(f, source.decode([4, -9]))
    with pytest.raises(ValueError, match="off-block"):
        solve(f, operator([[1, 1], [0, 1]], source=target.space, target=target.space))
    with pytest.raises(RuntimeError, match="singular"):
        solve(operator_map(np.zeros((2, 2)), source=source, target=target), rhs)
    with pytest.raises(ValueError, match="square"):
        solve(operator_map([[1, 0]], source=source, target=OperatorSpace(c)), identity(c))


def test_rectangular_complex_kraus_map_matches_operator_algebra():
    a, b = HilbertSpace(Ket(), Ket()), HilbertSpace(Ket(), Ket(), Ket())
    k = operator([[1, 2j], [0.5j, -1], [3, 1]], source=a, target=b)
    l = operator([[0, 1], [1j, 0], [0, 0]], source=a, target=b)
    x = operator([[2, 3j], [1, -4]], source=a, target=a)
    compiled = kraus_map([k, l])
    assert compiled.source_layout == OperatorSpace(a)
    assert compiled.target_layout == OperatorSpace(b)
    assert_allclose(matrix(compiled @ x), matrix(k @ x @ dag(k) + l @ x @ dag(l)))


def test_kraus_invariance_is_checked_on_the_sum_and_all_source_coordinates(monkeypatch):
    from hilbera.numerics import map_execution

    def no_superoperator(*args, **kwargs):
        pytest.fail("checking Kraus block invariance built a Kronecker superoperator")

    monkeypatch.setattr(map_execution, "coordinates", no_superoperator)
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    layout = OperatorSpace(space, blocks=(a, b))
    k = operator([[1, 1], [1, -1]], source=space, target=space)
    l = operator([[1, 1], [-1, 1]], source=space, target=space)
    invalid = kraus_map([k], source=layout, target=layout)
    assert invalid.source_layout is invalid.target_layout is layout
    with pytest.raises(ValueError, match="off-block"):
        invalid @ layout.decode([2, 3])
    with pytest.raises(ValueError, match="off-block"):
        kraus_map([identity(space)], target=layout) @ layout.decode([2, 3])
    assert kraus_map([k], source=OperatorSpace(b | a)).source_layout.space == space
    assert kraus_map([k], target=OperatorSpace(b | a)).target_layout.space == space
    assert kraus_map([k, identity(b | a)]).source_layout.space == space
    foreign = HilbertSpace(Ket(), Ket())
    with pytest.raises(SpaceError):
        _ = kraus_map([k], source=foreign).source_layout
    with pytest.raises(SpaceError):
        _ = kraus_map([k], target=foreign).target_layout
    with pytest.raises(ValueError, match="at least one"):
        kraus_map([])

    x = layout.decode([2, 3])
    result = kraus_map([k, l], source=layout, target=layout) @ x
    assert_array_equal(matrix(result), np.diag([10, 10]))
    assert_array_equal(matrix(kraus_map([k], source=layout) @ x), [[5, -1], [-1, 5]])


def test_kraus_moves_entire_blocks_and_keeps_coherences_within_them():
    a, b = HilbertSpace(Ket(), Ket()), HilbertSpace(Ket())
    source = OperatorSpace(a | b, blocks=(a, b))
    target = OperatorSpace(b | a, blocks=(b, a))
    k = operator(np.diag([1, 1j, 2]), source=source.space, target=target.space)
    x = source.decode([2, 1 + 2j, 1 - 2j, 3, 5])
    result = kraus_map([k], source=source, target=target) @ x
    assert result.source is result.target is target.space
    assert_array_equal(target.encode(result), [20, 2, -2 + 1j, -2 - 1j, 3])


def test_instrument_map_keeps_each_outcomes_weight_without_conditioning():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    layout = OperatorSpace(space, blocks=(a, b))
    normal = operator(np.diag([0.5, 1]), source=space, target=space)
    lost = operator(np.diag([np.sqrt(0.75), 0]), source=space, target=space)
    instrument = Instrument({"kept": [normal], "lost": [lost]})
    x = layout.decode([8, 3])
    kept = instrument_map(instrument, "kept", source=layout, target=layout)
    miss = instrument_map(instrument, "lost", source=layout, target=layout)
    assert trace(kept @ x) == 5
    assert trace(miss @ x) == pytest.approx(6)
    assert_allclose(matrix((kept + miss) @ x), matrix(x))
    with pytest.raises(KeyError):
        instrument_map(instrument, "unknown")


def test_explicit_map_retention_is_bounded_per_runtime(monkeypatch):
    from hilbera import coherent, evolution_map
    from hilbera.backends.structured_density import DensityFlow
    from hilbera.numerics import map_execution

    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    drive = coherent(e @ dag(e))
    a, b = (evolution_map(drive, duration, space=space) for duration in (0.2, 0.7))
    pools = {}
    calls = []

    def pool(exe):
        if exe not in pools:
            pools[exe] = map_execution.ByteLRU(256, 10)
        return pools[exe]

    original = DensityFlow.matrix

    def count(self, *args, **kwargs):
        calls.append(self.kernel.exe.precision)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(map_execution, "_matrix_cache", pool)
    monkeypatch.setattr(DensityFlow, "matrix", count)
    matrix(a, precision="fp64")
    matrix(b, precision="fp32")
    matrix(a, precision="fp64")
    matrix(b, precision="fp64")
    matrix(a, precision="fp64")
    matrix(b, precision="fp32")
    assert calls == ["fp64", "fp32", "fp64", "fp64"]
    assert sorted(p.bytes for p in pools.values()) == [128, 256]


def test_solve_only_caches_lu_and_uses_an_existing_matrix(monkeypatch):
    from hilbera._core import Runtime
    from hilbera.numerics import map_execution

    layout = OperatorSpace(HilbertSpace(Ket(), Ket()))
    a, b = (operator_map(np.eye(4) * k, source=layout) for k in (2, 3))
    rhs = layout.decode([5, 0, 0, 2])
    pool = map_execution.ByteLRU(1024, 8)
    monkeypatch.setattr(map_execution, "_matrix_cache", lambda exe: pool)
    calls = []
    factor = Runtime.factor

    def record(runtime, value):
        calls.append(value)
        return factor(runtime, value)

    monkeypatch.setattr(Runtime, "factor", record)
    for _ in range(2):
        assert_allclose(matrix(solve(a, rhs)), np.diag([2.5, 1]))
    assert len(calls) == 1 and pool.bytes == 0
    matrix(b)
    assert_allclose(matrix(solve(b, rhs)), np.diag([5/3, 2/3]))
    assert len(calls) == 2 and calls[-1] is next(iter(pool.entries.values()))[0]


def test_discarded_map_releases_bindings_matrices_and_lu(monkeypatch):
    import gc
    import pickle
    from weakref import ref
    from hilbera.numerics import map_execution

    layout = OperatorSpace(HilbertSpace(Ket(), Ket()))
    matrices = map_execution.ByteLRU(1024, 8, weak_keys=True)
    factors = map_execution.ByteLRU(1024, 8, weak_keys=True)
    monkeypatch.setattr(map_execution, "_matrix_cache", lambda exe: matrices)
    monkeypatch.setattr(map_execution, "_factor_cache", lambda exe: factors)

    def evaluate():
        expression = operator_map(np.eye(4) * 3, source=layout)
        assert_allclose(matrix(expression), np.eye(4) * 3)
        solve(expression, layout.decode([1, 0, 0, 1]))
        assert matrices.bytes == 256 and factors.bytes > 256
        # An already bound and evaluated map serializes its mathematics.
        restored = pickle.loads(pickle.dumps(expression))
        assert_allclose(matrix(restored), np.eye(4) * 3)
        return ref(expression._bind(layout))

    enabled = gc.isenabled()
    gc.disable()
    try:
        binding = evaluate()
        assert binding() is None
        assert matrices.bytes == factors.bytes == 0
    finally:
        if enabled:
            gc.enable()
