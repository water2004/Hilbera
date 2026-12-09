import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from hilbera import operator_map, solve
from hilbera.algebra.linear import Ket, Operator, SpaceError, dag
from hilbera.algebra.spaces import HilbertSpace, identity
from hilbera.algebra.states import density
from hilbera.maps import identity_map, instrument_map, kraus_map
from hilbera.measurement.instrument import Instrument
from hilbera.numerics.coordinates import matrix, operator
from hilbera.numerics.states import trace


def test_full_operator_domain_column_stacks_without_state_validation():
    a, b = Ket(), Ket()
    space = HilbertSpace(a, b)
    entries = np.array([[2, 3j], [4, 5]])
    op = operator(entries, source=space)
    transform = operator_map(np.diag([1, 2, 3, 4]), source=space)
    assert transform.source is transform.target is space
    assert_array_equal(matrix(transform @ op), [[2, 9j], [8, 20]])
    assert trace(identity_map(space) @ density(2 * a)) == 4
    assert not hasattr(transform, "source_layout")
    assert not hasattr(transform, "target_layout")


def test_block_projection_is_an_explicit_kraus_operation():
    a, b, c, d = (HilbertSpace(Ket()) for _ in range(4))
    grouped_sum, tensor = a | b, c & d
    space = grouped_sum | tensor
    entries = np.array([[2, -1j, 7], [1j, 3, 8j], [9, 6, 4]])
    op = operator(entries, source=space)
    projectors = [space.inclusion(part) @ dag(space.inclusion(part)) for part in (grouped_sum, tensor)]
    projection = kraus_map(projectors)
    expected = entries.copy()
    expected[:2, 2] = expected[2, :2] = 0
    assert_array_equal(matrix(projection @ op), expected)
    assert_array_equal(matrix(identity_map(space) @ op), entries)
    assert projection.source == projection.target == space
    assert matrix(projection).shape == (9, 9)
    # A projected equation remains singular on the full mathematical domain.
    # A diagonal rhs cannot turn it into a restricted-domain solve.
    with pytest.raises(RuntimeError, match="singular"):
        solve(projection, operator(np.eye(3), source=space))


def test_internal_coordinates_are_rejected_as_public_map_endpoints():
    from hilbera.numerics.density_coordinates import DensityCoordinates

    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    coordinates = DensityCoordinates(space)
    instrument = Instrument({"keep": identity(space)})
    constructors = (
        lambda: operator_map(np.eye(4), source=coordinates),
        lambda: operator_map(np.eye(4), source=space, target=coordinates),
        lambda: identity_map(coordinates),
        lambda: kraus_map(identity(space), source=coordinates),
        lambda: kraus_map(identity(space), target=coordinates),
        lambda: instrument_map(instrument, "keep", source=coordinates),
        lambda: instrument_map(instrument, "keep", target=coordinates),
    )
    for construct in constructors:
        with pytest.raises(TypeError, match="map endpoint"):
            construct()


def test_map_orientation_composition_arithmetic_and_immutable_coefficients():
    a, b, c = (HilbertSpace(Ket()) for _ in range(3))
    s, t, u = a | b, b | c, c
    coeffs = np.array([[1, 2j, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, -1, 2]])
    f = operator_map(coeffs, source=s, target=t)
    g = operator_map([[2, 0, 0, -1]], source=t, target=u)
    coeffs[:] = 0
    materialized = matrix(f)
    materialized[:] = 17
    assert_array_equal(matrix(f), [[1, 2j, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, -1, 2]])

    x = operator([[2, 5], [3, 7]], source=s)
    assert_array_equal(matrix(f @ x), [[23 + 6j, 5], [3, 9]])
    composed = g @ f
    assert composed.source == s and composed.target == u
    assert trace(composed @ x) == trace(g @ (f @ x)) == 37 + 12j
    assert trace((g @ identity_map(t) @ f) @ x) == 37 + 12j
    assert trace((composed + composed) @ x) == 74 + 24j
    assert trace((composed - composed) @ x) == 0


def test_materialization_reuses_shared_operands_without_persistent_cache():
    from hilbera import coherent, evolution_map
    from hilbera.numerics.execution import execution

    context = execution("native", precision="fp64")._native
    context.clear()
    context.map_cache_limits(0, 0)
    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    step = evolution_map(coherent(e @ dag(e)), .3, space=space)
    phase = np.exp(-.3j)
    expected = np.diag([2, phase**2 + phase, phase.conjugate()**2 + phase.conjugate(), 2])
    try:
        assert_allclose(matrix(step @ step + step), expected)
        info = context.map_cache_info
        assert info["materializations"]["evolution"] == 1
        assert info["bytes"] == info["entries"] == 0
    finally:
        context.map_cache_limits(256 * 1024**2, 64)


def test_cached_subtree_releases_an_oversize_operand_at_last_use():
    from hilbera.numerics.execution import execution

    context = execution("native", precision="fp64")._native
    context.clear()
    context.map_cache_limits(32, 2)
    small = HilbertSpace(Ket())
    wide = HilbertSpace(Ket(), Ket())
    column = operator_map([[1], [2], [3], [4]], source=small, target=wide)
    left = operator_map([[1, 0, 0, 0]], source=wide, target=small)
    right = operator_map([[0, 1, 0, 0]], source=wide, target=small)
    cached = right @ column
    try:
        assert_array_equal(matrix(cached), [[2]])
        assert_array_equal(matrix(left @ column + cached), [[3]])
        # The 64-byte shared column cannot remain in a 32-byte Native pool.
        info = context.map_cache_info
        assert info["bytes"] <= 32 and info["entries"] <= 2
        del column, left, right, cached
        assert context.map_cache_info["bytes"] == 0
    finally:
        context.map_cache_limits(256 * 1024**2, 64)


def test_map_compatibility_is_not_inferred_from_coordinate_dimension():
    a, b, c = (HilbertSpace(Ket()) for _ in range(3))
    space, other = a | b, a | c
    f, g = identity_map(space), identity_map(other)
    for mapping in (f @ g, f + g, f - g):
        with pytest.raises(SpaceError):
            mapping @ identity(other)
    with pytest.raises(TypeError, match="Space"):
        operator_map(np.eye(4), source=object(), target=space)
    with pytest.raises(ValueError, match="shape"):
        operator_map(np.zeros((2, 4)), source=space)
    with pytest.raises(ValueError, match="finite"):
        operator_map([[np.inf]], source=a)


def test_solve_uses_target_rhs_and_returns_an_unnormalized_source_operator():
    a, b, c = (HilbertSpace(Ket()) for _ in range(3))
    source, target = a | b, b | c
    coefficients = np.array([[2, 0, 0, 1j], [0, 4, 1, 0], [0, 0, 5, 0], [0, 0, 0, 3]])
    f = operator_map(coefficients, source=source, target=target)
    rhs = operator([[4 - 3j, 0], [0, -9]], source=target)
    result = solve(f, rhs)
    assert result.source == result.target == source
    assert_allclose(matrix(result), np.diag([2, -3]))
    assert_allclose(matrix(f @ result), matrix(rhs))
    with pytest.raises(SpaceError, match="space"):
        solve(f, operator([[4, 0], [0, -9]], source=source))
    with pytest.raises(RuntimeError, match="singular"):
        solve(operator_map(np.zeros((4, 4)), source=source, target=target), rhs)
    with pytest.raises(ValueError, match="square"):
        solve(operator_map([[1, 0, 0, 0]], source=source, target=c), identity(c))
    with pytest.raises(TypeError, match="layout"):
        solve(f, rhs, layout=None)


def test_rectangular_complex_kraus_map_matches_operator_algebra():
    a, b = HilbertSpace(Ket(), Ket()), HilbertSpace(Ket(), Ket(), Ket())
    k = operator([[1, 2j], [0.5j, -1], [3, 1]], source=a, target=b)
    l = operator([[0, 1], [1j, 0], [0, 0]], source=a, target=b)
    x = operator([[2, 3j], [1, -4]], source=a, target=a)
    compiled = kraus_map([k, l])
    assert compiled.source == a
    assert compiled.target == b
    assert_allclose(matrix(compiled @ x), matrix(k @ x @ dag(k) + l @ x @ dag(l)))


def test_kraus_sum_preserves_coherence_without_a_manual_layout(monkeypatch):
    from hilbera.numerics import map_execution

    def no_superoperator(*args, **kwargs):
        pytest.fail("applying Kraus amplitudes built a Kronecker superoperator")

    monkeypatch.setattr(map_execution, "coordinates", no_superoperator)
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    k = operator([[1, 1], [1, -1]], source=space)
    l = operator([[1, 1], [-1, 1]], source=space)
    x = operator(np.diag([2, 3]), source=space)
    assert_array_equal(matrix(kraus_map([k]) @ x), [[5, -1], [-1, 5]])
    assert_array_equal(matrix(kraus_map([k, l]) @ x), np.diag([10, 10]))
    assert_array_equal(matrix(kraus_map(k + l) @ x), np.diag([20, 0]))
    assert kraus_map(k, source=b | a).source == space
    assert kraus_map(k, target=b | a).target == space
    foreign = HilbertSpace(Ket(), Ket())
    with pytest.raises(SpaceError):
        _ = kraus_map(k, source=foreign).source
    with pytest.raises(SpaceError):
        _ = kraus_map(k, target=foreign).target
    with pytest.raises(ValueError, match="at least one"):
        kraus_map([])


def test_kraus_moves_entire_blocks_and_keeps_cross_sector_coherences():
    a, b = HilbertSpace(Ket(), Ket()), HilbertSpace(Ket())
    source, target = a | b, b | a
    k = operator(np.diag([1, 1j, 2]), source=source, target=target)
    entries = np.array([[2, 1 - 2j, .5j], [1 + 2j, 3, 4], [7, 8j, 5]])
    x = operator(entries, source=source)
    result = kraus_map(k, source=source, target=target) @ x
    assert result.source == result.target == target
    diagonal = np.diag([1, 1j, 2])
    assert_array_equal(matrix(result), diagonal @ entries @ diagonal.conj().T)


def test_instrument_map_keeps_each_outcomes_weight_without_conditioning():
    a, b = HilbertSpace(Ket()), HilbertSpace(Ket())
    space = a | b
    normal = operator(np.diag([0.5, 1]), source=space)
    lost = operator(np.diag([np.sqrt(0.75), 0]), source=space)
    instrument = Instrument({"kept": [normal], "lost": [lost]})
    x = operator(np.diag([8, 3]), source=space)
    kept = instrument_map(instrument, "kept", source=space, target=space)
    miss = instrument_map(instrument, "lost", source=space, target=space)
    assert trace(kept @ x) == 5
    assert trace(miss @ x) == pytest.approx(6)
    assert_allclose(matrix((kept + miss) @ x), matrix(x))
    with pytest.raises(KeyError):
        instrument_map(instrument, "unknown")


def test_explicit_map_retention_is_bounded_per_runtime():
    from hilbera import coherent, evolution_map
    from hilbera.numerics.execution import execution

    contexts = {p: execution("native", precision=p)._native for p in ("fp32", "fp64")}
    for context in contexts.values():
        context.clear()
        context.map_cache_limits(256, 10)
    g, e = Ket(), Ket()
    space = HilbertSpace(g, e)
    drive = coherent(e @ dag(e))
    a, b = (evolution_map(drive, duration, space=space) for duration in (.2, .7))
    try:
        for mapping, precision in ((a,"fp64"),(b,"fp32"),(a,"fp64"),(b,"fp64"),(a,"fp64"),(b,"fp32")):
            matrix(mapping, precision=precision)
        assert contexts["fp64"].map_cache_info["materializations"]["evolution"] == 3
        assert contexts["fp32"].map_cache_info["materializations"]["evolution"] == 1
        assert sorted(c.map_cache_info["bytes"] for c in contexts.values()) == [128, 256]
    finally:
        for context in contexts.values():
            context.map_cache_limits(256 * 1024**2, 64)


def test_solve_only_caches_lu_and_uses_an_existing_matrix():
    from hilbera.numerics.execution import execution

    context = execution("native", precision="fp64")._native
    context.clear()
    space = HilbertSpace(Ket(), Ket())
    a, b = (operator_map(np.eye(4) * k, source=space) for k in (2, 3))
    rhs = operator(np.diag([5, 2]), source=space)
    for _ in range(2):
        assert_allclose(matrix(solve(a, rhs)), np.diag([2.5, 1]))
    info = context.map_cache_info
    assert info["factorizations"] == 1 and info["matrices"] == 0
    matrix(b)
    built = context.map_cache_info["materializations"]["coordinates"]
    assert_allclose(matrix(solve(b, rhs)), np.diag([5/3, 2/3]))
    info = context.map_cache_info
    assert info["factorizations"] == 2 and info["matrices"] == 1
    assert info["materializations"]["coordinates"] == built


def test_discarded_map_releases_bindings_matrices_and_lu():
    import gc
    import pickle
    from weakref import ref
    from hilbera.numerics.execution import execution

    context = execution("native", precision="fp64")._native
    context.clear()
    space = HilbertSpace(Ket(), Ket())

    def evaluate():
        expression = operator_map(np.eye(4) * 3, source=space)
        assert_allclose(matrix(expression), np.eye(4) * 3)
        solve(expression, identity(space))
        info = context.map_cache_info
        assert info["matrices"] == info["factors"] == 1 and info["bytes"] > 512
        restored = pickle.loads(pickle.dumps(expression))
        assert_allclose(matrix(restored), np.eye(4) * 3)
        return ref(expression._native)

    enabled = gc.isenabled()
    gc.disable()
    try:
        binding = evaluate()
        assert binding() is None
        assert context.map_cache_info["bytes"] == 0
    finally:
        if enabled:
            gc.enable()
