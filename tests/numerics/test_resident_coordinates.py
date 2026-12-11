"""Exact resident coordinates across ordinary public mathematical operations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb
from hilbera.numerics.resident import CoordinateData, resident_data
from hilbera.numerics.lowering import execution_for
from hilbera.numerics.support import support


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def _resident_elements(value):
    return hb._core.state_storage_info(value._native_expression)["resident_elements"]


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-12), ("fp32", 3e-6)])
def test_map_chain_kraus_trace_and_transfer_do_not_materialize(precision, tolerance):
    from hilbera.numerics.execution import execution

    matter, field = _space(6), _space(3)
    a, b = matter.basis[:2]
    x = field.basis[1]
    h = .7 * (a @ hb.dag(b) + b @ hb.dag(a))
    wait = hb.evolution_map(hb.coherent(h), .3, space=matter & field)
    # A declared joint coordinate input exercises the coordinate representation;
    # a written tensor input is deliberately handled by the product executor.
    initial = hb.operator(.23 * hb.matrix(hb.density(hb.joint(a, x))), source=matter & field)
    first = hb.apply(wait, initial, precision=precision)
    assert isinstance(first._expression.args[1], CoordinateData)
    assert first._expression.args[1].size == 4

    other_precision = "fp64" if precision == "fp32" else "fp32"
    runtimes = (execution_for(first._expression).runtime,
                execution("native", precision=other_precision).runtime)
    before = tuple(runtime.coordinate_expansion_count for runtime in runtimes)
    second = wait @ first
    selected = hb.kraus_map(hb.identity(matter) @ hb.dag(x)) @ second
    assert selected.source == selected.target == matter
    assert hb.trace(selected).real == pytest.approx(.23, abs=tolerance)
    traced = hb.partial_trace(second, over=field)
    moved = hb.transfer(traced, precision=other_precision)
    assert isinstance(moved._expression.args[1], CoordinateData)
    assert moved._expression.args[1].size == 4
    assert tuple(runtime.coordinate_expansion_count for runtime in runtimes) == before
    u = expm(-.6j * hb.matrix(h))
    expected = .23 * np.outer(u[:, 0], u[:, 0].conj())
    assert_allclose(hb.matrix(selected), expected, atol=tolerance)
    assert_allclose(hb.matrix(traced), expected, atol=tolerance)


def test_compact_complex_algebra_keeps_one_sided_coherences():
    system = _space(7)
    a, b, c, d = system.basis[:4]
    h = a @ hb.dag(b) + b @ hb.dag(a)
    value = hb.evolution_map(hb.coherent(h), .23) @ ((2-3j) * (a @ hb.dag(c)))
    assert support(value._expression) == frozenset({(0, 2), (1, 2)})
    assert _resident_elements(value) <= 3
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
    assert support(result._expression) == frozenset({(1, 3)})
    assert _resident_elements(result) <= 2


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


def test_compact_ket_outer_product_and_reordered_partial_trace():
    field, matter = _space(3), _space(5)
    psi = (hb.joint(matter.basis[0], field.basis[1])) + 1j*(hb.joint(matter.basis[3], field.basis[1]))
    pure = hb.evolve(psi/np.sqrt(2), hb.coherent(hb.zero(psi.space)), 0)
    assert isinstance(pure._expression.args[1], CoordinateData)
    runtime = execution_for(pure._expression).runtime
    before = runtime.coordinate_expansion_count
    reduced = hb.partial_trace(pure, over=field)
    assert hb.trace(reduced) == pytest.approx(1)
    assert runtime.coordinate_expansion_count == before
    vector = np.array([1, 0, 0, 1j, 0])/np.sqrt(2)
    assert_allclose(hb.matrix(reduced), np.outer(vector, vector.conj()), atol=2e-15)


@pytest.mark.parametrize("pure", [False, True])
def test_local_measurement_preserves_compact_storage_and_rng(pure):
    matter, field = _space(7), _space(3)
    a, b = matter.basis[:2]
    zero, one, two = field.basis
    initial = (hb.joint(a, zero)) + 1j*(hb.joint(b, one))
    initial = hb.ket(hb.matrix(initial).ravel()/np.sqrt(2), space=matter&field)
    state = hb.evolve(initial if pure else hb.density(initial), hb.coherent(hb.zero(initial.space)), 0)
    instrument = hb.Instrument({0: hb.dag(zero), 1: hb.dag(one), 2: hb.dag(two)})
    draws = []

    class Fixed:
        def random(self):
            draws.append(.75)
            return .75

    runtime = execution_for(state._expression).runtime
    before = runtime.coordinate_expansion_count
    outcomes = hb.measurement_outcomes(state, instrument)
    label, selected = hb.measure(state, instrument, rng=Fixed())
    assert runtime.coordinate_expansion_count == before
    assert [branch.probability for branch in outcomes] == pytest.approx([.5, .5, 0])
    assert label == 1 and draws == [.75]
    assert support(selected._expression) == frozenset({(1, 0 if pure else 1)})
    assert _resident_elements(selected) <= (1 if pure else 2)
    expected = 1j*hb.matrix(b) if pure else hb.matrix(hb.density(b))
    assert_allclose(hb.matrix(selected), expected, atol=2e-15)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_coefficient_roundoff_does_not_strengthen_coordinate_support(precision):
    from hilbera.numerics.support import support

    system = _space(4)
    a, b = system.basis[:2]
    transition = b @ hb.dag(a)
    # Host coefficient accumulation can round this to zero. The declared
    # Boolean relation still contains a -> b, independently of that rounding.
    amplitude = (1e16 * transition + transition) - 1e16 * transition
    value = amplitude @ a
    exe = execution_for(value._expression, precision=precision)
    compact = resident_data(value._expression, exe)
    assert isinstance(compact, CoordinateData)
    assert compact.support == support(value._expression) == frozenset({(1, 0)})

    result = hb.apply(hb.kraus_map(amplitude), hb.density(a), precision=precision)
    assert _resident_elements(result) <= 2
    assert support(result._expression) == frozenset({(1, 1)})


def test_fp32_underflow_and_migration_do_not_reprove_zero_support():
    from hilbera.numerics.support import support

    system = _space(4)
    a, b = system.basis[:2]
    result = hb.apply(hb.kraus_map(2.**-100 * (b @ hb.dag(a))), hb.density(a), precision="fp32")
    assert _resident_elements(result) <= 2
    assert_allclose(hb.matrix(result), 0, atol=0)
    assert support(result._expression) == frozenset({(1, 1)})
    moved = hb.transfer(result, precision="fp64")
    assert support(moved._expression) == frozenset({(1, 1)})
    # FP32 factors retain amplitudes whose matrix product underflows. Widening
    # those factors can represent the weight; no zero-support proof is gained.
    assert hb.trace(result).real == pytest.approx(2.**-200, rel=2e-14, abs=0)
    assert hb.matrix(moved)[1, 1].real == pytest.approx(2.**-200, rel=2e-14, abs=0)


def test_reused_coordinate_action_depends_on_new_values_without_retaining_states():
    import gc
    from weakref import ref

    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution
    from hilbera.numerics.resident import apply_left, kraus_data

    system = _space(7)
    matrix = np.diag(np.exp(.17j * np.arange(system.dim)))
    operator = hb.operator(matrix, source=system)
    exe = execution("native")
    positions = (0, 1, 7, 8)
    first_values = np.array([.3, -.2j, .2j, .7])
    first = CoordinateData(upload_array(exe, first_values[:, None]), positions, 7, 7)
    first_ref = ref(first)
    kraus_data((operator._expression,), first, exe)
    apply_left(operator._expression, first, exe)
    del first
    gc.collect()
    assert first_ref() is None

    # Reuse the geometry with different complex entries, then with a fresh
    # equal tuple. Coordinate identity affects only preparation reuse.
    for indices in (positions, tuple(list(positions))):
        values = np.array([.17j, 2 - .4j, .8j, -.3])
        current = CoordinateData(upload_array(exe, values[:, None]), indices, 7, 7)
        full = np.zeros((7, 7), complex)
        for index, value in zip(indices, values, strict=True):
            full[index % 7, index // 7] = value
        selected = kraus_data((operator._expression,), current, exe)
        acted = apply_left(operator._expression, current, exe)
        assert_allclose(export_array(exe, selected.materialize(exe)), matrix @ full @ matrix.conj().T, atol=2e-15)
        assert_allclose(export_array(exe, acted.materialize(exe)), matrix @ full, atol=2e-15)


def test_compact_trace_reuses_geometry_without_caching_the_old_operator():
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution
    from hilbera.numerics.resident import traced_data

    matter, field = _space(5), _space(3)
    space = matter & field
    exe = execution("native")
    positions = (0, 3, 45, 48, 16)
    # CoordinateData uses canonical sorted positions. The last source entry
    # traces the second field basis state into the same retained diagonal.
    positions = tuple(sorted(positions))
    for weight in (1., .37j):
        coefficients = np.array([weight * (i + .2j) for i in range(len(positions))])
        data = CoordinateData(upload_array(exe, coefficients[:, None]), positions, 15, 15)
        reduced = traced_data(data, space, matter, field, exe)
        full = np.zeros((15, 15), complex)
        for index, value in zip(positions, coefficients, strict=True):
            full[index % 15, index // 15] = value
        expected = np.trace(full.reshape(5, 3, 5, 3), axis1=1, axis2=3)
        assert_allclose(export_array(exe, reduced.materialize(exe)), expected, atol=2e-15)


@pytest.mark.parametrize("precision,tolerance", [("fp64", 2e-14), ("fp32", 3e-6)])
def test_shared_coordinate_geometry_respects_shape_values_and_normalization(precision, tolerance):
    from hilbera.numerics.coordinates import export_array, upload_array
    from hilbera.numerics.execution import execution
    from hilbera.numerics.resident import adjoint, normalized, trace_data

    exe = execution("native", precision=precision)
    positions = (0, 1, 6, 7)
    data = CoordinateData(upload_array(exe, np.array([.4, .1j, -.1j, .6])[:, None]), positions, 6, 6)
    # A numerical view shares the immutable selection, but its transpose and
    # support have a different mathematical shape.
    for rows, cols in ((6, 6), (4, 9), (6, 6)):
        shaped = data.view(rows, cols)
        expected = np.zeros(rows * cols, complex)
        expected[list(positions)] = [.4, .1j, -.1j, .6]
        expected = expected.reshape(rows, cols, order="F")
        dual = adjoint(shaped, exe)
        assert_allclose(export_array(exe, dual.materialize(exe)), expected.conj().T, atol=tolerance)
        restored = adjoint(dual, exe)
        assert_allclose(export_array(exe, restored.materialize(exe)), expected, atol=tolerance)

    for weight in (1., 1.000001):
        shifted = CoordinateData(upload_array(exe, weight * np.array([.4, .1j, -.1j, .6])[:, None]), positions, 6, 6)
        corrected = normalized(shifted, False, 1e-4, exe)
        assert trace_data(corrected, exe) == pytest.approx(1., abs=tolerance)
    bad = CoordinateData(upload_array(exe, np.array([.4, .1j, .2j, .6])[:, None]), positions, 6, 6)
    with pytest.raises(RuntimeError, match="Hermiticity"):
        normalized(bad, False, 1e-4, exe)


def test_compact_trace_widens_fp32_entries_before_accumulation():
    from hilbera.numerics.coordinates import upload_array
    from hilbera.numerics.execution import execution
    from hilbera.numerics.resident import trace_data

    exe = execution("native", precision="fp32")
    # Every input is representable in FP32. Accumulation in FP32 would lose
    # the middle entry; a general complex operator need not have positive trace.
    data = CoordinateData(upload_array(exe, np.array([2.**25, 1., -2.**25])[:, None]), (0, 9, 18), 8, 8)
    assert trace_data(data, exe) == 1.


@pytest.mark.parametrize("precision,tolerance", [("fp64", 3e-12), ("fp32", 4e-6)])
@pytest.mark.parametrize("representation", ["coordinates", "outer"])
def test_near_complete_density_keeps_geometry_already_owned_by_its_plan(precision, tolerance, representation):
    # This 9x9 block occupies81 of100 entries: charging its coordinate table
    # anew for each state used to force a full scatter followed by extraction.
    active, isolated = _space(9), _space(1)
    space = active | isolated
    h = .2*(np.eye(9, k=1)+np.eye(9, k=-1))
    model = hb.coherent(hb.operator(h, source=active)+.3*hb.identity(isolated))
    initial = hb.density(space.inclusion(active) @ active.basis[0])
    if representation == "coordinates":
        initial = hb.density(hb.operator(hb.matrix(initial), source=space))
    first = hb.evolve(initial, model, .2, precision=precision)
    if representation == "coordinates":
        assert isinstance(first._expression.args[1], CoordinateData)
        assert first._expression.args[1].size == 81
    else:
        # A vector-sized owner may be cheaper than nine coordinates plus their
        # index metadata; the proved support still excludes the isolated level.
        assert _resident_elements(first) <= space.dim
        assert support(first._expression) == frozenset((i, j) for i in range(9) for j in range(9))
    execution = execution_for(first._expression)
    runtime = execution.runtime
    before = runtime.coordinate_expansion_count
    before_matrices = execution._native.materializations.get((space.dim, space.dim), 0)
    second = hb.evolve(first, model, .2)
    if representation == "coordinates":
        assert isinstance(second._expression.args[1], CoordinateData)
        assert runtime.coordinate_expansion_count == before
    else:
        assert _resident_elements(second) <= space.dim
        assert support(second._expression) == support(first._expression)
        # The amplitude path may scatter one 9-entry vector into a 10-entry
        # owner; it must not scatter or reconstruct the complete density.
        assert runtime.coordinate_expansion_count - before <= 1
        assert execution._native.materializations.get((space.dim, space.dim), 0) == before_matrices
    vector = np.zeros(10, complex)
    vector[:9] = expm(-.4j*h)[:, 0]
    assert_allclose(hb.matrix(second), np.outer(vector, vector.conj()), atol=tolerance)
