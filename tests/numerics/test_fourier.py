from hilbera import joint as joint_state
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from hilbera import HilbertSpace, Ket, at_time, dag, harmonic, matrix, identity, operator, time_coefficient
from hilbera.algebra.expression import Expression, evaluate_scalar
from hilbera.algebra.linear import from_node
from hilbera.algebra.placement import place
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import _core_module, execution
from hilbera.numerics.fourier import operator_modes, operator_terms, period
from hilbera.numerics.lowering import lowerer

core = _core_module()


def space_of(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def modes(value):
    exe = execution("native")
    expression = value if isinstance(value, Expression) else value._expression
    coefficients = operator_modes(expression, lowerer(exe))
    return None if coefficients is None else {w: export_array(exe, array) for w, array in coefficients.items()}


def evaluate_modes(coefficients, time):
    return sum(np.exp(1j * float(w) * time) * value for w, value in coefficients.items())


def test_constant_prefactor_exposes_the_operator_and_keeps_shared_coefficients():
    a = space_of(2)
    x = operator([[0, 1j], [2, 0]], source=a, target=a)
    phase = time_coefficient(lambda t: 1 + 1j*t)
    weight = 0.7 - 0.2j
    channel = weight*x + phase*x + phase*dag(x)
    static, timed = operator_terms(channel._expression)
    assert static[1] is x._expression
    assert evaluate_scalar(static[0]) == weight
    assert timed[0] is phase._expression
    assert_array_equal(matrix(from_node(timed[1])), matrix(x) + matrix(dag(x)))

    # An explicitly scaled constant composite is still a single operator.
    composite = x @ dag(x) + dag(x) @ x
    assert operator_terms((weight*composite)._expression)[0][1] is composite._expression

    # Local terms in a single channel remain coherent on the joint space.
    joint = a & space_of(3)
    lifted = Expression("lift", (dag(channel)._expression, (0,)), joint, joint)
    terms = operator_terms(lifted, separate_summands=True)
    assert all(op.operation == "lift" and op.args[1] == (0,) for _, op in terms)
    for t in (-0.4, 0.8):
        actual = sum(evaluate_scalar(c, t) * matrix(from_node(op)) for c, op in terms)
        expected = np.kron(matrix(channel, time=t).conj().T, np.eye(3))
        assert_allclose(actual, expected, atol=1e-14)


def test_direct_sum_keeps_rectangular_blocks_and_separate_frequencies():
    a, b, c, d = (space_of(dim) for dim in (2, 1, 1, 3))
    x = operator([[2, 3j]], source=a, target=b)
    y = operator([[4], [5], [6]], source=c, target=d)
    coefficients = modes(identity(b | d) @ (harmonic(2) * x + harmonic(-3) * y) @ identity(a | c))
    assert coefficients.keys() == {2, -3}
    expected = np.zeros((4, 3), dtype=complex)
    expected[:1, :2] = [[2, 3j]]
    assert_array_equal(coefficients[2], expected)
    expected[:] = 0
    expected[1:, 2:] = [[4], [5], [6]]
    assert_array_equal(coefficients[-3], expected)


def test_stacked_kets_and_bras_preserve_cross_sector_modes():
    a, b = space_of(1), space_of(2)
    x = (harmonic(2) * a.basis[0]) | (harmonic(3) * b.basis[1])
    y = (harmonic(-1) * dag(a.basis[0])) | dag(b.basis[0])
    coefficients = modes(x @ y)
    assert coefficients.keys() == {1, 2, 3}
    time = -0.53
    assert_allclose(evaluate_modes(coefficients, time), matrix(x @ y, time=time), atol=1e-14)


@pytest.mark.parametrize("exponent", [0, 1, 2, 5])
def test_powers_use_ordered_matrix_products(exponent):
    a = space_of(2)
    x = np.array([[0, 1], [0, 0]])
    y = np.array([[0, 0], [2j, 0]])
    value = operator(x, source=a, target=a) + harmonic(2) * operator(y, source=a, target=a)
    coefficients = modes(value**exponent)
    time = 0.44
    expected = np.linalg.matrix_power(x + np.exp(2j * time) * y, exponent)
    assert_allclose(evaluate_modes(coefficients, time), expected, atol=1e-14)


def test_frequency_sums_group_associatively_without_merging_neighbors():
    a = space_of(2)
    x = operator([[2, 3j], [4, 5]], source=a, target=a)
    drive = (harmonic(0.1) + harmonic(0.2) + harmonic(0.4)) * x
    coefficients = modes((drive + dag(drive))**3)
    for omega, coefficient in coefficients.items():
        assert_allclose(coefficient, coefficients[-omega].conj().T, rtol=1e-14, atol=1e-14)

    nearby = harmonic(1) * x + harmonic(1) * (harmonic(2**-54) * x)
    assert len(modes(nearby)) == 2


def test_sum_sector_inclusion_is_zero_extension():
    a, b = space_of(2), space_of(1)
    space = a | b
    transfer = harmonic(3) * (b.basis[0] @ dag(a.basis[1]))
    embedded = space.inclusion(b) @ transfer @ dag(space.inclusion(a))
    coefficients = modes(embedded)
    assert coefficients.keys() == {3}
    assert_array_equal(coefficients[3], [[0, 0, 0], [0, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize("axes", [(0, 2), (0, 1)])
def test_lift_extends_each_coefficient_in_declared_order(axes):
    if axes == (0, 2):
        a, b, c = space_of(2), space_of(3), space_of(2)
    else:
        a, c, b = space_of(2), space_of(2), space_of(3)
    local, ambient = a & c, a & (b & c)
    x = np.arange(16).reshape(4, 4) + 2j
    diagonal = (joint_state(a.basis[0], c.basis[1])) @ dag(joint_state(a.basis[0], c.basis[1]))
    value = harmonic(-3) * operator(x, source=local, target=local) + diagonal
    expression = Expression("lift", (value._expression, axes), ambient, ambient)
    coefficients = modes(expression)
    assert coefficients.keys() == {-3, 0}
    for frequency, coefficient in [(-3, x), (0, np.diag([0, 1, 0, 0]))]:
        if axes == (0, 2):
            expected = np.einsum("ikjl,mn->imkjnl", coefficient.reshape(2, 2, 2, 2), np.eye(3)).reshape(12, 12)
        else:
            expected = np.kron(coefficient, np.eye(3))
        assert_array_equal(coefficients[frequency], expected)


def test_unsupported_callback_is_never_sampled():
    def callback(time):
        pytest.fail("Fourier lowering called an opaque time function")

    a, b = space_of(2), space_of(1)
    opaque = time_coefficient(callback) * (a.basis[0] @ dag(a.basis[1]))
    value = ((opaque + harmonic(4) * (b.basis[0] @ dag(b.basis[0]))) @ identity(a | b))**2
    assert modes(value) is None
    assert_array_equal(modes(value**0)[0], np.eye(3))
    assert_array_equal(matrix(value**0), np.eye(3))
    with pytest.raises(ValueError, match="time must be finite"):
        at_time(value**0, np.nan)


def test_scalar_reciprocal_requires_one_nonzero_frequency():
    a = space_of(1)
    x = a.basis[0] @ dag(a.basis[0])
    wave = harmonic(3)
    coefficients = modes(x / ((2j * wave + harmonic(4)) - harmonic(4)))
    assert coefficients.keys() == {-3}
    assert_array_equal(coefficients[-3], [[-0.5j]])
    assert modes(x / (wave + 1e-15 * harmonic(4))) is None


@pytest.mark.parametrize("duration", [0.02, 1.4])
def test_periodic_flow_does_not_invert_a_numerically_decayed_frame(duration):
    exe = execution("native")
    generator = {0: -50, 1: 0.5, -1: 0.5}
    flow = core.LinearFlow(exe.runtime, [(w, upload_array(exe, [[z]])) for w, z in generator.items()],
                           period(generator))
    start = 5.0
    initial = upload_array(exe, [[1.0, 2j]])
    actual = export_array(exe, flow.apply(initial, core.Options(start, duration, 1e-10, 1e-12, np.inf)))
    expected = np.exp(-50 * duration + np.sin(start + duration) - np.sin(start)) * np.array([[1.0, 2j]])
    assert_allclose(actual, expected, rtol=3e-10, atol=2e-12)


def test_shared_additive_dag_preserves_local_actions_and_channel_amplitudes():
    from hilbera import identity
    from hilbera.numerics.tensor_support import independent_terms

    a, b = space_of(2), space_of(2)
    x = operator([[0, 1j], [-1j, 0]], source=a, target=a)
    y = operator([[1, 0], [0, -1]], source=b, target=b)
    h = x + y
    # The two parents below share the same previous sum but are distinct
    # objects. The multiplicity is therefore not a same-child special case.
    for _ in range(28):
        h = (h + x) + (h + y)
    weight = 2**29 - 1
    expr = place(h._expression, a & b)
    groups = independent_terms(a & b, (expr,), (place(identity(a)._expression, a & b),))
    assert tuple(len(terms) for _, _, terms, _, _ in groups) == (1, 1)
    assert tuple(ids for _, _, _, _, ids in groups) == ((0,), ())
    for (_, _, (part,), _, _), reference in zip(groups, (x, y), strict=True):
        assert_allclose(matrix(from_node(part)), weight * matrix(reference))

    channel = dag(harmonic(1.5) * from_node(place(h._expression, a & b)))._expression
    terms = operator_terms(channel, separate_summands=True)
    assert len(terms) == 2
    assert not independent_terms(a & b, (), (expr,))
    time = 0.23
    combined = sum(evaluate_scalar(c, time) * matrix(from_node(op)) for c, op in terms)
    expected = np.kron(matrix(x), np.eye(2)) + np.kron(np.eye(2), matrix(y))
    assert_allclose(combined, np.exp(-1.5j * time) * weight * expected)
