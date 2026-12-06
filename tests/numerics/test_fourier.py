import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array

from hilbera import HilbertSpace, Ket, at_time, dag, harmonic, matrix, operator, time_coefficient
from hilbera.algebra.expression import Expression
from hilbera.backends.harmonic_flow import HarmonicFlow
from hilbera.numerics.coordinates import Lowerer
from hilbera.numerics.fourier import evaluate_modes, operator_modes


def space_of(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def modes(value):
    return operator_modes(value.expression, Lowerer())


def test_direct_sum_keeps_rectangular_blocks_and_separate_frequencies():
    a, b, c, d = (space_of(dim) for dim in (2, 1, 1, 3))
    x = operator([[2, 3j]], source=a, target=b)
    y = operator([[4], [5], [6]], source=c, target=d)
    coefficients = modes((harmonic(2) * x) | (harmonic(-3) * y))
    assert coefficients.keys() == {2, -3}
    expected = np.zeros((4, 3), dtype=complex)
    expected[:1, :2] = [[2, 3j]]
    assert_array_equal(coefficients[2].toarray(), expected)
    expected[:] = 0
    expected[1:, 2:] = [[4], [5], [6]]
    assert_array_equal(coefficients[-3].toarray(), expected)


def test_stacked_kets_and_bras_preserve_cross_sector_modes():
    a, b = space_of(1), space_of(2)
    x = (harmonic(2) * a.basis[0]) | (harmonic(3) * b.basis[1])
    y = (harmonic(-1) * dag(a.basis[0])) | dag(b.basis[0])
    coefficients = modes(x @ y)
    assert coefficients.keys() == {1, 2, 3}
    time = -0.53
    assert_allclose(evaluate_modes(coefficients, time).toarray(), matrix(x @ y, time=time), atol=1e-14)


@pytest.mark.parametrize("exponent", [0, 1, 2, 5])
def test_powers_use_ordered_matrix_products(exponent):
    a = space_of(2)
    x = np.array([[0, 1], [0, 0]])
    y = np.array([[0, 0], [2j, 0]])
    value = operator(x, source=a, target=a) + harmonic(2) * operator(y, source=a, target=a)
    coefficients = modes(value**exponent)
    time = 0.44
    expected = np.linalg.matrix_power(x + np.exp(2j * time) * y, exponent)
    assert_allclose(evaluate_modes(coefficients, time).toarray(), expected, atol=1e-14)


def test_frequency_sums_group_associatively_without_merging_neighbors():
    a = space_of(2)
    x = operator([[2, 3j], [4, 5]], source=a, target=a)
    drive = (harmonic(0.1) + harmonic(0.2) + harmonic(0.4)) * x
    coefficients = modes((drive + dag(drive))**3)
    for omega, coefficient in coefficients.items():
        assert_array_equal(coefficient.toarray(), coefficients[-omega].toarray().conj().T)

    nearby = harmonic(1) * x + harmonic(1) * (harmonic(2**-54) * x)
    assert len(modes(nearby)) == 2


def test_sum_sector_inclusion_is_zero_extension():
    a, b = space_of(2), space_of(1)
    space = a | b
    transfer = harmonic(3) * (b.basis[0] @ dag(a.basis[1]))
    embedded = space.right @ transfer @ dag(space.left)
    coefficients = modes(embedded)
    assert coefficients.keys() == {3}
    assert_array_equal(coefficients[3].toarray(), [[0, 0, 0], [0, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize("axes", [(0, 2), (0, 1)])
def test_lift_extends_each_coefficient_in_declared_order(axes):
    a, b, c = space_of(2), space_of(3), space_of(2)
    local, ambient = a & c, a & (b & c) if axes == (0, 2) else (a & c) & b
    x = np.arange(16).reshape(4, 4) + 2j
    diagonal = (a.basis[0] & c.basis[1]) @ dag(a.basis[0] & c.basis[1])
    value = harmonic(-3) * operator(x, source=local, target=local) + diagonal
    expression = Expression("lift", (value.expression, axes), ambient, ambient)
    coefficients = operator_modes(expression, Lowerer())
    assert coefficients.keys() == {-3, 0}
    for frequency, coefficient in [(-3, x), (0, np.diag([0, 1, 0, 0]))]:
        if axes == (0, 2):
            expected = np.einsum("ikjl,mn->imkjnl", coefficient.reshape(2, 2, 2, 2), np.eye(3)).reshape(12, 12)
        else:
            expected = np.kron(coefficient, np.eye(3))
        assert_array_equal(coefficients[frequency].toarray(), expected)


def test_unsupported_callback_is_never_sampled():
    def callback(time):
        pytest.fail("Fourier lowering called an opaque time function")

    a, b = space_of(2), space_of(1)
    opaque = time_coefficient(callback) * (a.basis[0] @ dag(a.basis[1]))
    value = (opaque | (harmonic(4) * (b.basis[0] @ dag(b.basis[0]))))**2
    assert modes(value) is None
    assert_array_equal(modes(value**0)[0].toarray(), np.eye(3))
    assert_array_equal(matrix(value**0), np.eye(3))
    with pytest.raises(ValueError, match="time must be finite"):
        at_time(value**0, np.nan)


def test_scalar_reciprocal_requires_one_nonzero_frequency():
    a = space_of(1)
    x = a.basis[0] @ dag(a.basis[0])
    wave = harmonic(3)
    coefficients = modes(x / ((2j * wave + harmonic(4)) - harmonic(4)))
    assert coefficients.keys() == {-3}
    assert_array_equal(coefficients[-3].toarray(), [[-0.5j]])
    assert modes(x / (wave + 1e-15 * harmonic(4))) is None


@pytest.mark.parametrize("duration", [0.02, 1.4])
def test_periodic_flow_does_not_invert_a_numerically_decayed_frame(duration):
    generator = {0: csr_array([[-50.0]]), 1: csr_array([[0.5]]), -1: csr_array([[0.5]])}
    start = 5.0
    actual = HarmonicFlow(generator).apply(np.array([[1.0, 2j]]), start, duration,
                                           rtol=1e-10, atol=1e-12, max_step=None)
    expected = np.exp(-50 * duration + np.sin(start + duration) - np.sin(start)) * np.array([[1.0, 2j]])
    assert_allclose(actual, expected, rtol=3e-10, atol=2e-12)
