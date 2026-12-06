import cmath
from array import array
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera.algebra.expression import evaluate_scalar, expression_timed, scalar_modes, scalar_program, scalar_programs
from hilbera.algebra.linear import Ket, conjugate, cos, dag, exp, harmonic, log, sin, sqrt, t, time_coefficient
from hilbera.algebra.linear import abs as scalar_abs
from hilbera.algebra.spaces import HilbertSpace
from hilbera.numerics import coordinates
from hilbera.numerics.coordinates import at_time, matrix, scalar_value
from hilbera.numerics.lowering import numeric_value


@pytest.mark.parametrize("time", [-0.75, 0.0, 1.25])
def test_complex_scalar_arithmetic_and_functions(time):
    z = t + 2j
    expr = exp(-z) + sin(2 * z) - cos(z / 3) + sqrt(z) - log(z) + scalar_abs(z) + conjugate(z)
    expr += 2 ** t + z ** (1j + t) + 2 / z + dag(z)
    x = time + 2j
    expected = cmath.exp(-x) + cmath.sin(2 * x) - cmath.cos(x / 3) + cmath.sqrt(x) - cmath.log(x)
    expected += abs(x) + 2 ** time + x ** (1j + time) + 2 / x + 2 * x.conjugate()
    assert scalar_value(expr, time=time) == pytest.approx(expected)
    assert evaluate_scalar(expr.expression, time) == pytest.approx(expected)
    assert scalar_value(t ** 2, time=0) == 0
    assert scalar_value(t ** 0, time=0) == 1


def test_scalar_inspection_validates_time_and_preserves_complex_branches():
    with pytest.raises(ValueError, match="supply time"):
        scalar_value(sin(t))
    with pytest.raises(ValueError, match="time must be finite"):
        scalar_value(t, time=float("inf"))
    with pytest.raises(ZeroDivisionError):
        scalar_value(1 / t, time=0)
    lower_side = complex(-1, -0.0)
    assert scalar_value(sqrt(lower_side)) == -1j
    assert scalar_value(log(lower_side)) == -cmath.pi * 1j
    assert scalar_value(scalar_abs(lower_side)) == 1
    assert scalar_value(abs(t + 2j), time=0) == 2
    assert scalar_value(t.conjugate(), time=2) == 2


def test_program_shares_structural_subexpressions_and_orders_registers():
    value = exp(2j * t) + harmonic(2)
    instructions = scalar_program(value.expression)
    assert instructions == [
        ("const", (), 2j),
        ("time", (), 0j),
        ("mul", (0, 1), 0j),
        ("exp", (2,), 0j),
        ("add", (3, 3), 0j),
    ]
    expr = scalar_abs(conjugate(log(sqrt(sin(t) / cos(-t) ** 2))))
    code = scalar_program(expr.expression)
    assert {op for op, _, _ in code} == {
        "const", "time", "div", "pow", "neg", "conj", "sin", "cos", "sqrt", "log", "abs",
    }
    assert all(all(0 <= operand < i for operand in operands) for i, (_, operands, _) in enumerate(code))
    assert code[-1][0] == "abs"


def test_program_shares_roots_but_not_distinct_callback_declarations():
    def callback(time):
        pytest.fail("program compilation must not evaluate callbacks")

    opaque = time_coefficient(callback)
    another = time_coefficient(callback)
    code, roots = scalar_programs((opaque.expression, (opaque + opaque).expression, another.expression))
    assert code == [("callback", (), callback), ("add", (0, 0), 0j), ("callback", (), callback)]
    assert roots == (0, 1, 2)

    plus = sqrt(complex(-1, 0.0))
    minus = sqrt(complex(-1, -0.0))
    code, roots = scalar_programs((plus.expression, minus.expression))
    assert roots == (1, 3)
    assert cmath.sqrt(code[0][2]) == 1j
    assert cmath.sqrt(code[2][2]) == -1j


def test_coordinate_scalar_can_be_resolved_during_preparation():
    ket = Ket()
    HilbertSpace(ket)
    overlap = dag(ket) @ ket
    expr = overlap * t
    assert scalar_value(expr, time=1.5) == 1.5
    with pytest.raises(ValueError, match="unsupported scalar expression: compose"):
        scalar_program(expr.expression)
    code, roots = scalar_programs((expr.expression,), resolve=lambda node: scalar_value(overlap))
    assert code == [("const", (), 1 + 0j), ("time", (), 0j), ("mul", (0, 1), 0j)]
    assert roots == (2,)
    assert scalar_modes(overlap.expression) is None
    assert scalar_modes(overlap.expression, resolve=lambda _: {Fraction(0): 1 + 0j}) == {0: 1 + 0j}


def test_pure_scalar_helpers_do_not_require_coordinate_lowering():
    def callback(time):
        seen.append(time)
        return 2 * time

    seen = []
    opaque = time_coefficient(callback)
    expr = (opaque + opaque + 1).expression
    assert expression_timed(expr)
    assert not expression_timed(sqrt(-1).expression)
    assert scalar_modes(expr) is None
    assert seen == []
    assert evaluate_scalar(expr, 1.5) == 7
    assert seen == [1.5]

    frequency = Fraction(1) + Fraction(2**-54)
    polynomial = exp(1j * (t + 2**-54 * t)) + sin(2 * t)
    assert scalar_modes(polynomial.expression) == {frequency: 1 + 0j, 2: -0.5j, -2: 0.5j}


def test_fourier_affine_phases_have_analytic_amplitudes_and_exact_frequencies():
    offset = 0.2 + 0.4j
    eps = 2**-54
    value = exp(1j * (t + eps * t) + offset) + cos(6 * (t - offset) / 3) + sin(offset - 3 * t)
    modes = scalar_modes(value.expression)
    near_one = 1 + Fraction(eps)
    assert modes.keys() == {near_one, 2, -2, 3, -3}
    assert modes[near_one] == pytest.approx(cmath.exp(offset))
    assert modes[2] == pytest.approx(cmath.exp(-2j * offset) / 2)
    assert modes[-3] == pytest.approx(cmath.exp(1j * offset) / 2j)
    for time in (-0.7, 0.0, 0.3):
        evaluated = sum(value * cmath.exp(1j * (omega * time)) for omega, value in modes.items())
        assert evaluated == pytest.approx(scalar_value(value, time=time))


def test_fourier_arithmetic_and_affine_cancellation():
    wave = exp(2j * t)
    value = -(conjugate(wave) ** -2) / harmonic(3) + cos(t - t + 0.4)
    modes = scalar_modes(value.expression)
    assert modes.keys() == {0, 1}
    assert modes[1] == -1
    assert modes[0] == pytest.approx(cmath.cos(0.4))
    assert scalar_modes((sin(2 * t) ** 2).expression) == {-4: -0.25, 0: 0.5, 4: -0.25}


def test_fourier_does_not_guess_or_execute_a_callback():
    def callback(time):
        pytest.fail("Fourier analysis must not evaluate callbacks")

    opaque = time_coefficient(callback)
    for value in (t, exp(t), cos(1j * t), sin(t * t), exp(1j * opaque),
                  cos(t + opaque), 1 / (1 + harmonic(1)), sqrt(harmonic(1)), harmonic(1) ** 0.5):
        assert scalar_modes(value.expression) is None


def test_at_time_freezes_symbolic_scalars_and_shares_callback_evaluation():
    a, b = Ket(), Ket()
    space = HilbertSpace(a, b)
    seen = []

    def callback(time):
        seen.append(time)
        return 1 + 1j * time

    coefficient = time_coefficient(callback)
    operator = (coefficient + cos(t)) * (a @ dag(a)) + (coefficient * sin(t)) * (b @ dag(b))
    fixed = at_time(operator, 0.3)
    assert seen == [0.3]
    assert fixed.source is space and fixed.target is space
    assert not expression_timed(fixed.expression)
    expected = [[1 + 0.3j + cmath.cos(0.3), 0], [0, (1 + 0.3j) * cmath.sin(0.3)]]
    assert_allclose(matrix(fixed), expected)
    assert_allclose(matrix(operator, time=0.3), expected)


def test_plain_coordinate_import_freezes_column_major_bytes_without_numpy(monkeypatch):
    def forbidden():
        pytest.fail("list input must not load NumPy")

    monkeypatch.setattr(coordinates, "_numpy", forbidden)
    space = HilbertSpace(Ket(), Ket())
    rows = [[1, 2j], [3, 4 - 1j]]
    op = coordinates.operator(rows, source=space, target=space)
    assert op.expression.args == (array("d", [1, 0, 3, 0, 0, 2, 4, -1]).tobytes(),)
    rows[0][0] = 99
    assert op.expression.args[0] != coordinates.frozen_matrix(rows, (2, 2))
    ket = coordinates.ket(space, [2j, 3])
    assert ket.expression.args == (array("d", [0, 2, 3, 0]).tobytes(),)
    with pytest.raises(ValueError, match="rectangular"):
        coordinates.frozen_matrix([[1, 2], [3]], (2, 2))
    with pytest.raises(ValueError, match="finite"):
        coordinates.frozen_matrix([[float("inf")]], (1, 1))


def test_sparse_input_is_canonical_and_immutable():
    sparse = pytest.importorskip("scipy.sparse")
    space = HilbertSpace(Ket(), Ket())
    entries = sparse.csr_array(([1, 2, 0, 4j], [1, 1, 0, 0], [0, 3, 4]), shape=(2, 2))
    op = coordinates.operator(entries, source=space, target=space)
    entries.data[:] = 0
    assert op.expression.operation == "csr"
    assert op.expression.args == ((3 + 0j, 4j), (1, 0), (0, 1, 2), (2, 2))


def test_export_selects_stored_owner_and_preserves_its_precision(monkeypatch):
    class Owner:
        fp32 = True

        def __init__(self):
            self.runtime = SimpleNamespace(upload=self.upload, download=self.download)
            self.downloads = 0

        def compatible(self, owner):
            return owner is self

        def upload(self, rows, cols, data):
            return SimpleNamespace(rows=rows, cols=cols, values=np.frombuffer(data, dtype=np.complex128))

        def download(self, values):
            self.downloads += 1
            return values.values.astype(np.complex64).tobytes()

    def forbidden():
        pytest.fail("matrix export must use the stored owner")

    monkeypatch.setattr(coordinates, "execution", forbidden)
    owner = Owner()
    original = np.array([[1, 2j], [3, 4 - 1j]])
    values = coordinates.upload_array(owner, original)
    space = HilbertSpace(Ket(), Ket())
    op = numeric_value(values, owner, space, space)
    assert at_time(op, 0.5) is op
    assert owner.downloads == 0
    result = matrix(op)
    assert result.dtype == np.complex64
    assert result.shape == (2, 2)
    assert_allclose(result, original)
    assert owner.downloads == 1

    other = numeric_value(values, Owner(), space, space)
    with pytest.raises(ValueError, match="different executions"):
        matrix(op + other)
