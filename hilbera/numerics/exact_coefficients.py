"""Bounded exact coefficients for structural proofs, never runtime arithmetic.

Declared binary floating constants are exact rational inputs to this proof.
Multiplication and cancellation therefore cannot turn roundoff or underflow
into a certificate that two physical factors are independent.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from ..algebra.expression import UnsupportedScalarExpression, scalar_program


@dataclass(frozen=True, slots=True, eq=False)
class RationalComplex:
    real: Fraction
    imag: Fraction

    def __complex__(self):
        return complex(float(self.real), float(self.imag))

    def __bool__(self):
        return bool(self.real or self.imag)

    def __eq__(self, other):
        try:
            other = exact(other)
        except (TypeError, ValueError):
            return False
        return self.real == other.real and self.imag == other.imag

    def __hash__(self):
        return hash(self.real) + 1000003 * hash(self.imag)

    def __add__(self, other):
        other = exact(other)
        return RationalComplex(self.real+other.real, self.imag+other.imag)

    __radd__ = __add__

    def __neg__(self):
        return RationalComplex(-self.real, -self.imag)

    def __sub__(self, other):
        return self + -exact(other)

    def __rsub__(self, other):
        return exact(other) + -self

    def __mul__(self, other):
        other = exact(other)
        return RationalComplex(self.real*other.real-self.imag*other.imag,
                               self.real*other.imag+self.imag*other.real)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = exact(other)
        denominator = other.real**2+other.imag**2
        result = self * other.conjugate()
        return RationalComplex(result.real/denominator, result.imag/denominator)

    def __rtruediv__(self, other):
        return exact(other) / self

    def conjugate(self):
        return RationalComplex(self.real, -self.imag)

    def __pow__(self, exponent):
        exponent = exact(exponent)
        if exponent.imag or exponent.real.denominator != 1 or abs(exponent.real) > 4096:
            raise UnsupportedScalarExpression("nonrational or excessive proof exponent")
        exponent = int(exponent.real)
        base = self if exponent >= 0 else 1 / self
        result = exact(1)
        exponent = abs(exponent)
        while exponent:
            if exponent & 1:
                result *= base
            exponent //= 2
            if exponent:
                base *= base
        return result


class _ExactArithmetic:
    def __call__(self, value):
        if isinstance(value, RationalComplex):
            return value
        if isinstance(value, Fraction):
            return RationalComplex(value, Fraction(0))
        value = complex(value)
        return RationalComplex(Fraction(value.real), Fraction(value.imag))

    def constant(self, expression):
        code = scalar_program(expression)
        values = []
        for operation, operands, payload in code:
            args = [values[index] for index in operands]
            if operation == "const":
                value = self(payload)
            elif operation == "add":
                value = args[0]+args[1]
            elif operation == "mul":
                value = args[0]*args[1]
            elif operation == "div":
                value = args[0]/args[1]
            elif operation == "pow":
                value = args[0]**args[1]
            elif operation == "neg":
                value = -args[0]
            elif operation == "conj":
                value = args[0].conjugate()
            elif operation in ("exp", "cos") and not args[0]:
                value = self(1)
            elif operation == "sin" and not args[0]:
                value = self(0)
            elif operation in ("abs", "sqrt"):
                square = args[0]
                if operation == "abs":
                    square *= square.conjugate()
                if square.imag or square.real < 0:
                    raise UnsupportedScalarExpression("irrational structural coefficient")
                numerator, denominator = isqrt(square.real.numerator), isqrt(square.real.denominator)
                if numerator**2 != square.real.numerator or denominator**2 != square.real.denominator:
                    raise UnsupportedScalarExpression("irrational structural coefficient")
                value = self(Fraction(numerator, denominator))
            else:
                raise UnsupportedScalarExpression("coefficient has no bounded exact rational proof")
            if max(value.real.numerator.bit_length(), value.real.denominator.bit_length(),
                   value.imag.numerator.bit_length(), value.imag.denominator.bit_length()) > 16384:
                raise UnsupportedScalarExpression("structural coefficient exceeds exact arithmetic budget")
            values.append(value)
        return values[-1]

    def phase(self, operation, offset, slope):
        # A nonzero transcendental phase is deliberately unproved here. It
        # still has the ordinary Fourier/native execution, with no sampling.
        if offset:
            return None
        real, imag = slope
        if not (real or imag):
            return {Fraction(0): self(0 if operation == "sin" else 1)}
        if operation == "exp" and not real:
            return {imag: self(1)}
        if operation in ("cos", "sin") and not imag:
            plus = self(.5 if operation == "cos" else -.5j)
            return {real: plus, -real: plus if operation == "cos" else -plus}
        return None


exact = _ExactArithmetic()
