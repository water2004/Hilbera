"""Typed linear expressions and scalar coefficients."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Number, Real
from typing import TYPE_CHECKING

from .expression import OPEN, Expression, is_endomorphism

if TYPE_CHECKING:
    from .spaces import Space


class SpaceError(TypeError):
    """The operands do not have the required Hilbert spaces."""


@dataclass(frozen=True, slots=True, eq=False, init=False, repr=False)
class _Linear:
    __array_ufunc__ = None
    _node: Expression | None

    @property
    def source(self) -> Space | None:
        expr = self.expression
        if expr.source is OPEN:
            raise SpaceError("operator needs a tensor context; use on(operator, space)")
        return expr.source

    @property
    def target(self) -> Space | None:
        expr = self.expression
        if expr.target is OPEN:
            raise SpaceError("operator needs a tensor context; use on(operator, space)")
        return expr.target

    @property
    def expression(self) -> Expression:
        if self._node is None:
            raise SpaceError("unbound ket; assemble its HilbertSpace before using it in an expression")
        return self._node

    def __repr__(self) -> str:
        if self._node is None:
            return "Ket(unbound)"
        if self._node.source is OPEN:
            return "Operator(tensor context required)"
        return f"{type(self).__name__}({self.source!r} -> {self.target!r})"

    def __add__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return _binary("add", self.expression, other.expression)

    def __sub__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return self + (-other)

    def __neg__(self) -> _Linear:
        return -1 * self

    def __mul__(self, coefficient: Number | Scalar) -> _Linear:
        scalar = _scalar(coefficient)
        if scalar is NotImplemented:
            return NotImplemented
        expr = self.expression
        return from_expression(expr.source, expr.target, "scale", (scalar.expression, expr))

    __rmul__ = __mul__

    def __truediv__(self, divisor: Number | Scalar) -> _Linear:
        scalar = _scalar(divisor)
        if scalar is NotImplemented:
            return NotImplemented
        return self * from_expression(None, None, "reciprocal", (scalar.expression,))

    def __matmul__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        if isinstance(self, Scalar) or isinstance(other, Scalar):
            raise SpaceError("use * for scalar multiplication")
        return _binary("compose", self.expression, other.expression)

    def __or__(self, other: _Linear) -> _Linear:
        return self._combine(other, "sum")

    def __and__(self, other: _Linear) -> _Linear:
        return self._combine(other, "tensor")

    def _combine(self, other: _Linear, operation: str) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        both_operators = isinstance(self, Operator) and isinstance(other, Operator)
        if isinstance(self, Scalar) or isinstance(other, Scalar):
            raise SpaceError("use * for scalar multiplication")
        if operation == "tensor":
            def factor(a, b):
                return b if a is None else a if b is None else a & b

            return from_expression(factor(self.source, other.source), factor(self.target, other.target),
                                   operation, (self.expression, other.expression))
        if not both_operators and type(self) is not type(other):
            raise SpaceError("direct sum requires two kets, two bras, or two operators")
        source, target = self.source, self.target
        operation = "stack_kets" if source is None else "stack_bras" if target is None else "sum"
        return from_expression(
            None if source is None else source | other.source,
            None if target is None else target | other.target,
            operation,
            (self.expression, other.expression),
        )


class Ket(_Linear):
    __slots__ = ()

    def __init__(self):
        object.__setattr__(self, "_node", None)

    @property
    def space(self) -> Space:
        return self.target


class Bra(_Linear):
    __slots__ = ()

    def __init__(self):
        raise TypeError("construct a Bra with dag(ket)")

    @property
    def space(self) -> Space:
        return self.source


class Operator(_Linear):
    __slots__ = ()

    def __init__(self):
        raise TypeError("construct an Operator with algebra or operator(matrix, source=..., target=...)")

    def __pow__(self, exponent: int) -> Operator:
        if not isinstance(exponent, Integral) or isinstance(exponent, bool) or exponent < 0:
            raise ValueError("operator powers require a nonnegative integer")
        expr = self.expression
        if not is_endomorphism(expr):
            raise SpaceError("operator powers require the same source and target space")
        return from_expression(expr.source, expr.target, "power", (expr, int(exponent)))


class Scalar(_Linear):
    __slots__ = ()

    def __init__(self):
        raise TypeError("scalar expressions arise from algebra, such as dag(psi) @ psi")

    def __add__(self, other: Number | Scalar) -> Scalar:
        if isinstance(other, _Linear):
            return super().__add__(other)
        other = _scalar(other)
        if other is NotImplemented:
            return NotImplemented
        return super().__add__(other)

    __radd__ = __add__

    def __sub__(self, other: Number | Scalar) -> Scalar:
        if isinstance(other, _Linear):
            return super().__sub__(other)
        other = _scalar(other)
        if other is NotImplemented:
            return NotImplemented
        return self + (-other)

    def __rsub__(self, other: Number | Scalar) -> Scalar:
        return -self + other


def from_expression(source, target, operation: str, args: tuple):
    return from_node(Expression(operation, args, source, target))


def from_node(expr: Expression):
    if expr.source is None:
        cls = Scalar if expr.target is None else Ket
    else:
        cls = Bra if expr.target is None else Operator
    value = object.__new__(cls)
    object.__setattr__(value, "_node", expr)
    return value


def _binary(operation, left, right):
    if left.source is not OPEN and right.source is not OPEN:
        if operation == "add" and (left.source, left.target) == (right.source, right.target):
            return from_expression(left.source, left.target, operation, (left, right))
        if operation == "compose" and left.source == right.target:
            return from_expression(right.source, left.target, operation, (left, right))
    # Spaces use linear expressions for their explicit inclusion maps.
    from .placement import contextual_binary

    return from_node(contextual_binary(operation, left, right))


def is_unbound(vector: Ket) -> bool:
    return vector._node is None


def bind_basis_vector(vector: Ket, space: Space, index: int) -> None:
    if not is_unbound(vector):
        raise SpaceError("ket already belongs to a space; use with_basis to change coordinates")
    object.__setattr__(vector, "_node", Expression("basis", (space.dim, index), None, space))


def real(value, what: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{what} must be real")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{what} must be finite")
    return value


def number(value) -> complex:
    if not isinstance(value, Number) or isinstance(value, bool):
        raise TypeError("a scalar coefficient must be numeric")
    value = complex(value)
    if not (isfinite(value.real) and isfinite(value.imag)):
        raise ValueError("scalar coefficient must be finite")
    return value


def _scalar(x):
    if isinstance(x, Scalar):
        return x
    if not isinstance(x, Number) or isinstance(x, bool):
        return NotImplemented
    return from_expression(None, None, "scalar", (number(x),))


def time_coefficient(function: Callable[[float], Number]) -> Scalar:
    """A scalar function of the solver time in microseconds."""
    if not callable(function):
        raise TypeError("time_coefficient requires a callable")
    return from_expression(None, None, "time", (function,))


def harmonic(omega: Real) -> Scalar:
    """The coefficient exp(i omega t), with omega in radians per microsecond."""
    omega = real(omega, "angular frequency")
    return _scalar(1) if omega == 0 else from_expression(None, None, "harmonic", (omega,))


def dag(value: _Linear) -> _Linear:
    if not isinstance(value, _Linear):
        raise TypeError("dag requires a quantum expression")
    expr = value.expression
    return from_expression(expr.target, expr.source, "dag", (expr,))
