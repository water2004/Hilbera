"""Typed linear expressions and scalar coefficients."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Number, Real
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from .. import _core
from .expression import OPEN, Expression, is_endomorphism, number, wrap_expression
from .space_base import UNIT

if TYPE_CHECKING:
    from .spaces import Space


SpaceError = _core.SpaceError
_typed_views = WeakValueDictionary()


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False, repr=False)
class _Linear:
    __array_ufunc__ = None
    _node: Expression | None

    @property
    def source(self) -> Space:
        return _resolve(self._expression).source

    @property
    def target(self) -> Space:
        return _resolve(self._expression).target

    @property
    def _expression(self) -> Expression:
        if self._node is None:
            raise SpaceError("declare this basis ket in a HilbertSpace before using it in an expression")
        return self._node

    def __repr__(self) -> str:
        if self._node is None:
            return "Ket()"
        if self._node.source is OPEN:
            return "Operator(joint space required)"
        return f"{type(self).__name__}({self.source!r} -> {self.target!r})"

    def __add__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return _binary("add", self._expression, other._expression)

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
        expr = self._expression
        return from_expression(expr.source, expr.target, "scale", (scalar._expression, expr), scoped=expr.scoped)

    __rmul__ = __mul__

    def __truediv__(self, divisor: Number | Scalar) -> _Linear:
        scalar = _scalar(divisor)
        if scalar is NotImplemented:
            return NotImplemented
        return self * from_expression(UNIT, UNIT, "reciprocal", (scalar._expression,))

    def __matmul__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return _binary("compose", self._expression, other._expression)


def _tensor(left: Expression, right: Expression) -> Expression:
    """Tensor existing native maps and retain their canonical endpoints."""
    return wrap_expression(_core.expression_tensor(left._native, right._native))


class _Vector(_Linear):
    __slots__ = ()

    def __and__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return from_node(_tensor(self._expression, other._expression).with_scope())

    def __or__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        left, right = self._expression, other._expression
        if isinstance(self, Ket):
            return from_expression(UNIT, left.target | right.target, "stack_kets", (left, right), scoped=True)
        return from_expression(left.source | right.source, UNIT, "stack_bras", (left, right), scoped=True)


class Ket(_Vector):
    __slots__ = ()

    def __init__(self):
        object.__setattr__(self, "_node", None)

    @property
    def space(self) -> Space:
        return self.target


class Bra(_Vector):
    __slots__ = ()

    def __init__(self):
        raise TypeError("construct a Bra with dag(ket)")

    @property
    def space(self) -> Space:
        return self.source


class Operator(_Linear):
    __slots__ = ()

    def __getstate__(self):
        return object.__getstate__(self)[1]

    def __setstate__(self, state):
        slots = state if isinstance(state, dict) else {"_node": state[0]}
        object.__setattr__(self, "_node", slots["_node"])

    def __init__(self):
        raise TypeError("construct an Operator with Dirac algebra or operator(entries, source=...)")

    def __pow__(self, exponent: int) -> Operator:
        if not isinstance(exponent, Integral) or isinstance(exponent, bool) or exponent < 0:
            raise ValueError("operator powers require a nonnegative integer")
        return from_node(wrap_expression(_core.expression_power(self._expression._native, int(exponent))))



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

    def __neg__(self) -> Scalar:
        return _scalar_unary("neg", self)

    def __mul__(self, other: Number | Scalar) -> Scalar:
        return _scalar_binary("mul", self, other)

    def __rmul__(self, other: Number | Scalar) -> Scalar:
        return _scalar_binary("mul", other, self)

    def __truediv__(self, other: Number | Scalar) -> Scalar:
        return _scalar_binary("div", self, other)

    def __rtruediv__(self, other: Number | Scalar) -> Scalar:
        return _scalar_binary("div", other, self)

    def __pow__(self, other: Number | Scalar) -> Scalar:
        return _scalar_binary("pow", self, other)

    def __rpow__(self, other: Number | Scalar) -> Scalar:
        return _scalar_binary("pow", other, self)

    def __abs__(self) -> Scalar:
        return _scalar_unary("abs", self)

    def conjugate(self) -> Scalar:
        """The complex conjugate of this scalar."""
        return _scalar_unary("conj", self)


def from_expression(source, target, operation: str, args: tuple, *, scoped=False):
    return from_node(Expression(operation, args, source, target, scoped))


def from_node(expr: Expression):
    if expr.source is UNIT:
        cls = Scalar if expr.target is UNIT else Ket
    else:
        cls = Bra if expr.target is UNIT else Operator
    key = cls, expr._native.id
    known = _typed_views.get(key)
    if known is not None:
        return known
    value = object.__new__(cls)
    object.__setattr__(value, "_node", expr)
    _typed_views[key] = value
    return value


def _resolve(expr):
    if expr.source is OPEN:
        from .placement import resolve_ambient

        return resolve_ambient(expr)
    return expr


def _binary(operation, left, right):
    return from_node(wrap_expression(_core.expression_binary(operation, left._native, right._native)))


def is_unbound(vector: Ket) -> bool:
    return vector._node is None


def bind_basis_vector(vector: Ket, space: Space, index: int) -> None:
    if not is_unbound(vector):
        raise SpaceError("ket already belongs to a space; choose an explicit coordinate basis")
    object.__setattr__(vector, "_node", Expression("basis", (space.dim, index), UNIT, space))
    _typed_views[Ket, vector._node._native.id] = vector


def real(value, what: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{what} must be real")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{what} must be finite")
    return value


def _scalar(x):
    if isinstance(x, Scalar):
        return x
    if not isinstance(x, Number) or isinstance(x, bool):
        return NotImplemented
    return from_expression(UNIT, UNIT, "scalar", (number(x),))


def _scalar_binary(operation, left, right):
    left, right = _scalar(left), _scalar(right)
    if left is NotImplemented or right is NotImplemented:
        return NotImplemented
    return from_expression(UNIT, UNIT, operation, (left._expression, right._expression))


def _scalar_unary(operation, value):
    scalar = _scalar(value)
    if scalar is NotImplemented:
        raise TypeError(f"{operation} requires a number or a scalar expression")
    return from_expression(UNIT, UNIT, operation, (scalar._expression,))


# Absolute solver time in microseconds.
t: Scalar = from_expression(UNIT, UNIT, "time", ())


def exp(value: Number | Scalar) -> Scalar:
    """The complex exponential of a scalar."""
    return _scalar_unary("exp", value)


def sin(value: Number | Scalar) -> Scalar:
    """The complex sine of a scalar."""
    return _scalar_unary("sin", value)


def cos(value: Number | Scalar) -> Scalar:
    """The complex cosine of a scalar."""
    return _scalar_unary("cos", value)


def sqrt(value: Number | Scalar) -> Scalar:
    """The principal complex square root of a scalar."""
    return _scalar_unary("sqrt", value)


def log(value: Number | Scalar) -> Scalar:
    """The principal complex natural logarithm of a scalar."""
    return _scalar_unary("log", value)


def time_coefficient(function: Callable[[float], Number]) -> Scalar:
    """A scalar function of the solver time in microseconds."""
    if not callable(function):
        raise TypeError("time_coefficient requires a callable")
    return from_expression(UNIT, UNIT, "time", (function,))


def harmonic(omega: Real) -> Scalar:
    """The coefficient exp(i omega t), with omega in radians per microsecond."""
    omega = real(omega, "angular frequency")
    return _scalar(1) if omega == 0 else from_expression(UNIT, UNIT, "harmonic", (omega,))


def dag(value: _Linear) -> _Linear:
    if not isinstance(value, _Linear):
        raise TypeError("dag requires a quantum expression")
    expr = value._expression
    if expr.source is OPEN:
        return from_node(wrap_expression(_core.expression_adjoint(expr._native)))
    return from_expression(expr.target, expr.source, "dag", (expr,), scoped=expr.scoped)
