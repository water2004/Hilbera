"""Typed linear expressions and scalar coefficients."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Number, Real
from typing import TYPE_CHECKING

from .expression import OPEN, Expression, is_endomorphism, number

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
        return _resolve(self.expression).source

    @property
    def target(self) -> Space | None:
        return _resolve(self.expression).target

    @property
    def expression(self) -> Expression:
        if self._node is None:
            raise SpaceError("unbound ket; assemble its HilbertSpace before using it in an expression")
        return self._node

    def __repr__(self) -> str:
        if self._node is None:
            return "Ket(unbound)"
        if self._node.source is OPEN:
            return "Operator(contextual)"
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
        return from_expression(expr.source, expr.target, "scale", (scalar.expression, expr), scoped=expr.scoped)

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


def _tensor(left: Expression, right: Expression) -> Expression:
    """Tensor two concrete maps, omitting scalar endpoints in the product."""
    def endpoint(a, b):
        return b if a is None else a if b is None else a & b

    return Expression("tensor", (left, right), endpoint(left.source, right.source),
                      endpoint(left.target, right.target))


class _Vector(_Linear):
    __slots__ = ()

    def __and__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return from_node(_tensor(self.expression, other.expression))

    def __or__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        left, right = self.expression, other.expression
        if isinstance(self, Ket):
            return from_expression(None, left.target | right.target, "stack_kets", (left, right))
        return from_expression(left.source | right.source, None, "stack_bras", (left, right))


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
        # Restore the node and any density positivity flag from symbolic pickles.
        slots = state if isinstance(state, dict) else {"_node": state[0]}
        node = slots["_node"]
        if "_placed_from" in slots:
            from .placement import _named_binding

            parent, axes = slots["_placed_from"]
            if isinstance(parent, Operator):
                node = _named_binding(parent.expression, node, axes)
        elif "_symbol" in slots:
            # Transitional pickles held the same physical address on the wrapper.
            from .expression import _Operand
            from dataclasses import replace

            node = replace(node, _operand=_Operand(slots["_symbol"], slots.get("_occurrence")))
        object.__setattr__(self, "_node", node)
        if "_positive_by_construction" in slots:
            object.__setattr__(self, "_positive_by_construction", slots["_positive_by_construction"])

    def __init__(self):
        raise TypeError("construct an Operator with algebra or operator(matrix, source=..., target=...)")

    def __pow__(self, exponent: int) -> Operator:
        if not isinstance(exponent, Integral) or isinstance(exponent, bool) or exponent < 0:
            raise ValueError("operator powers require a nonnegative integer")
        expr = self.expression
        if not is_endomorphism(expr):
            raise SpaceError("operator powers require the same source and target space")
        return from_expression(expr.source, expr.target, "power", (expr, int(exponent)), scoped=expr.scoped)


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
    if expr.source is None:
        cls = Scalar if expr.target is None else Ket
    else:
        cls = Bra if expr.target is None else Operator
    value = object.__new__(cls)
    object.__setattr__(value, "_node", expr)
    return value


def _resolve(expr):
    if expr.source is OPEN:
        from .placement import resolve_ambient

        return resolve_ambient(expr)
    return expr


def _binary(operation, left, right):
    from .placement import _bound_binary, contextual_binary

    if operation == "add":
        same = (left.source, left.target) == (right.source, right.target)
        source, target = left.source, left.target
    else:
        same = left.source == right.target
        source, target = right.source, left.target
    if same and left.source is not OPEN and right.source is not OPEN:
        if left.operation == right.operation and left.operation in ("lift", "sum"):
            node = _bound_binary(operation, left, right)
        else:
            node = Expression(operation, (left, right), source, target)
    else:
        node = contextual_binary(operation, left, right)
    if node.source is not OPEN and (left.scoped or right.scoped):
        node = node.with_scope()
    return from_node(node)


def is_unbound(vector: Ket) -> bool:
    return vector._node is None


def bind_basis_vector(vector: Ket, space: Space, index: int) -> None:
    if not is_unbound(vector):
        raise SpaceError("ket already belongs to a space; choose an explicit coordinate basis")
    object.__setattr__(vector, "_node", Expression("basis", (space.dim, index), None, space))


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
    return from_expression(None, None, "scalar", (number(x),))


def _scalar_binary(operation, left, right):
    left, right = _scalar(left), _scalar(right)
    if left is NotImplemented or right is NotImplemented:
        return NotImplemented
    return from_expression(None, None, operation, (left.expression, right.expression))


def _scalar_unary(operation, value):
    scalar = _scalar(value)
    if scalar is NotImplemented:
        raise TypeError(f"{operation} requires a number or a scalar expression")
    return from_expression(None, None, operation, (scalar.expression,))


# Absolute solver time in microseconds.
t: Scalar = from_expression(None, None, "time", ())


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


def abs(value: Number | Scalar) -> Scalar:
    """The magnitude of a scalar."""
    return _scalar_unary("abs", value)


def conjugate(value: Number | Scalar) -> Scalar:
    """The complex conjugate of a scalar."""
    return _scalar_unary("conj", value)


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
    if expr.source is OPEN:
        from .placement import _adjoint

        return from_node(_adjoint(expr))
    return from_expression(expr.target, expr.source, "dag", (expr,), scoped=expr.scoped)
