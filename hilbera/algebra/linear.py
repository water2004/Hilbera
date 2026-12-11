"""Typed linear expressions and scalar coefficients."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Number, Real
from typing import TYPE_CHECKING
from weakref import ref

from .. import _core
from .expression import OPEN, Expression, _endpoint, is_endomorphism, number, wrap_expression
from .space_base import UNIT

if TYPE_CHECKING:
    from .spaces import Space


SpaceError = _core.SpaceError


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False, repr=False)
class _Linear:
    __array_ufunc__ = None
    _node: _core.NativeExpression | Expression | None

    @property
    def source(self) -> Space:
        return _resolve(self._expression).source

    @property
    def target(self) -> Space:
        return _resolve(self._expression).target

    @property
    def _expression(self) -> Expression:
        node = self._node
        if node is None:
            raise SpaceError("declare this basis ket in a HilbertSpace before using it in an expression")
        if isinstance(node, Expression):
            return node
        # Mathematics already exists in Native. Create its language inspection
        # view only if an adapter requests it, then retain that same view.
        expression = wrap_expression(node)
        object.__setattr__(self, "_node", expression)
        return expression

    @property
    def _native_expression(self):
        node = self._node
        if node is None:
            raise SpaceError("declare this basis ket in a HilbertSpace before using it in an expression")
        return node._native if isinstance(node, Expression) else node

    def __getstate__(self):
        return [None if self._node is None else self._expression]

    def __setstate__(self, state):
        node = state["_node"] if isinstance(state, dict) else state[0]
        object.__setattr__(self, "_node", node)
        if node is not None and type(self) in _LINEAR_KINDS:
            native = self._native_expression
            previous = getattr(native, "_linear_view", None)
            if previous is None or previous() is None:
                native._linear_view = ref(self)

    def __repr__(self) -> str:
        if self._node is None:
            return "Ket()"
        if self._native_expression.open:
            return "Operator(joint space required)"
        return f"{type(self).__name__}({self.source!r} -> {self.target!r})"

    def __add__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return _binary("add", self._native_expression, other._native_expression)

    def __sub__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return self + (-other)

    def __neg__(self) -> _Linear:
        return -1 * self

    def __mul__(self, coefficient: Number | Scalar) -> _Linear:
        scalar = _coefficient(coefficient)
        if scalar is NotImplemented:
            return NotImplemented
        return from_native(_core.expression_scale(self._native_expression, scalar))

    __rmul__ = __mul__

    def __truediv__(self, divisor: Number | Scalar) -> _Linear:
        scalar = _coefficient(divisor)
        if scalar is NotImplemented:
            return NotImplemented
        return from_native(_core.expression_scale(self._native_expression, scalar, True))

    def __matmul__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        return _binary("compose", self._native_expression, other._native_expression)


class _Vector(_Linear):
    __slots__ = ()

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
        state = object.__getstate__(self)[1]
        state["_node"] = self._expression
        return state

    def __setstate__(self, state):
        _Linear.__setstate__(self, state)

    def __init__(self):
        raise TypeError("construct an Operator with Dirac algebra or operator(entries, source=...)")

    def __pow__(self, exponent: int) -> Operator:
        if not isinstance(exponent, Integral) or isinstance(exponent, bool) or exponent < 0:
            raise ValueError("operator powers require a nonnegative integer")
        return from_native(_core.expression_power(self._native_expression, int(exponent)))



class Scalar(_Linear):
    __slots__ = ()

    def __init__(self):
        raise TypeError("scalar expressions arise from algebra, such as dag(psi) @ psi")

    def __add__(self, other: Number | Scalar) -> Scalar:
        if isinstance(other, _Linear):
            return super().__add__(other)
        return _scalar_binary("add", self, other)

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


_LINEAR_KINDS = (Operator, Ket, Bra, Scalar)
# The final entry is loaded lazily to respect states.py's dependency on the
# linear classes. Cache only the language class, never a mathematical result.
_WRAPPER_KINDS = [*_LINEAR_KINDS, None]


def from_expression(source, target, operation: str, args: tuple, *, scoped=False):
    return from_native(_core.make_expression(operation, args, _endpoint(source), _endpoint(target), scoped))


def from_node(expr: Expression):
    value = from_native(expr._native)
    object.__setattr__(value, "_node", expr)
    return value


def from_native(native):
    reference = getattr(native, "_linear_view", None)
    known = reference() if reference is not None else None
    if known is not None:
        return known
    cls = _WRAPPER_KINDS[native._wrapper_kind]
    if cls is None:
        from .states import DensityOperator
        _WRAPPER_KINDS[4] = cls = DensityOperator
    value = object.__new__(cls)
    object.__setattr__(value, "_node", native)
    # This weak language alias cannot retain the public wrapper or its model.
    # Nanobind reuses a live Native wrapper for the same shared native root.
    native._linear_view = ref(value)
    return value


def _resolve(expr):
    if expr._native.open:
        from .placement import resolve_ambient

        return resolve_ambient(expr)
    return expr


def _binary(operation, left, right):
    return from_native(_core.expression_binary(operation, left, right))


def is_unbound(vector: Ket) -> bool:
    return vector._node is None


def bind_basis_vectors(vectors, space: Space, nodes=None) -> None:
    if nodes is None:
        nodes = _core.expression_basis(space._native)
    # Native preparation releases the GIL. A competing declaration may have
    # bound a supplied Ket meanwhile; do not overwrite that physical identity.
    if any(not is_unbound(vector) for vector in vectors):
        raise SpaceError("ket already belongs to a space; choose an explicit coordinate basis")
    for vector, native in zip(vectors, nodes, strict=True):
        object.__setattr__(vector, "_node", native)
        native._linear_view = ref(vector)


def real(value, what: str) -> float:
    if type(value) not in (int, float) and (not isinstance(value, Real) or isinstance(value, bool)):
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


def _coefficient(value):
    """Convert a coefficient without creating a temporary public Scalar view."""
    if isinstance(value, Scalar):
        return value._native_expression
    if type(value) in (int, float, complex) or isinstance(value, Number) and not isinstance(value, bool):
        return number(value)
    return NotImplemented


def _scalar_binary(operation, left, right):
    left, right = _coefficient(left), _coefficient(right)
    if left is NotImplemented or right is NotImplemented:
        return NotImplemented
    return from_native(_core.expression_scalar(operation, left, right))


def _scalar_unary(operation, value):
    scalar = _coefficient(value)
    if scalar is NotImplemented:
        raise TypeError(f"{operation} requires a number or a scalar expression")
    return from_native(_core.expression_scalar(operation, scalar))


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


def piecewise(*intervals, default=0) -> Scalar:
    """A scalar on disjoint half-open absolute-time intervals.

    Each positional argument is ``(start, end, value)`` in microseconds.
    ``value`` and ``default`` are numbers or symbolic Scalars; outside the
    supplied intervals the default applies. Adjacent intervals are allowed,
    overlapping or nonfinite endpoints are rejected. Native evolution discovers
    the boundaries and retains each local expression's time dependence.
    """
    bounds, values = [], []
    for interval in intervals:
        if isinstance(interval, (str, bytes)):
            raise TypeError("piecewise intervals must be (start, end, value)")
        try:
            start, end, value = interval
        except (ValueError, TypeError) as error:
            raise TypeError("piecewise intervals must be (start, end, value)") from error
        bounds.append((real(start, "interval start"), real(end, "interval end")))
        coefficient = _coefficient(value)
        if coefficient is NotImplemented:
            raise TypeError("piecewise values must be numbers or scalar expressions")
        values.append(coefficient)
    fallback = _coefficient(default)
    if fallback is NotImplemented:
        raise TypeError("piecewise default must be a number or scalar expression")
    return from_native(_core.expression_piecewise(bounds, tuple(values), fallback))


def dag(value: _Linear) -> _Linear:
    if not isinstance(value, _Linear):
        raise TypeError("dag requires a quantum expression")
    return from_native(_core.expression_dagger(value._native_expression))
