"""Strict finite-dimensional Hilbert-space expressions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Number

import numpy as np
from numpy.typing import ArrayLike, NDArray


class SpaceError(TypeError):
    """The operands do not have the required Hilbert spaces."""


class Space(ABC):
    __slots__ = ()

    @property
    @abstractmethod
    def dim(self) -> int:
        raise NotImplementedError

    def __and__(self, other: Space) -> TensorSpace:
        if not isinstance(other, Space):
            return NotImplemented
        return TensorSpace(self, other)

    def __or__(self, other: Space) -> SumSpace:
        if not isinstance(other, Space):
            return NotImplemented
        return SumSpace(self, other)

    def with_basis(self, *vectors: Ket) -> Basis:
        return Basis(self, vectors)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class HilbertSpace(Space):
    basis: tuple[Ket, ...]

    def __init__(self, *vectors: Ket):
        if not vectors or any(not isinstance(v, Ket) for v in vectors):
            raise TypeError("HilbertSpace requires ordinary Ket objects")
        if len(set(vectors)) != len(vectors):
            raise ValueError("a basis cannot contain the same ket twice")
        if any(v._node is not None for v in vectors):
            raise SpaceError("ket already belongs to a space; use with_basis to change coordinates")
        object.__setattr__(self, "basis", vectors)
        for i, v in enumerate(vectors):
            object.__setattr__(v, "_node", Expression("basis", (len(vectors), i), None, self))

    @property
    def dim(self) -> int:
        return len(self.basis)

    def __repr__(self) -> str:
        return f"HilbertSpace(dim={self.dim}, id={id(self):#x})"


@dataclass(frozen=True, slots=True)
class TensorSpace(Space):
    left: Space
    right: Space

    def __post_init__(self) -> None:
        _require_space(self.left)
        _require_space(self.right)

    @property
    def dim(self) -> int:
        return self.left.dim * self.right.dim


@dataclass(frozen=True, slots=True)
class SumSpace(Space):
    left_space: Space
    right_space: Space

    def __post_init__(self) -> None:
        _require_space(self.left_space)
        _require_space(self.right_space)

    @property
    def dim(self) -> int:
        return self.left_space.dim + self.right_space.dim

    @property
    def left(self) -> Operator:
        return self._include(self.left_space, 0)

    @property
    def right(self) -> Operator:
        return self._include(self.right_space, self.left_space.dim)

    def _include(self, source: Space, offset: int) -> Operator:
        return _linear(source, self, "include", (self.dim, source.dim, offset))


@dataclass(frozen=True, slots=True, eq=False)
class Expression:
    """A typed expression node. None is a scalar endpoint, not a Hilbert space."""

    operation: str
    args: tuple
    source: Space | None
    target: Space | None


@dataclass(frozen=True, slots=True, eq=False, init=False, repr=False)
class _Linear:
    __array_ufunc__ = None
    _node: Expression | None

    @property
    def source(self) -> Space | None:
        return self.expression.source

    @property
    def target(self) -> Space | None:
        return self.expression.target

    @property
    def expression(self) -> Expression:
        if self._node is None:
            raise SpaceError("unbound ket; assemble its HilbertSpace before using it in an expression")
        return self._node

    def __repr__(self) -> str:
        if self._node is None:
            return "Ket(unbound)"
        return f"{type(self).__name__}({self.source!r} -> {self.target!r})"

    def __add__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        if (self.source, self.target) != (other.source, other.target):
            raise SpaceError(f"addition requires the same source and target: {self!r}, {other!r}")
        return _linear(self.source, self.target, "add", (self.expression, other.expression))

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
        return _linear(self.source, self.target, "scale", (scalar.expression, self.expression))

    __rmul__ = __mul__

    def __truediv__(self, divisor: Number | Scalar) -> _Linear:
        scalar = _scalar(divisor)
        if scalar is NotImplemented:
            return NotImplemented
        return self * _linear(None, None, "reciprocal", (scalar.expression,))

    def __matmul__(self, other: _Linear) -> _Linear:
        if not isinstance(other, _Linear):
            return NotImplemented
        if isinstance(self, Scalar) or isinstance(other, Scalar):
            raise SpaceError("use * for scalar multiplication")
        if self.source != other.target:
            raise SpaceError(f"composition requires the intermediate spaces to match: {self!r} @ {other!r}")
        return _linear(other.source, self.target, "compose", (self.expression, other.expression))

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

            return _linear(factor(self.source, other.source), factor(self.target, other.target),
                           operation, (self.expression, other.expression))
        if not both_operators and type(self) is not type(other):
            raise SpaceError("direct sum requires two kets, two bras, or two operators")
        source, target = self.source, self.target
        operation = "stack_kets" if source is None else "stack_bras" if target is None else "sum"
        return _linear(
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
        if self.source != self.target:
            raise SpaceError("operator powers require the same source and target space")
        return _linear(self.source, self.target, "power", (self.expression, int(exponent)))


class DensityOperator(Operator):
    """A density on one space, with trace-one and positivity required at use."""

    __slots__ = ()

    def __init__(self):
        raise TypeError("construct a density with density(ket_or_operator)")

    @property
    def space(self) -> Space:
        return self.target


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


def _linear(source: Space | None, target: Space | None, operation: str, args: tuple):
    if source is None:
        cls = Scalar if target is None else Ket
    else:
        cls = Bra if target is None else Operator
    value = object.__new__(cls)
    object.__setattr__(value, "_node", Expression(operation, args, source, target))
    return value


def _require_space(space: Space) -> None:
    if not isinstance(space, Space):
        raise TypeError("expected a Hilbert space object")


def _scalar(x):
    if isinstance(x, Scalar):
        return x
    if not isinstance(x, Number) or isinstance(x, (bool, np.bool_)):
        return NotImplemented
    value = complex(x)
    if not np.isfinite(value):
        raise ValueError("scalar coefficient must be finite")
    return _linear(None, None, "scalar", (value,))


def _frozen_array(data: ArrayLike) -> NDArray[np.complex128]:
    array = np.asarray(data)
    if array.dtype.kind not in "iufc":
        raise TypeError("matrix entries must be numeric")
    array = array.astype(np.complex128, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("matrix entries must be finite")
    return np.frombuffer(array.tobytes(), dtype=np.complex128).reshape(array.shape)


def ket(space: Space, coordinates: ArrayLike) -> Ket:
    """Import a ket in the declared basis of space, without normalization."""
    _require_space(space)
    array = np.asarray(coordinates)
    if array.shape != (space.dim,):
        raise ValueError(f"expected ket coordinates of shape {(space.dim,)}, got {array.shape}")
    return _linear(None, space, "array", (_frozen_array(array[:, None]),))


def operator(entries: ArrayLike, *, source: Space, target: Space) -> Operator:
    """Import a matrix with explicit domain and codomain, in their declared bases."""
    _require_space(source)
    _require_space(target)
    array = np.asarray(entries)
    expected = (target.dim, source.dim)
    if array.shape != expected:
        raise ValueError(f"expected operator matrix of shape {expected}, got {array.shape}")
    return _linear(source, target, "array", (_frozen_array(array),))


def density(state: Ket | Operator) -> DensityOperator:
    """Declare a density without changing its trace, positivity, or Hilbert space."""
    if isinstance(state, DensityOperator):
        return state
    if isinstance(state, Ket):
        state = state @ dag(state)
    if not isinstance(state, Operator) or state.source != state.target:
        raise SpaceError("a density requires an endomorphism on one declared space")
    result = object.__new__(DensityOperator)
    object.__setattr__(result, "_node", state.expression)
    return result


def time_coefficient(function: Callable[[float], Number]) -> Scalar:
    """A scalar function of the solver time in microseconds."""
    if not callable(function):
        raise TypeError("time_coefficient requires a callable")
    return _linear(None, None, "time", (function,))


def dag(value: _Linear) -> _Linear:
    if not isinstance(value, _Linear):
        raise TypeError("dag requires a quantum expression")
    return _linear(value.target, value.source, "dag", (value.expression,))


def identity(space: Space) -> Operator:
    _require_space(space)
    return _linear(space, space, "identity", (space.dim,))


def zero(space: Space) -> Operator:
    _require_space(space)
    return _linear(space, space, "zero", (space.dim,))


def swap(left: Space, right: Space) -> Operator:
    """Explicitly map left & right to right & left."""
    _require_space(left)
    _require_space(right)
    return _linear(left & right, right & left, "swap", (left.dim, right.dim))


@dataclass(frozen=True, slots=True, eq=False)
class Basis:
    space: Space
    vectors: tuple[Ket, ...]

    def __post_init__(self) -> None:
        _require_space(self.space)
        vectors = tuple(self.vectors)
        if len(vectors) != self.space.dim:
            raise ValueError("a coordinate basis needs one ket per dimension")
        if any(not isinstance(v, Ket) or v.space != self.space for v in vectors):
            raise SpaceError("all basis kets must belong to the same declared space")
        object.__setattr__(self, "vectors", vectors)
