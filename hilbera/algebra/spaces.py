"""Hilbert spaces, coordinate bases, and explicit structural maps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from numbers import Integral

from .linear import Ket, Operator, SpaceError, bind_basis_vector, from_expression, is_unbound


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
        if any(not is_unbound(v) for v in vectors):
            raise SpaceError("ket already belongs to a space; use with_basis to change coordinates")
        object.__setattr__(self, "basis", vectors)
        for i, v in enumerate(vectors):
            bind_basis_vector(v, self, i)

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
        require_space(self.left)
        require_space(self.right)

    @property
    def dim(self) -> int:
        return self.left.dim * self.right.dim


@dataclass(frozen=True, slots=True)
class SumSpace(Space):
    left_space: Space
    right_space: Space

    def __post_init__(self) -> None:
        require_space(self.left_space)
        require_space(self.right_space)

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
        return from_expression(source, self, "include", (self.dim, source.dim, offset))


@dataclass(frozen=True, slots=True, eq=False)
class Basis:
    space: Space
    vectors: tuple[Ket, ...]

    def __post_init__(self) -> None:
        require_space(self.space)
        vectors = tuple(self.vectors)
        if len(vectors) != self.space.dim:
            raise ValueError("a coordinate basis needs one ket per dimension")
        if any(not isinstance(v, Ket) or v.space != self.space for v in vectors):
            raise SpaceError("all basis kets must belong to the same declared space")
        object.__setattr__(self, "vectors", vectors)


def require_space(space: Space) -> None:
    if not isinstance(space, Space):
        raise TypeError("expected a Hilbert space object")


def identity(space: Space) -> Operator:
    require_space(space)
    return from_expression(space, space, "identity", (space.dim,))


def zero(space: Space) -> Operator:
    require_space(space)
    return from_expression(space, space, "zero", (space.dim,))


def _tensor_factors(space: Space) -> Iterator[Space]:
    if isinstance(space, TensorSpace):
        yield from _tensor_factors(space.left)
        yield from _tensor_factors(space.right)
    else:
        yield space


def reorder(source: Space, target: Space, *, order: tuple[int, ...] | None = None) -> Operator:
    """Map tensor leaves to target grouping, with source indices in target order.

    With no order, only the grouping can change. Direct sums are indivisible leaves.
    """
    require_space(source)
    require_space(target)
    factors = tuple(_tensor_factors(source))
    positions = tuple(range(len(factors)))
    if order is None:
        order = positions
    elif not isinstance(order, tuple):
        raise TypeError("order must be a tuple of source factor indices")
    elif (
        len(order) != len(positions)
        or any(not isinstance(i, Integral) or isinstance(i, bool) for i in order)
        or set(order) != set(positions)
    ):
        raise ValueError("order must be a permutation of the source factor indices")
    else:
        order = tuple(map(int, order))
    if tuple(factors[i] for i in order) != tuple(_tensor_factors(target)):
        raise SpaceError("reorder requires exact tensor factors in the specified order")
    return from_expression(source, target, "reorder", (tuple(factor.dim for factor in factors), order))


def swap(left: Space, right: Space) -> Operator:
    """Explicitly map left & right to right & left."""
    require_space(left)
    require_space(right)
    split = sum(1 for _ in _tensor_factors(left))
    count = split + sum(1 for _ in _tensor_factors(right))
    return reorder(left & right, right & left, order=(*range(split, count), *range(split)))
