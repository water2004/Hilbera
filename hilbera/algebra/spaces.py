"""Hilbert spaces, coordinate bases, and explicit structural maps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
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


@dataclass(frozen=True, slots=True, eq=False, init=False)
class HilbertSpace(Space):
    basis: tuple[Ket, ...]

    def __init__(self, *vectors: Ket):
        if not vectors or any(not isinstance(v, Ket) for v in vectors):
            raise TypeError("HilbertSpace requires ordinary Ket objects")
        if len(set(vectors)) != len(vectors):
            raise ValueError("a basis cannot contain the same ket twice")
        if any(not is_unbound(v) for v in vectors):
            raise SpaceError("ket already belongs to a space; use Basis(*vectors) to choose coordinates")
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
    left: Space
    right: Space

    def __post_init__(self) -> None:
        require_space(self.left)
        require_space(self.right)

    @property
    def dim(self) -> int:
        return self.left.dim + self.right.dim

    def inclusion(self, index: int) -> Operator:
        """Include the left (0) or right (1) summand into this direct sum."""
        if not isinstance(index, Integral) or isinstance(index, bool) or index not in (0, 1):
            raise ValueError("direct-sum inclusion requires a sector index of 0 or 1")
        source, offset = (self.left, 0) if index == 0 else (self.right, self.left.dim)
        return from_expression(source, self, "include", (self.dim, source.dim, offset))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Basis:
    """Ordered coordinates on an existing space. Orthonormality is checked at export."""

    space: Space
    vectors: tuple[Ket, ...]

    def __init__(self, *vectors: Ket):
        if not vectors or any(not isinstance(v, Ket) for v in vectors):
            raise TypeError("Basis requires kets from one declared space")
        space = vectors[0].space
        if any(v.space != space for v in vectors[1:]):
            raise SpaceError("all basis kets must belong to the same declared space")
        if len(vectors) != space.dim:
            raise ValueError("a coordinate basis needs one ket per dimension")
        object.__setattr__(self, "space", space)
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


@lru_cache(maxsize=256)
def factors(space: Space) -> tuple[Space, ...]:
    """Tensor leaves in declared order, with each direct sum kept whole."""
    if isinstance(space, TensorSpace):
        return factors(space.left) + factors(space.right)
    return (space,)


def _tensor_nodes(space, path=(), offset=0):
    """Traverse tensor subtrees with their paths and first leaf positions."""
    yield path, space, offset
    if isinstance(space, TensorSpace):
        yield from _tensor_nodes(space.left, (*path, 0), offset)
        yield from _tensor_nodes(space.right, (*path, 1), offset + len(factors(space.left)))


def _replace_tensor_subtree(space, path, replacement):
    """Replace a resolved subtree, or remove it when replacement is None."""
    if not path:
        return replacement
    side, *rest = path
    if side == 0:
        left = _replace_tensor_subtree(space.left, rest, replacement)
        return space.right if left is None else left & space.right
    right = _replace_tensor_subtree(space.right, rest, replacement)
    return space.left if right is None else space.left & right


def reorder(source: Space, target: Space, *, order: tuple[int, ...] | None = None) -> Operator:
    """Map tensor leaves to target grouping, with source indices in target order.

    With no order, only the grouping can change. Direct sums are indivisible leaves.
    """
    require_space(source)
    require_space(target)
    leaves = factors(source)
    positions = tuple(range(len(leaves)))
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
    if tuple(leaves[i] for i in order) != factors(target):
        raise SpaceError("reorder requires exact tensor factors in the specified order")
    return from_expression(source, target, "reorder", (tuple(factor.dim for factor in leaves), order))


def swap(left: Space, right: Space) -> Operator:
    """Explicitly map left & right to right & left."""
    require_space(left)
    require_space(right)
    split = len(factors(left))
    count = split + len(factors(right))
    return reorder(left & right, right & left, order=(*range(split, count), *range(split)))
