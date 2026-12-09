"""Physical Hilbert identities, canonical composites and coordinate bases."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import count
from math import prod
import os
from uuid import uuid4

from .space_base import Space, UNIT
from .linear import Ket, Operator, SpaceError, bind_basis_vector, from_expression, is_unbound


# The namespace prevents collisions with separately serialized declarations.
# This is an identity allocator, not a registry of declared or current systems.
_namespace = uuid4().hex
_declarations = count()
_SCHEMA = "hilbera.physical-space"
_SCHEMA_VERSION = 1


def _reset_forked_identity_allocator():
    # Fork inherits existing physical objects unchanged, but declarations made
    # afterwards must not reuse the parent's namespace and counter sequence.
    global _namespace, _declarations
    _namespace = uuid4().hex
    _declarations = count()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_forked_identity_allocator)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class HilbertSpace(Space):
    basis: tuple[Ket, ...]
    _identity: tuple[str, int]
    _hash: int = field(compare=False, repr=False)

    def __init__(self, *vectors: Ket):
        if not vectors or any(not isinstance(v, Ket) for v in vectors):
            raise TypeError("HilbertSpace requires ordinary Ket objects")
        if len(set(vectors)) != len(vectors):
            raise ValueError("a basis cannot contain the same ket twice")
        if any(not is_unbound(v) for v in vectors):
            raise SpaceError("ket already belongs to a space; use Basis(*vectors) to choose coordinates")
        object.__setattr__(self, "basis", vectors)
        object.__setattr__(self, "_identity", (_namespace, next(_declarations)))
        object.__setattr__(self, "_hash", hash((HilbertSpace, self._identity)))
        for i, v in enumerate(vectors):
            bind_basis_vector(v, self, i)

    def __getstate__(self):
        return (_SCHEMA, _SCHEMA_VERSION, self._identity, self.basis)

    def __setstate__(self, state):
        _check_schema(state, 4)
        _, _, identity, basis = state
        object.__setattr__(self, "_identity", identity)
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "_hash", hash((HilbertSpace, identity)))

    @property
    def dim(self):
        return len(self.basis)

    def __eq__(self, other):
        return self is other or (isinstance(other, HilbertSpace) and self._identity == other._identity)

    def __hash__(self):
        return self._hash

    def __repr__(self):
        namespace, declaration = self._identity
        return f"HilbertSpace(dim={self.dim}, identity={namespace[:8]}:{declaration})"


@dataclass(frozen=True, slots=True, init=False)
class TensorSpace(Space):
    """Independent simultaneous factors, independent of order and parentheses."""

    parts: tuple[Space, ...]
    _hash: int = field(compare=False, repr=False)

    def __init__(self, *spaces):
        parts = tuple(part for space in spaces for part in factors(space))
        if len(parts) < 2:
            raise ValueError("a tensor composite requires at least two non-unit factors")
        seen = set()
        for part in parts:
            current = identities(part)
            if seen.intersection(current):
                raise SpaceError("a tensor product cannot repeat a physical degree of freedom; declare an independent space")
            seen.update(current)
        object.__setattr__(self, "parts", tuple(sorted(parts, key=space_order)))
        object.__setattr__(self, "_hash", hash((type(self), self.parts)))

    def __hash__(self):
        return self._hash

    def __getstate__(self):
        return (_SCHEMA, _SCHEMA_VERSION, self.parts)

    def __setstate__(self, state):
        _check_schema(state, 3)
        self.__init__(*state[2])

    @property
    def dim(self):
        return prod(part.dim for part in self.parts)

    @property
    def _left(self):
        return self.parts[0]

    @property
    def _right(self):
        return _tail(self)


@dataclass(frozen=True, slots=True, init=False)
class SumSpace(Space):
    """Mutually exclusive sectors, without applying tensor distributivity."""

    parts: tuple[Space, ...]
    _hash: int = field(compare=False, repr=False)

    def __init__(self, *spaces):
        parts = tuple(part for space in spaces for part in sectors(space))
        if len(parts) < 2:
            raise ValueError("a direct sum requires at least two sectors")
        if len(set(parts)) != len(parts):
            raise SpaceError("a direct sum cannot repeat an identical sector; declare distinct sector identities")
        object.__setattr__(self, "parts", tuple(sorted(parts, key=space_order)))
        object.__setattr__(self, "_hash", hash((type(self), self.parts)))

    def __hash__(self):
        return self._hash

    def __getstate__(self):
        return (_SCHEMA, _SCHEMA_VERSION, self.parts)

    def __setstate__(self, state):
        _check_schema(state, 3)
        self.__init__(*state[2])

    @property
    def dim(self):
        return sum(part.dim for part in self.parts)

    @property
    def _left(self):
        return self.parts[0]

    @property
    def _right(self):
        return _tail(self)

    def inclusion(self, sector: Space) -> Operator:
        """The canonical inclusion of an identified sector or sub-sum."""
        require_space(sector)
        selected = sectors(sector)
        if not set(selected).issubset(self.parts):
            raise SpaceError("the selected sector is not a summand of this direct sum")
        offsets, offset = {}, 0
        for part in self.parts:
            offsets[part] = offset
            offset += part.dim
        rows = tuple(offsets[part] + i for part in selected for i in range(part.dim))
        if rows == tuple(range(rows[0], rows[0] + len(rows))):
            return from_expression(sector, self, "include", (self.dim, sector.dim, rows[0]), scoped=True)
        return from_expression(sector, self, "indices", (self.dim, sector.dim, rows), scoped=True)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Basis:
    """Explicit ordered orthonormal coordinates on one physical space."""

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


def _check_schema(state, length):
    if (not isinstance(state, tuple) or len(state) != length
            or state[:2] != (_SCHEMA, _SCHEMA_VERSION)):
        raise ValueError("unsupported serialized Hilbert-space schema; recreate physical spaces "
                         "and import coordinates with an explicit Basis")


def require_space(space):
    if not isinstance(space, Space):
        raise TypeError("expected a Hilbert space object")


def identity(space):
    require_space(space)
    if space is UNIT:
        return from_expression(UNIT, UNIT, "scalar", (1 + 0j,), scoped=True)
    return from_expression(space, space, "identity", (space.dim,), scoped=True)


def zero(space):
    require_space(space)
    if space is UNIT:
        return from_expression(UNIT, UNIT, "scalar", (0j,), scoped=True)
    return from_expression(space, space, "zero", (space.dim,), scoped=True)


@lru_cache(maxsize=512)
def factors(space):
    """Canonical numerical factor order; a direct sum is an indivisible factor."""
    require_space(space)
    if space is UNIT:
        return ()
    return space.parts if isinstance(space, TensorSpace) else (space,)


@lru_cache(maxsize=512)
def sectors(space):
    """Canonical numerical sector order, without distributing tensor products."""
    require_space(space)
    return space.parts if isinstance(space, SumSpace) else (space,)


@lru_cache(maxsize=1024)
def identities(space):
    """Primitive physical identities appearing in any sector of a space."""
    if space is UNIT:
        return frozenset()
    if isinstance(space, HilbertSpace):
        return frozenset((space._identity,))
    require_space(space)
    return frozenset(identity for part in space.parts for identity in identities(part))


@lru_cache(maxsize=1024)
def _structure_key(space):
    if space is UNIT:
        return (0,)
    if isinstance(space, HilbertSpace):
        return (1, space._identity)
    return (2 if isinstance(space, TensorSpace) else 3, tuple(_structure_key(part) for part in space.parts))


@lru_cache(maxsize=1024)
def space_order(space):
    """Stable default coordinates: declaration identities, then composition kind."""
    return tuple(sorted(identities(space))), _structure_key(space)


def tensor_product(*spaces):
    parts = tuple(part for space in spaces for part in factors(space))
    return UNIT if not parts else parts[0] if len(parts) == 1 else TensorSpace(*parts)


@lru_cache(maxsize=256)
def _tail(space):
    return space.parts[1] if len(space.parts) == 2 else type(space)(*space.parts[1:])


def _tensor_nodes(space, path=(), offset=0):
    """Private canonical binary traversal for structural lowering."""
    yield path, space, offset
    if isinstance(space, TensorSpace):
        yield from _tensor_nodes(space._left, (*path, 0), offset)
        yield from _tensor_nodes(space._right, (*path, 1), offset + len(factors(space._left)))
