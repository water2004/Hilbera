"""Physical Hilbert identities, canonical composites and coordinate bases."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import count
import os
from uuid import uuid4

from .space_base import Space, UNIT
from . import configurations as configs
from .linear import Ket, Operator, SpaceError, bind_basis_vector, from_expression, is_unbound


# The namespace prevents collisions with separately serialized declarations.
# This is an identity allocator, not a registry of declared or current systems.
_namespace = uuid4().hex
_declarations = count()
_SCHEMA = "hilbera.physical-space"
_SCHEMA_VERSION = 2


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
    _family: object = field(compare=False, repr=False)

    def __init__(self, *vectors: Ket):
        if not vectors or any(not isinstance(v, Ket) for v in vectors):
            raise TypeError("HilbertSpace requires ordinary Ket objects")
        if len(set(vectors)) != len(vectors):
            raise ValueError("a basis cannot contain the same ket twice")
        if any(not is_unbound(v) for v in vectors):
            raise SpaceError("ket already belongs to a space; use Basis(*vectors) to choose coordinates")
        object.__setattr__(self, "basis", vectors)
        object.__setattr__(self, "_identity", (_namespace, next(_declarations)))
        object.__setattr__(self, "_family", configs.atom(self._identity))
        object.__setattr__(self, "_hash", hash(self._family))
        for i, v in enumerate(vectors):
            bind_basis_vector(v, self, i)

    def __getstate__(self):
        return (_SCHEMA, _SCHEMA_VERSION, self._identity, self.basis)

    def __setstate__(self, state):
        _check_schema(state, 4)
        _, _, identity, basis = state
        object.__setattr__(self, "_identity", identity)
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "_family", configs.atom(identity))
        object.__setattr__(self, "_hash", hash(self._family))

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


@dataclass(frozen=True, slots=True, eq=False, init=False)
class _CompositeSpace(Space):
    """Canonical execution view of one configuration family."""

    parts: tuple[Space, ...]
    _family: object = field(compare=False, repr=False)
    _atoms: tuple[HilbertSpace, ...] = field(compare=False, repr=False)
    _dim: int = field(compare=False, repr=False)
    _hash: int = field(compare=False, repr=False)

    def __init__(self, *spaces):
        # Public constructors delegate to from_family in __new__.
        pass

    @property
    def dim(self):
        return self._dim

    def __eq__(self, other):
        return self is other or isinstance(other, Space) and family(self) == family(other)

    def __hash__(self):
        return self._hash

    def __getstate__(self):
        return (_SCHEMA, _SCHEMA_VERSION, self.parts)

    def __setstate__(self, state):
        _check_schema(state, 3)
        value = type(self)(*state[2])
        if type(value) is not type(self):
            raise ValueError("serialized Hilbert-space schema has a noncanonical execution view")
        for name in ("parts", "_family", "_atoms", "_dim", "_hash"):
            object.__setattr__(self, name, getattr(value, name))

class TensorSpace(_CompositeSpace):
    """Independent Cartesian factors in canonical numerical order."""
    __slots__ = ()

    def __new__(cls, *spaces):
        if not spaces:  # Pickle allocates before restoring versioned state.
            return object.__new__(cls)
        if len(spaces) < 2:
            raise ValueError("a tensor composite requires at least two non-unit factors")
        return tensor_product(*spaces)


class SumSpace(_CompositeSpace):
    """Canonical disjoint configuration decomposition, with full coherences."""
    __slots__ = ()

    def __new__(cls, *spaces):
        if not spaces:  # Pickle allocates before restoring versioned state.
            return object.__new__(cls)
        if len(spaces) < 2:
            raise ValueError("a direct sum requires at least two sectors")
        root = configs.ZERO
        for space in spaces:
            require_space(space)
            if configs.intersection(root, family(space)) != configs.ZERO:
                raise SpaceError("a direct sum cannot repeat an identical physical configuration; declare distinct sector identities")
            root = configs.union(root, family(space))
        return from_family(root, _merge_atoms(spaces))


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


def family(space):
    """The sole physical identity of a space: its exact configuration family."""
    require_space(space)
    return configs.ONE if space is UNIT else space._family


def atoms(space):
    require_space(space)
    return () if space is UNIT else (space,) if isinstance(space, HilbertSpace) else space._atoms


def _merge_atoms(spaces):
    declarations = {atom._identity: atom for space in spaces for atom in atoms(space)}
    return tuple(declarations[key] for key in sorted(declarations))


def from_family(root, declarations):
    """Recover the canonical compact execution view of a nonempty family."""
    if root == configs.ZERO:
        return None
    metadata = {atom._identity: atom for atom in declarations if atom._identity in configs.support(root)}
    declarations = tuple(metadata[key] for key in sorted(metadata))
    if configs.support(root) != frozenset(atom._identity for atom in declarations):
        raise ValueError("configuration family is missing primitive-space metadata")
    return _from_family(root, declarations)


@lru_cache(maxsize=2048)
def _from_family(root, declarations):
    if root == configs.ONE:
        return UNIT
    by_id = {atom._identity: atom for atom in declarations}
    memo = {configs.ONE: UNIT}

    def view(current):
        if current in memo:
            return memo[current]
        if isinstance(current, configs.Decision) and current.low == configs.ZERO and current.high == configs.ONE:
            value = by_id[current.variable]
        else:
            independent = configs.factor_roots(current)
            if len(independent) > 1:
                kind, parts = TensorSpace, tuple(view(part) for part in independent)
            else:
                low = view(current.low) if current.low != configs.ZERO else None
                high = view(configs.product(configs.atom(current.variable), current.high))
                # A non-atomic irreducible factor has a nonempty low branch.
                # Factoring happens before this disjoint numerical decomposition.
                pieces = (*sectors(low), high)
                kind, parts = SumSpace, tuple(sorted(pieces, key=space_order))
            value = object.__new__(kind)
            own_atoms = tuple(atom for atom in declarations if atom._identity in configs.support(current))
            object.__setattr__(value, "parts", parts)
            object.__setattr__(value, "_family", current)
            object.__setattr__(value, "_atoms", own_atoms)
            object.__setattr__(value, "_dim", (sum(part.dim for part in parts) if kind is SumSpace
                                               else _dimension_product(parts)))
            object.__setattr__(value, "_hash", hash(current))
        memo[current] = value
        return value

    return view(root)


def _dimension_product(parts):
    result = 1
    for part in parts:
        result *= part.dim
    return result


@lru_cache(maxsize=512)
def factors(space):
    """Maximal independent Cartesian factors, in canonical numerical order."""
    require_space(space)
    return () if space is UNIT else space.parts if isinstance(space, TensorSpace) else (space,)


@lru_cache(maxsize=512)
def sectors(space):
    """Compact canonical disjoint decomposition; tensor factors stay factored."""
    require_space(space)
    return space.parts if isinstance(space, SumSpace) else (space,)


def identities(space):
    return configs.support(family(space))


def _structure_key(space):
    return configs.structure_key(family(space))


@lru_cache(maxsize=1024)
def space_order(space):
    """Persistent identities followed by the exact canonical family structure."""
    return tuple(sorted(identities(space))), _structure_key(space)


def tensor_product(*spaces):
    root, seen = configs.ONE, set()
    for space in spaces:
        require_space(space)
        current = identities(space)
        if seen.intersection(current):
            raise SpaceError("a tensor product cannot repeat a physical degree of freedom; declare an independent space")
        seen.update(current)
        root = configs.product(root, family(space))
    return from_family(root, _merge_atoms(spaces))


def is_subspace(local, ambient):
    """Configuration inclusion, without implicit tensor spectator extension."""
    return configs.difference(family(local), family(ambient)) == configs.ZERO


def intersection_space(left, right):
    return from_family(configs.intersection(family(left), family(right)), _merge_atoms((left, right)))


def difference_space(left, right):
    return from_family(configs.difference(family(left), family(right)), atoms(left))


@lru_cache(maxsize=1024)
def tensor_quotient(space, over):
    """Return R exactly when space = over & R with independent identities."""
    if not identities(over).issubset(identities(space)):
        return None
    remainder = configs.project(family(space), identities(space) - identities(over))
    if configs.product(family(over), remainder) != family(space):
        return None
    return from_family(remainder, atoms(space))


@lru_cache(maxsize=1024)
def context_spaces(local, ambient, active_ids):
    """Complete and partially present local endpoints, indexed by spectators.

    A complete context contains every configuration of local. A touched but
    incomplete context is returned separately, so callers cannot silently
    compress a declared local map to only some of its endpoint configurations.
    """
    active_ids = frozenset(active_ids)
    if not identities(local).issubset(active_ids):
        raise ValueError("local endpoint identities must belong to the active support")
    spectator_ids = identities(ambient) - active_ids
    candidates = configs.project(family(ambient), spectator_ids)
    required = configs.product(family(local), candidates)
    missing = configs.difference(required, family(ambient))
    bad = configs.project(missing, spectator_ids)
    complete = configs.difference(candidates, bad)
    touched = configs.project(configs.intersection(family(ambient), required), spectator_ids)
    partial = configs.difference(touched, complete)
    return (from_family(complete, atoms(ambient)), from_family(partial, atoms(ambient)))


def common_contexts(local, ambient, active_ids):
    complete, partial = context_spaces(local, ambient, frozenset(active_ids))
    if partial is not None:
        raise SpaceError("the system contains only part of a declared local endpoint; use an explicit projection or complete endpoints")
    return complete


def coordinate_at(space, index):
    """Physical basis labels at one canonical coordinate; no global basis list."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= space.dim:
        raise IndexError("Hilbert coordinate index is outside the space")
    if space is UNIT:
        return ()
    if isinstance(space, HilbertSpace):
        return ((space._identity, index),)
    if isinstance(space, SumSpace):
        for part in space.parts:
            if index < part.dim:
                return coordinate_at(part, index)
            index -= part.dim
        raise AssertionError("invalid sum coordinate")
    labels = []
    for part in reversed(space.parts):
        index, local = divmod(index, part.dim)
        labels.extend(coordinate_at(part, local))
    return tuple(sorted(labels))


def coordinate_index(space, labels):
    """Canonical coordinate of physical basis labels, or an explicit error."""
    labels = dict(labels)
    configuration = frozenset(labels)
    if not configs.contains(family(space), configuration):
        raise SpaceError("physical basis configuration is not contained in this space")
    if space is UNIT:
        return 0
    if isinstance(space, HilbertSpace):
        index = labels[space._identity]
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < space.dim:
            raise IndexError("primitive basis coordinate is outside the space")
        return index
    if isinstance(space, SumSpace):
        offset = 0
        for part in space.parts:
            if configs.contains(family(part), configuration):
                return offset + coordinate_index(part, labels)
            offset += part.dim
        raise AssertionError("invalid sum configuration")
    index = 0
    for part in space.parts:
        index = index * part.dim + coordinate_index(part, ((key, value) for key, value in labels.items()
                                                         if key in identities(part)))
    return index


@dataclass(frozen=True, slots=True)
class InclusionIndices:
    """Lazy coordinate injection metadata; iteration belongs to preparation."""
    source: Space
    target: Space

    def __iter__(self):
        return (coordinate_index(self.target, coordinate_at(self.source, i)) for i in range(self.source.dim))


def inclusion_indices(local, ambient):
    if not is_subspace(local, ambient):
        raise SpaceError("the selected space is not a physical configuration subspace")
    return tuple(InclusionIndices(local, ambient))


def inclusion(ambient, local):
    require_space(local)
    if not is_subspace(local, ambient):
        raise SpaceError("the selected space is not a physical configuration subspace")
    if local == ambient:
        return identity(ambient)
    # A whole canonical sum branch keeps the existing contiguous kernel.
    if isinstance(ambient, SumSpace):
        offset = 0
        for part in ambient.parts:
            if part == local:
                return from_expression(local, ambient, "include", (ambient.dim, local.dim, offset), scoped=True)
            offset += part.dim
    return from_expression(local, ambient, "indices", (ambient.dim, local.dim, InclusionIndices(local, ambient)), scoped=True)
