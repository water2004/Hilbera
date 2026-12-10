"""Public physical-space and basis views backed by the native mathematical core.

Python retains basis Ket objects and presents the public types. Native Space
owns identities, configuration families, canonical coordinates and dimensions.
The weak view table preserves Python object identity where a wrapper is alive;
it is not a physical registry and cannot prolong a model's lifetime.
"""

from __future__ import annotations

from dataclasses import dataclass
from weakref import WeakValueDictionary

from .. import _core
from .space_base import Space, UNIT
from . import configurations as configs
from .linear import Ket, SpaceError, bind_basis_vectors, from_expression, is_unbound

_SCHEMA = "hilbera.physical-space"
_SCHEMA_VERSION = 3
_views = WeakValueDictionary()


class HilbertSpace(Space):
    # _dim is the immutable Python integer view of the Native dimension. All
    # space algebra and restored metadata continue to be checked in Native.
    __slots__ = ("basis", "_native", "_dim")

    def __init__(self, *vectors: Ket):
        if not vectors or any(not isinstance(v, Ket) for v in vectors):
            raise TypeError("HilbertSpace requires ordinary Ket objects")
        if len(set(vectors)) != len(vectors):
            raise ValueError("a basis cannot contain the same ket twice")
        if any(not is_unbound(v) for v in vectors):
            raise SpaceError("ket already belongs to a space; use Basis(*vectors) to choose coordinates")
        native, basis = _core.expression_primitive_basis(len(vectors))
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_dim", self._native.dim)
        object.__setattr__(self, "basis", vectors)
        _views[self._native] = self
        bind_basis_vectors(vectors, self, basis)

    def __setattr__(self, name, value):
        raise AttributeError("Hilbert spaces are immutable")

    @property
    def _identity(self):
        return self._native.identities[0]

    @property
    def _family(self):
        return self._native.family

    @property
    def dim(self):
        return self._dim

    def __eq__(self, other):
        return self is other or isinstance(other, Space) and self._native == other._native

    def __hash__(self):
        return hash(self._native)

    def __repr__(self):
        namespace, declaration = self._identity
        return f"HilbertSpace(dim={self.dim}, identity={namespace[:8]}:{declaration})"

    def __reduce__(self):
        # Establish the Native endpoint before unpickling basis expressions that
        # refer back to this wrapper. Pickle memoization then preserves aliases.
        return (_restore_primitive, (_SCHEMA, _SCHEMA_VERSION, self._identity, self.dim),
                (_SCHEMA, _SCHEMA_VERSION, self.basis))

    def __setstate__(self, state):
        _check_schema(state, 3)
        if not hasattr(self, "_native"):
            raise ValueError("unsupported serialized Hilbert-space schema; native identity is missing")
        if len(state[2]) != self.dim:
            raise ValueError("serialized primitive basis has an inconsistent dimension")
        object.__setattr__(self, "basis", state[2])
        _views[self._native] = self


def _restore_primitive(schema, version, identity, dimension):
    _check_schema((schema, version, identity, dimension), 4)
    value = object.__new__(HilbertSpace)
    object.__setattr__(value, "_native", _core.MathSpace.restore_primitive(identity, dimension))
    object.__setattr__(value, "_dim", value._native.dim)
    object.__setattr__(value, "basis", ())
    _views[value._native] = value
    return value


class _CompositeSpace(Space):
    __slots__ = ("_native", "_dim")

    def __init__(self, *spaces):
        pass

    def __setattr__(self, name, value):
        raise AttributeError("Hilbert spaces are immutable")

    @property
    def parts(self):
        return tuple(wrap_space(part) for part in self._native.parts)

    @property
    def _family(self):
        return self._native.family

    @property
    def dim(self):
        return self._dim

    def __eq__(self, other):
        return self is other or isinstance(other, Space) and self._native == other._native

    def __hash__(self):
        return hash(self._native)

    def __repr__(self):
        return f"{type(self).__name__}(parts={self.parts!r})"

    def __reduce__(self):
        return _restore_composite, (_SCHEMA, _SCHEMA_VERSION, self._native.archive())

    def __setstate__(self, state):
        _check_schema(state, 3)
        native = _core.MathSpace.restore(state[2])
        expected = _core.SpaceKind.tensor if type(self) is TensorSpace else _core.SpaceKind.sum
        if native.kind != expected:
            raise ValueError("serialized Hilbert-space schema has a noncanonical execution view")
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_dim", native.dim)
        _views[native] = self


class TensorSpace(_CompositeSpace):
    __slots__ = ()

    def __new__(cls, *spaces):
        if not spaces:
            return object.__new__(cls)
        if len(spaces) < 2:
            raise ValueError("a tensor composite requires at least two non-unit factors")
        return tensor_product(*spaces)


class SumSpace(_CompositeSpace):
    __slots__ = ()

    def __new__(cls, *spaces):
        if not spaces:
            return object.__new__(cls)
        if len(spaces) < 2:
            raise ValueError("a direct sum requires at least two sectors")
        for space in spaces:
            require_space(space)
        return wrap_space(_core.space_sum(tuple(space._native for space in spaces)))


def _restore_composite(schema, version, archive):
    _check_schema((schema, version, archive), 3)
    return wrap_space(_core.MathSpace.restore(archive))


def wrap_space(native):
    """Wrap an existing native handle without rebuilding its mathematical DAG."""
    kind = native.kind
    if kind == _core.SpaceKind.empty:
        return None
    if kind == _core.SpaceKind.unit:
        return UNIT
    current = _views.get(native)
    if current is not None:
        return current
    if kind == _core.SpaceKind.primitive:
        value = object.__new__(HilbertSpace)
        object.__setattr__(value, "_native", native)
        object.__setattr__(value, "_dim", native.dim)
        vectors = tuple(Ket() for _ in range(native.numeric_dim()))
        object.__setattr__(value, "basis", vectors)
        _views[native] = value
        bind_basis_vectors(vectors, value)
        return value
    value = object.__new__(TensorSpace if kind == _core.SpaceKind.tensor else SumSpace)
    object.__setattr__(value, "_native", native)
    object.__setattr__(value, "_dim", native.dim)
    _views[native] = value
    return value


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
    require_space(space)
    return space._native.family


def atoms(space):
    require_space(space)
    return tuple(wrap_space(atom) for atom in space._native.primitives)


def from_family(root, declarations):
    return wrap_space(_core.space_from_family(root, tuple(space._native for space in declarations)))


def factors(space):
    require_space(space)
    return tuple(wrap_space(part) for part in _core.space_factors(space._native))


def sectors(space):
    require_space(space)
    return tuple(wrap_space(part) for part in _core.space_sectors(space._native))


def identities(space):
    require_space(space)
    return frozenset(space._native.identities)


def space_order(space):
    return space._native


def tensor_product(*spaces):
    for space in spaces:
        require_space(space)
    return wrap_space(_core.space_tensor(tuple(space._native for space in spaces)))


def is_subspace(local, ambient):
    return _core.space_is_subspace(local._native, ambient._native)


def intersection_space(left, right):
    return wrap_space(_core.space_intersection(left._native, right._native))


def difference_space(left, right):
    return wrap_space(_core.space_difference(left._native, right._native))


def tensor_quotient(space, over):
    return wrap_space(_core.space_tensor_quotient(space._native, over._native))


def context_spaces(local, ambient, active_ids):
    return tuple(wrap_space(item) for item in _core.space_contexts(local._native, ambient._native, tuple(active_ids)))


def common_contexts(local, ambient, active_ids):
    return wrap_space(_core.space_common_contexts(local._native, ambient._native, tuple(active_ids)))


def coordinate_at(space, index):
    if not isinstance(index, int) or isinstance(index, bool):
        raise IndexError("Hilbert coordinate index is outside the space")
    return tuple(_core.space_coordinate_at(space._native, index))


def coordinate_index(space, labels):
    items = tuple(dict(labels).items())
    if any(not isinstance(index, int) or isinstance(index, bool) for _, index in items):
        raise IndexError("primitive basis coordinate is outside the space")
    return _core.space_coordinate_index(space._native, items)


@dataclass(frozen=True, slots=True)
class InclusionIndices:
    source: Space
    target: Space

    def __iter__(self):
        return iter(_core.space_inclusion_indices(self.source._native, self.target._native))


def inclusion_indices(local, ambient):
    return tuple(_core.space_inclusion_indices(local._native, ambient._native))


def inclusion(ambient, local):
    require_space(local)
    if not is_subspace(local, ambient):
        raise SpaceError("the selected space is not a physical configuration subspace")
    if local == ambient:
        return identity(ambient)
    return from_expression(local, ambient, "indices", (ambient.dim, local.dim, InclusionIndices(local, ambient)), scoped=True)
