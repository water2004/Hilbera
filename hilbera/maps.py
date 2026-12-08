"""Symbolic linear maps on operators, with independent layout binding and execution."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache, partial
from typing import TYPE_CHECKING
from weakref import proxy, ref

from .algebra.expression import OPEN
from .algebra.linear import Bra, Operator, SpaceError, dag, from_node
from .algebra.occurrences import section_layout
from .algebra.placement import ContextRequired, _sector_include, map_occurrences, place_square, resolve_ambient
from .algebra.spaces import Space
from .dynamics.backend import Backend
from .dynamics.model import Dynamics
from .dynamics.preparation import dynamics_space, silent_channels, target_space
from .measurement.instrument import (
    Instrument, kraus_endpoints, kraus_source, kraus_tensor_factors, place_instrument, place_kraus, validate_kraus,
)
from .numerics.coordinates import export_array, frozen_matrix
from .numerics.execution import validate_selection
from .numerics.lowering import lowerer, numeric_value, storage_info
from .numerics.map_execution import build_plan, coordinates, export_plan, factor, select_plan
from .numerics.operator_space import OperatorSpace, includes_layout, pack, require_layout, unpack

_UNPINNED = (None, None, None)


if TYPE_CHECKING:
    from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class EvolutionInterval:
    model: Dynamics
    start: float
    duration: float
    no_jump: tuple[int | Operator, ...]
    adapter: Backend | None
    rtol: float | None
    atol: float | None
    max_step: float | None

    @property
    def options(self):
        return dict(rtol=self.rtol, atol=self.atol, max_step=self.max_step)


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False)
class OperatorMap:
    """An immutable expression for a linear map on operators.

    The constructor imports an explicit coordinate matrix. Mathematical
    constructors retain their terms; only matrix() and solve() need a dense
    superoperator. Layout properties bind types without preparing a solver.
    """

    _kind: str
    _terms: tuple = field(repr=False)
    _source: OperatorSpace | None = field(repr=False)
    _target: OperatorSpace | None = field(repr=False)
    _bound: _BoundMap | None = field(repr=False)
    _selection: tuple = field(repr=False)
    _bindings: object = field(init=False, repr=False)

    def __init__(self, source_layout: OperatorSpace, target_layout: OperatorSpace, coefficients: ArrayLike):
        require_layout(source_layout)
        require_layout(target_layout)
        expected = (target_layout.dim, source_layout.dim)
        self._set("coordinates", (frozen_matrix(coefficients, expected),), source_layout, target_layout, None, _UNPINNED)

    def _set(self, kind, terms, source, target, bound, selection):
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_terms", terms)
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_bound", bound)
        object.__setattr__(self, "_selection", selection)
        object.__setattr__(self, "_bindings", None)

    def __getstate__(self):
        return self._kind, self._terms, self._source, self._target, self._bound, self._selection

    def __setstate__(self, state):
        self._set(*state)

    @classmethod
    def _from_terms(cls, kind, terms=(), *, source=None, target=None, bound=None, selection=_UNPINNED):
        result = object.__new__(cls)
        result._set(kind, terms, source, target, bound, selection)
        return result

    @property
    def source(self) -> Space:
        return self.source_layout.space

    @property
    def target(self) -> Space:
        return self.target_layout.space

    @property
    def source_layout(self) -> OperatorSpace:
        return self._bind(self._input_layout()).source

    @property
    def target_layout(self) -> OperatorSpace:
        return self._bind(self._input_layout()).target

    def _source_hint(self) -> Space | OperatorSpace | None:
        if self._bound is not None:
            return self._bound.source
        if self._source is not None:
            return self._source
        if self._kind == "evolution":
            return dynamics_space(self._terms[0].model)
        if self._kind == "kraus":
            return kraus_source(self._terms)
        if self._kind == "instrument":
            instrument, _ = self._terms
            return instrument.source or kraus_source(_instrument_terms(instrument))
        if self._kind == "compose":
            left, right = self._terms
            hint = right._source_hint()
            if isinstance(hint, OperatorSpace) or right._kind not in ("identity", "evolution"):
                return hint
            return left._source_hint() or hint
        if self._kind in ("add", "subtract"):
            hints = [hint for term in self._terms if (hint := term._source_hint()) is not None]
            layouts = [hint for hint in hints if isinstance(hint, OperatorSpace)]
            if layouts:
                return _shared_source(layouts)
            if hints and all(hint == hints[0] for hint in hints):
                return hints[0]
        return None

    def _input_layout(self, space=None, layout=None):
        space = target_space(space, layout)
        if layout is not None:
            return layout
        hint = self._source_hint()
        if isinstance(hint, OperatorSpace) and (space is None or space == hint.space):
            return hint
        if space is None:
            if self._target is not None:
                try:
                    return self._source_for(self._target.space)
                except SpaceError as error:
                    raise SpaceError(f"target layout does not determine a joint source layout: {error}") from error
            space = hint
        if space is None:
            raise SpaceError("operator map needs a joint source layout; pass space= or layout=")
        return OperatorSpace(space)

    def _bind(self, source: OperatorSpace) -> _BoundMap:
        # A process-wide strong key would retain the map's imported coefficients.
        bind = self._bindings
        if bind is None:
            bind = lru_cache(maxsize=64)(partial(OperatorMap._bind_layout, proxy(self)))
            object.__setattr__(self, "_bindings", bind)
        return bind(source)

    def _bind_layout(self, source: OperatorSpace, axes=None) -> _BoundMap:
        """Resolve endpoints and Kraus placement without touching numerical data."""
        fixed = self._bound.source if self._bound is not None else self._source
        if fixed is not None and fixed != source:
            inner = self._bind(fixed)
            if fixed.space == source.space:
                if not includes_layout(fixed, source):
                    raise SpaceError("operator map would discard coordinates from its source or intermediate layout")
                bridge = _BoundMap("layout", (), source, fixed)
                return _BoundMap("compose", (inner, bridge), source, inner.target)
            return _bind_local_map(inner, source)
        if self._bound is not None:
            return self._bound

        kind, terms = self._kind, self._terms
        if kind == "identity":
            return _BoundMap(kind, terms, source, source)
        if kind == "evolution":
            (interval,) = terms
            bound = interval.model._on(source.space)
            silent = silent_channels(bound, interval.no_jump)
            if not interval.duration and self._selection == _UNPINNED:
                return _BoundMap("identity", (), source, source)
            return _BoundMap(kind, (interval, silent), source, source, self._selection)
        if kind == "coordinates":
            return _BoundMap(kind, terms, source, self._target)
        if kind in ("kraus", "instrument"):
            declared_output = self._target.space if self._target is not None else None
            try:
                if kind == "kraus":
                    local = terms
                    endpoints = kraus_endpoints(terms)
                    operators, output = place_kraus(terms, source.space, declared_output, axes)
                else:
                    instrument, outcome = terms
                    local = instrument.outcomes[outcome]
                    endpoints = instrument.source, instrument.target
                    placed = place_instrument(instrument, source.space, declared_output, axes)
                    operators, output = placed.outcomes[outcome], placed.target
            except SpaceError as error:
                if declared_output is not None:
                    raise SpaceError(f"Kraus source layout and target layout cannot bind this map: {error}") from error
                raise SpaceError(f"Kraus source layout does not match input space: {error}") from error
            if output is None:
                raise SpaceError("an operator map needs a surviving Hilbert space")
            target = self._target or OperatorSpace(output)
            if target.space != output:
                raise SpaceError("Kraus target layout does not match the output space")
            placement = (kraus_tensor_factors(*endpoints, source.space, output, axes)
                         if endpoints is not None and not source.blocks and not target.blocks else None)
            return _BoundMap("kraus", (operators, None) if placement is None else (local, placement),
                             source, target, self._selection)

        left, right = terms
        right = right._bind(source)
        left = left._bind(right.target if kind == "compose" else source)
        if kind == "compose":
            if left.kind == "identity":
                return right
            if right.kind == "identity":
                return left
        target = left.target
        if kind != "compose":
            if target.space != right.target.space:
                raise SpaceError(f"{_OPERATION_NAMES[kind]} requires matching target Hilbert spaces")
            if not includes_layout(target, right.target):
                target = right.target if includes_layout(right.target, target) else OperatorSpace(target.space)
            left = _with_target(left, target)
            right = _with_target(right, target)
        return _BoundMap(kind, (left, right), source, target)

    def on(self, space: Space | None = None, *, layout: OperatorSpace | None = None,
           axes: tuple[int, ...] | None = None) -> OperatorMap:
        """Bind a layout; axes select an occurrence of a map with known local endpoints."""
        source = self._input_layout(space, layout)
        if axes is None:
            bound = self._bind(source)
        else:
            if not isinstance(axes, tuple):
                raise SpaceError("axes must be a tuple of tensor axis indices")
            if self._kind in ("kraus", "instrument") and self._bound is None and self._source is None:
                bound = self._bind_layout(source, axes)
            else:
                inner = self._bind(self._input_layout())
                bound = _bind_local_map(inner, source, axes)
        if self._bound is bound:
            return self
        return self._from_terms(self._kind, self._terms, source=self._source, target=self._target, bound=bound,
                                selection=self._selection)

    def matrix(self, *, space: Space | None = None, layout: OperatorSpace | None = None,
               backend=None, device=None, precision=None):
        """Materialize coordinates, respecting stage settings and the requested export environment."""
        bound = self._bind(self._input_layout(space, layout))
        plan = select_plan(bound, (), backend, device, precision)
        return export_array(plan.output, coordinates(plan))

    def _combine(self, kind, other):
        if not isinstance(other, OperatorMap):
            return NotImplemented
        left, right = self._source_hint(), other._source_hint()
        result = self._from_terms(kind, (self, other))
        # Full local maps can still find an enclosing tensor space at use.
        # A block restriction, in contrast, cannot be extended to spectators.
        if isinstance(left, OperatorSpace) and isinstance(right, OperatorSpace) and (left.blocks or right.blocks):
            source = right if kind == "compose" else _shared_source((left, right))
            if source is None:
                raise SpaceError(f"{_OPERATION_NAMES[kind]} requires matching source operator layouts")
            try:
                result._bind(source)
            except SpaceError as error:
                raise SpaceError(f"{_OPERATION_NAMES[kind]} has incompatible intermediate or target layouts: {error}") from error
        return result

    def __matmul__(self, other: OperatorMap | Operator) -> OperatorMap | Operator:
        if isinstance(other, OperatorMap):
            return self._combine("compose", other)
        if not isinstance(other, Operator):
            return NotImplemented
        return self.apply(other)

    def apply(self, other: Operator, *, backend=None, device=None, precision=None) -> Operator:
        """Apply the map, optionally choosing settings for unpinned stages and the result."""
        if not isinstance(other, Operator):
            raise SpaceError("operator map requires an endomorphism on a declared space")
        if other.expression.source is OPEN:
            try:
                expr = resolve_ambient(other.expression)
            except ContextRequired:
                expr = place_square(other.expression, self._input_layout().space)
            other = from_node(expr)
        space = other.source
        if space != other.target:
            raise SpaceError("operator map requires an endomorphism on a declared space")
        bound = self._bind(self._input_layout(space))
        if bound.kind == "identity" and not bound.source.blocks and backend is device is precision is None:
            return other
        owners, single = storage_info(other.expression)
        plan = select_plan(bound, owners, backend, device, precision)
        if plan.homogeneous:
            values = _encode(bound.source, other, plan.output)
            return _decode(bound.target, plan.apply(lambda _: values), plan.output, single=plan.single or single)

        encoded = {}

        def read(exe):
            if exe not in encoded:
                encoded[exe] = _encode(bound.source, other, exe)
            return encoded[exe]

        return _decode(bound.target, plan.apply(read), plan.output, single=plan.single or single)

    def __add__(self, other: OperatorMap) -> OperatorMap:
        return self._combine("add", other)

    def __sub__(self, other: OperatorMap) -> OperatorMap:
        return self._combine("subtract", other)

    def _source_for(self, target: Space, layout: OperatorSpace | None = None) -> OperatorSpace:
        """Read the endpoint relation in reverse, without choosing a new tensor factor."""
        if self._bound is not None or self._source is not None:
            inner = self._bound or self._bind(self._source)
            if target == inner.target.space:
                return inner.source
            if inner.source.blocks or inner.target.blocks:
                raise SpaceError("rhs space does not match the block-restricted target layout")
            source, _, _ = _map_occurrence(inner.target.space, inner.source.space, target)
            return OperatorSpace(source)

        kind, terms = self._kind, self._terms
        if kind in ("identity", "evolution"):
            return layout or OperatorSpace(target)
        if kind == "compose":
            left, right = terms
            intermediate = left._source_for(target, layout)
            return right._source_for(intermediate.space, intermediate)
        if kind in ("add", "subtract"):
            candidates = []
            for term in terms:
                try:
                    candidates.append(term._source_for(target, layout))
                except SpaceError:
                    continue
            if (source := _shared_source(candidates)) is not None:
                return source
            raise SpaceError("operator map has no unique source for this rhs; pass space= or layout=")
        if kind == "instrument":
            terms = _instrument_terms(terms[0])
        if any(isinstance(k, Bra) for k in terms):
            raise SpaceError("a destructive map needs an explicit joint source layout to solve")
        try:
            _, source = place_kraus(tuple(dag(k) for k in terms), target)
        except SpaceError as error:
            raise SpaceError(f"cannot infer the map's source for this rhs: {error}") from error
        return OperatorSpace(source)

    def solve(self, rhs: Operator, *, space: Space | None = None, layout: OperatorSpace | None = None,
              backend=None, device=None, precision=None) -> Operator:
        """Solve self @ x = rhs without normalizing, materializing only for the solve."""
        if not isinstance(rhs, Operator):
            raise SpaceError("rhs must be an endomorphism on the map's target space")
        if space is None and layout is None:
            try:
                expr = resolve_ambient(rhs.expression)
            except ContextRequired:
                source = self._input_layout()  # A declared map can bind a contextual rhs.
            else:
                if expr.source != expr.target:
                    raise SpaceError("rhs must be an endomorphism on the map's target space")
                source = self._source_for(expr.source)
                rhs = from_node(expr)
        else:
            source = self._input_layout(space, layout)
        bound = self._bind(source)
        if source.dim != bound.target.dim:
            raise ValueError("solve requires a square operator map")
        owners, single = storage_info(rhs.expression)
        plan = select_plan(bound, owners, backend, device, precision)
        exe = plan.output
        coords = _encode(bound.target, rhs, exe)
        return _decode(source, exe.runtime.solve(factor(plan), coords), exe,
                       single=plan.single or single)


_OPERATION_NAMES = {"compose": "composition", "add": "addition", "subtract": "subtraction"}


def _instrument_terms(instrument):
    return tuple(k for group in instrument.outcomes.values() for k in group)


def _shared_source(layouts):
    return next((layout for layout in layouts if all(includes_layout(other, layout) for other in layouts)), None)


def _with_target(bound, layout):
    if bound.target == layout:
        return bound
    bridge = _BoundMap("layout", (), bound.target, layout)
    return _BoundMap("compose", (bridge, bound), bound.source, layout)


def _map_occurrence(a, b, joint, axes=None):
    sites = map_occurrences(a, b, joint, axes=axes)
    site = next(sites, None)
    if site is None:
        raise SpaceError("map has no placement in this Hilbert space")
    if next(sites, None) is not None:
        raise SpaceError("ambiguous map placement; select the sector or tensor axes explicitly")
    return site


def _bind_local_map(inner, source, axes=None):
    if inner.source.blocks or inner.target.blocks or source.blocks:
        raise SpaceError("a block-restricted map cannot determine its action on a joint operator")
    a, b = inner.source.space, inner.target.space
    output, src, dst = _map_occurrence(a, b, source.space, axes)
    sector_in, inputs, _ = section_layout(source.space, src)
    sector_out, outputs, _ = section_layout(output, dst)
    # Apply the same operator-space map to every pair of spectator indices.
    # Keep both coherences and weights when an inclusion selects a sum sector.
    part = inner
    if (sector_in, sector_out) != (a, b):
        part = _BoundMap("local", (inner, inputs, outputs), OperatorSpace(sector_in), OperatorSpace(sector_out))
    include = _sector_include(source.space, src)
    if include is not None:
        restrict = _BoundMap("kraus", ((dag(include),), None), source, part.source)
        part = _BoundMap("compose", (part, restrict), source, part.target)
    include = _sector_include(output, dst)
    if include is not None:
        target = OperatorSpace(output)
        inject = _BoundMap("kraus", ((include,), None), part.target, target)
        part = _BoundMap("compose", (inject, part), source, target)
    return part


@dataclass(frozen=True, eq=False)
class _BoundMap:
    kind: str
    terms: tuple
    source: OperatorSpace
    target: OperatorSpace
    selection: tuple = _UNPINNED

    def __reduce__(self):
        # Only symbolic bindings travel with a serialized map.
        return type(self), (self.kind, self.terms, self.source, self.target, self.selection)

    @cached_property
    def plan(self):
        return lru_cache(maxsize=128)(partial(build_plan, ref(self)))

    @cached_property
    def export_plan(self):
        return lru_cache(maxsize=32)(export_plan)


def _encode(layout, op, exe):
    if op.expression.source is OPEN:
        op = from_node(place_square(op.expression, layout.space))
    if op.source != layout.space or op.target != layout.space:
        raise SpaceError("operator must act on the layout's declared space")
    return pack(layout, lowerer(exe)(op.expression), exe)


def _decode(layout, coords, exe, *, single):
    return numeric_value(unpack(layout, coords, exe), exe, layout.space, layout.space, single_history=single)


def identity_map(layout: OperatorSpace | None = None) -> OperatorMap:
    """The identity map on operators, optionally restricted to a layout."""
    if layout is not None:
        require_layout(layout)
    return OperatorMap._from_terms("identity", source=layout)


def kraus_map(operators: Iterable[Operator | Bra], *, source: OperatorSpace | None = None,
              target: OperatorSpace | None = None, backend=None, device=None, precision=None) -> OperatorMap:
    """Build X -> sum(K @ X @ K^dagger), without normalizing or requiring completeness."""
    operators = tuple(operators)
    validate_kraus(operators)
    for layout in (source, target):
        if layout is not None:
            require_layout(layout)
    name = validate_selection(backend, device, precision)
    return OperatorMap._from_terms("kraus", operators, source=source, target=target, selection=(name, device, precision))


def instrument_map(instrument: Instrument, outcome: Hashable, *, source: OperatorSpace | None = None,
                   target: OperatorSpace | None = None, backend=None, device=None, precision=None) -> OperatorMap:
    """The unnormalized operation for one outcome of an instrument."""
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    instrument.outcomes[outcome]
    for layout in (source, target):
        if layout is not None:
            require_layout(layout)
    name = validate_selection(backend, device, precision)
    return OperatorMap._from_terms("instrument", (instrument, outcome), source=source, target=target,
                                   selection=(name, device, precision))
