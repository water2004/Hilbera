"""Symbolic linear maps on operators, with independent layout binding and execution."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from math import isqrt
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from .algebra.expression import OPEN, expression_has_callback
from .algebra.linear import Bra, Operator, SpaceError, dag
from .algebra.placement import factors, on, replace_factor, tensor_axes
from .algebra.spaces import Space
from .backends import BUILTINS
from .dynamics.backend import Backend, CompiledDynamics
from .dynamics.model import Dynamics
from .dynamics.preparation import dynamics_space, operator_flow, prepare_dynamics, silent_channels, target_space
from .measurement.instrument import (
    Instrument, kraus_endpoints, kraus_source, kraus_tensor_factors, place_instrument, place_kraus, validate_kraus,
)
from .numerics.coordinates import export_array, frozen_matrix
from .numerics.execution import execution
from .numerics.lowering import lowerer, numeric_value
from .numerics.operator_space import OperatorSpace, basis_batches, grouped_density, pack, require_layout, ungrouped_density, unpack

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class EvolutionInterval:
    model: Dynamics | CompiledDynamics
    start: float
    duration: float
    no_jump: tuple[Operator, ...]
    backend: Backend | None
    rtol: float | None
    atol: float | None
    max_step: float | None

    @property
    def options(self):
        return dict(rtol=self.rtol, atol=self.atol, max_step=self.max_step)


@dataclass(frozen=True, slots=True, eq=False, init=False)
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

    def __init__(self, source_layout: OperatorSpace, target_layout: OperatorSpace, coefficients: ArrayLike):
        require_layout(source_layout)
        require_layout(target_layout)
        expected = (target_layout.dim, source_layout.dim)
        self._set("coordinates", (frozen_matrix(coefficients, expected),), source_layout, target_layout, None)

    def _set(self, kind, terms, source, target, bound):
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_terms", terms)
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_bound", bound)

    @classmethod
    def _from_terms(cls, kind, terms=(), *, source=None, target=None, bound=None):
        result = object.__new__(cls)
        result._set(kind, terms, source, target, bound)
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
            model = self._terms[0].model
            return model.model.space if isinstance(model, CompiledDynamics) else dynamics_space(model)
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
            candidates = layouts or hints
            if candidates and all(hint == candidates[0] for hint in candidates):
                return candidates[0]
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

    @lru_cache(maxsize=64)
    def _bind(self, source: OperatorSpace) -> _BoundMap:
        """Resolve endpoints and Kraus placement without touching numerical data."""
        fixed = self._bound.source if self._bound is not None else self._source
        if fixed is not None and fixed != source:
            if fixed.space == source.space:
                raise SpaceError("operator map requires matching source and intermediate operator layouts")
            inner = self._bind(fixed)
            return _bind_local_map(inner, source)
        if self._bound is not None:
            return self._bound

        kind, terms = self._kind, self._terms
        if kind == "identity":
            return _BoundMap(kind, terms, source, source)
        if kind == "evolution":
            (interval,) = terms
            model = interval.model
            if isinstance(model, CompiledDynamics):
                bound = model.model
            else:
                model = bound = model._on(source.space)
            silent = silent_channels(bound, interval.no_jump)
            return _BoundMap(kind, (interval, model, silent), source, source)
        if kind == "coordinates":
            return _BoundMap(kind, terms, source, self._target)
        if kind in ("kraus", "instrument"):
            try:
                if kind == "kraus":
                    local = terms
                    endpoints = kraus_endpoints(terms)
                    operators, output = place_kraus(terms, source.space)
                else:
                    instrument, outcome = terms
                    local = instrument.outcomes[outcome]
                    endpoints = instrument.source, instrument.target
                    placed = place_instrument(instrument, source.space)
                    operators, output = placed.outcomes[outcome], placed.target
            except SpaceError as error:
                raise SpaceError(f"Kraus source layout does not match input space: {error}") from error
            if output is None:
                raise SpaceError("an operator map needs a surviving Hilbert space")
            target = self._target or OperatorSpace(output)
            if target.space != output:
                raise SpaceError("Kraus target layout does not match the output space")
            placement = (kraus_tensor_factors(*endpoints, source.space)
                         if endpoints is not None and not source.blocks and not target.blocks else None)
            return _BoundMap("kraus", (operators, None) if placement is None else (local, placement), source, target)

        left, right = terms
        right = right._bind(source)
        left = left._bind(right.target if kind == "compose" else source)
        if kind != "compose" and left.target != right.target:
            raise SpaceError(f"{_OPERATION_NAMES[kind]} requires matching target operator layouts")
        return _BoundMap(kind, (left, right), source, left.target)

    def _prepare(self, *, space=None, layout=None):
        bound = self._bind(self._input_layout(space, layout))
        bound.prepare(_map_execution(bound))
        if self._bound is bound:
            return self
        return self._from_terms(self._kind, self._terms, source=self._source, target=self._target, bound=bound)

    def matrix(self, *, space: Space | None = None, layout: OperatorSpace | None = None):
        """Explicitly materialize a matrix in the source and target layouts."""
        bound = self._bind(self._input_layout(space, layout))
        exe = _map_execution(bound)
        return export_array(exe, _coordinates(bound, exe))

    def _combine(self, kind, other):
        if not isinstance(other, OperatorMap):
            return NotImplemented
        left, right = self._source_hint(), other._source_hint()
        result = self._from_terms(kind, (self, other))
        # Full local maps can still find an enclosing tensor space at use.
        # A block restriction, in contrast, cannot be extended to spectators.
        if isinstance(left, OperatorSpace) and isinstance(right, OperatorSpace) and (left.blocks or right.blocks):
            if kind != "compose" and left != right:
                raise SpaceError(f"{_OPERATION_NAMES[kind]} requires matching source operator layouts")
            try:
                result._bind(right)
            except SpaceError as error:
                raise SpaceError(f"{_OPERATION_NAMES[kind]} has incompatible intermediate or target layouts: {error}") from error
        return result

    def __matmul__(self, other: OperatorMap | Operator) -> OperatorMap | Operator:
        if isinstance(other, OperatorMap):
            return self._combine("compose", other)
        if not isinstance(other, Operator):
            return NotImplemented
        try:
            space = other.source
        except SpaceError:
            space = self._input_layout().space
            other = on(other, space)
        if space != other.target:
            raise SpaceError("operator map requires an endomorphism on a declared space")
        bound = self._bind(self._input_layout(space))
        if bound.kind == "identity" and not bound.source.blocks:
            return other
        exe = _map_execution(bound)
        return _decode(bound.target, bound.apply(_encode(bound.source, other, exe), exe), exe)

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
            if inner.source.space == inner.target.space:
                tensor_axes(inner.target.space, target)
                return OperatorSpace(target)
            return OperatorSpace(replace_factor(inner.target.space, inner.source.space, target))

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
            if candidates and all(candidate == candidates[0] for candidate in candidates):
                return candidates[0]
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

    def solve(self, rhs: Operator, *, space: Space | None = None, layout: OperatorSpace | None = None) -> Operator:
        """Solve self @ x = rhs without normalizing, materializing only for the solve."""
        if not isinstance(rhs, Operator):
            raise SpaceError("rhs must be an endomorphism on the map's target space")
        if space is None and layout is None:
            try:
                rhs_space = rhs.source
            except SpaceError:
                source = self._input_layout()  # A declared map can bind a contextual rhs.
            else:
                if rhs_space != rhs.target:
                    raise SpaceError("rhs must be an endomorphism on the map's target space")
                source = self._source_for(rhs_space)
        else:
            source = self._input_layout(space, layout)
        bound = self._bind(source)
        if source.dim != bound.target.dim:
            raise ValueError("solve requires a square operator map")
        exe = _map_execution(bound)
        coords = _encode(bound.target, rhs, exe)
        return _decode(source, exe.runtime.solve(_factor(bound, exe), coords), exe)


_OPERATION_NAMES = {"compose": "composition", "add": "addition", "subtract": "subtraction"}
_WORKSPACE_ENTRIES = 8192
_CROSS_PRODUCT_BATCH = 16
_MAX_CACHED_MATRIX_BYTES = 16 * 2**20
_MAX_CACHED_FACTOR_BYTES = 64 * 2**20


def _instrument_terms(instrument):
    return tuple(k for group in instrument.outcomes.values() for k in group)


def _bind_local_map(inner, source):
    if inner.source.blocks or inner.target.blocks or source.blocks:
        raise SpaceError("a block-restricted map cannot determine its action on a joint operator")
    a, b = inner.source.space, inner.target.space
    axes = tensor_axes(a, source.space, exact=a != b)
    if a == b:
        target, output_axes = source, axes
    else:
        target = OperatorSpace(replace_factor(a, b, source.space))
        output_axes = tuple(range(axes[0], axes[0] + len(factors(b))))
    return _BoundMap("local", (inner, axes, output_axes), source, target)


@dataclass(frozen=True, eq=False)
class _BoundMap:
    kind: str
    terms: tuple
    source: OperatorSpace
    target: OperatorSpace

    def children(self):
        if self.kind in ("compose", "add", "subtract"):
            return self.terms
        return self.terms[:1] if self.kind == "local" else ()

    @cached_property
    def has_callback(self):
        if self.kind != "evolution":
            return any(child.has_callback for child in self.children())
        interval, model, _ = self.terms
        if not interval.duration:
            return False
        if isinstance(model, CompiledDynamics):
            model = model.model
        return any(expression_has_callback(term) for term in model.coherent_terms + model.collapse_terms)

    def coordinate_bytes(self, exe):
        return self.source.dim * self.target.dim * (8 if exe.fp32 else 16)

    @cached_property
    def materialized(self):
        return WeakValueDictionary()

    def prepare(self, exe):
        for child in self.children():
            child.prepare(exe)
        if self.kind in ("evolution", "kraus", "coordinates"):
            _numerical(self, exe)

    def apply(self, coordinates, exe):
        kind, terms = self.kind, self.terms
        r = exe.runtime
        if (matrix := self.materialized.get(exe)) is not None:
            return r.matmul(matrix, coordinates)
        if kind == "identity":
            return coordinates
        if kind == "coordinates":
            return r.matmul(_numerical(self, exe), coordinates)
        if kind == "evolution":
            interval = terms[0]
            flow = _numerical(self, exe)
            return coordinates if flow is None else flow.apply(
                coordinates, interval.start, interval.duration, **interval.options)
        if kind == "compose":
            return terms[0].apply(terms[1].apply(coordinates, exe), exe)
        if kind in ("add", "subtract"):
            left, right = (term.apply(coordinates, exe) for term in terms)
            return r.linear([left, right], [1, 1 if kind == "add" else -1])
        if kind == "local":
            inner, axes, output_axes = terms
            columns = grouped_density(exe, coordinates, self.source.space, axes)
            acted = inner.apply(columns, exe)
            return ungrouped_density(exe, acted, self.target.space, output_axes, coordinates.cols)
        assert kind == "kraus"
        operators = _numerical(self, exe)
        _, placement = terms
        if placement is not None:
            axes, output_axes = placement
            columns = grouped_density(exe, coordinates, self.source.space, axes)
            acted = r.kraus_columns(operators, columns)
            return ungrouped_density(exe, acted, self.target.space, output_axes, coordinates.cols)
        if not self.source.blocks and not self.target.blocks:
            return r.kraus_columns(operators, coordinates)
        images = _kraus_images(self.source, operators, coordinates, exe)
        columns = [pack(self.target, image, exe, check=False) for image in images]
        return r.join_columns(self.target.dim, columns)


def _map_execution(bound):
    # All live branches share one execution; zero intervals are identities.
    pinned = None
    names = set()
    pending, seen = [bound], set()
    while pending:
        part = pending.pop()
        if part in seen:
            continue
        seen.add(part)
        if part.kind == "evolution":
            interval, model, _ = part.terms
            if not interval.duration:
                continue
            if interval.backend in BUILTINS.values():
                names.add(interval.backend.name)
            if isinstance(model, CompiledDynamics):
                if pinned is not None and pinned is not model.execution:
                    raise ValueError("operator map contains dynamics from different execution environments")
                pinned = model.execution
        else:
            pending.extend(part.children())
    if len(names) > 1 or (pinned is not None and names and pinned.backend not in names):
        raise ValueError("operator map contains conflicting evolution backends")
    return execution(next(iter(names), None)) if pinned is None else pinned


def _encode(layout, op, exe):
    if op.expression.source is OPEN:
        op = on(op, layout.space)
    if op.source != layout.space or op.target != layout.space:
        raise SpaceError("operator must act on the layout's declared space")
    return pack(layout, lowerer(exe)(op.expression), exe)


def _decode(layout, coords, exe):
    return numeric_value(unpack(layout, coords, exe), exe, layout.space, layout.space)


def _numerical(bound, exe):
    if bound.kind == "coordinates" and bound.coordinate_bytes(exe) > _MAX_CACHED_MATRIX_BYTES:
        return _prepare_numerical(bound, exe)
    return _cached_numerical(bound, exe)


@lru_cache(maxsize=32)
def _cached_numerical(bound, exe):
    return _prepare_numerical(bound, exe)


def _prepare_numerical(bound, exe):
    kind, terms = bound.kind, bound.terms
    if kind == "coordinates":
        return exe.runtime.upload(bound.target.dim, bound.source.dim, terms[0])
    if kind == "evolution":
        interval, model, silent = terms
        if not interval.duration:
            return None
        compiled = prepare_dynamics(model, interval.backend, layout=bound.source, exe=exe)
        return operator_flow(compiled, bound.source, silent)
    assert kind == "kraus"
    lower = lowerer(exe)
    operators = tuple(lower(k.expression) for k in terms[0])
    if bound.target.blocks:
        _check_kraus_blocks(bound.source, bound.target, operators, exe)
    return operators


def _kraus_images(source, operators, coordinates, exe):
    n = source.space.dim
    entries = unpack(source, coordinates, exe)
    r = exe.runtime
    for j in range(coordinates.cols):
        yield r.kraus(operators, entries.view(n, n, j * n * n))


def _block_ranges(layout):
    start = 0
    for space in layout.blocks or (layout.space,):
        stop = start + space.dim
        yield range(start, stop)
        start = stop


def _cross_leaks(runtime, pairs):
    left, right = pairs[0]
    left_width = min(left.rows, isqrt(_WORKSPACE_ENTRIES))
    right_width = _WORKSPACE_ENTRIES // left_width
    for i in range(0, left.rows, left_width):
        rows = min(left_width, left.rows - i)
        for j in range(0, right.rows, right_width):
            cols = min(right_width, right.rows - j)
            total = None
            # Round separate outer products before summing; fused GEMM can
            # leave a residual even for exactly opposite channel contributions.
            for start in range(0, len(pairs), _CROSS_PRODUCT_BATCH):
                terms = [] if total is None else [total]
                for a, b in pairs[start:start + _CROSS_PRODUCT_BATCH]:
                    terms.append(runtime.matmul(a.view(rows, 1, i), b.view(cols, 1, j), False, True))
                total = terms[0] if len(terms) == 1 else runtime.linear(terms, [1] * len(terms))
            if runtime.max_abs(total) != 0:
                return True
    return False


def _check_kraus_blocks(source, target, operators, exe):
    # For a source block X, the forbidden block is sum(K_a X K_b^dag).
    # Its coefficients are the cross-products of the flattened subblocks.
    r, stride = exe.runtime, target.space.dim
    for columns in _block_ranges(source):
        previous = []
        for rows in _block_ranges(target):
            ix = r.indices([row + stride * col for col in columns for row in rows])
            width = len(rows) * len(columns)
            active = {}
            for j, k in enumerate(operators):
                block = r.gather(k, ix, width, 1)
                if r.max_abs(block) != 0:
                    active[j] = block
            for other in previous:
                pairs = [(a, other[j]) for j, a in active.items() if j in other]
                if pairs and _cross_leaks(r, pairs):
                    raise ValueError("Kraus map produces off-block entries in the target layout")
            if active:
                previous.append(active)


def _coordinates(bound, exe):
    if bound.kind == "coordinates":
        return _numerical(bound, exe)
    if bound.has_callback or bound.coordinate_bytes(exe) > _MAX_CACHED_MATRIX_BYTES:
        return _materialize_coordinates(bound, exe)
    return _cached_coordinates(bound, exe)


@lru_cache(maxsize=12)
def _cached_coordinates(bound, exe):
    value = _materialize_coordinates(bound, exe)
    bound.materialized[exe] = value
    return value


def _materialize_coordinates(bound, exe):
    kind, terms = bound.kind, bound.terms
    if kind == "identity":
        return lowerer(exe).identity(bound.source.dim)
    if kind == "evolution":
        interval = terms[0]
        flow = _numerical(bound, exe)
        return lowerer(exe).identity(bound.source.dim) if flow is None else flow.matrix(
            interval.start, interval.duration, **interval.options)
    if kind in ("compose", "add", "subtract"):
        left, right = (_coordinates(term, exe) for term in terms)
        if kind == "compose":
            return exe.runtime.matmul(left, right)
        return exe.runtime.linear([left, right], [1, 1 if kind == "add" else -1])
    basis = basis_batches(exe, bound.source.dim, max(bound.source.space.dim**2, bound.target.space.dim**2))
    return exe.runtime.join_columns(bound.target.dim, [bound.apply(batch, exe) for batch in basis])


def _factor(bound, exe):
    if bound.has_callback or bound.coordinate_bytes(exe) > _MAX_CACHED_FACTOR_BYTES:
        return exe.runtime.factor(_coordinates(bound, exe))
    return _cached_factor(bound, exe)


@lru_cache(maxsize=4)
def _cached_factor(bound, exe):
    return exe.runtime.factor(_coordinates(bound, exe))


def identity_map(layout: OperatorSpace | None = None) -> OperatorMap:
    """The identity map on operators, optionally restricted to a layout."""
    if layout is not None:
        require_layout(layout)
    return OperatorMap._from_terms("identity", source=layout)


def kraus_map(operators: Iterable[Operator | Bra], *, source: OperatorSpace | None = None,
              target: OperatorSpace | None = None) -> OperatorMap:
    """Build X -> sum(K @ X @ K^dagger), without normalizing or requiring completeness."""
    operators = tuple(operators)
    validate_kraus(operators)
    for layout in (source, target):
        if layout is not None:
            require_layout(layout)
    return OperatorMap._from_terms("kraus", operators, source=source, target=target)


def instrument_map(instrument: Instrument, outcome: Hashable, *, source: OperatorSpace | None = None,
                   target: OperatorSpace | None = None) -> OperatorMap:
    """The unnormalized operation for one outcome of an instrument."""
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    instrument.outcomes[outcome]
    for layout in (source, target):
        if layout is not None:
            require_layout(layout)
    return OperatorMap._from_terms("instrument", (instrument, outcome), source=source, target=target)
