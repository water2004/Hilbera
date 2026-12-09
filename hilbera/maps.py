"""Symbolic linear maps on full operator domains, with per-call execution."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field, fields
from functools import cached_property, lru_cache, partial
from numbers import Number
from typing import TYPE_CHECKING
from weakref import proxy, ref

from .algebra.expression import OPEN, number
from .algebra.linear import Operator, Scalar, SpaceError, _Linear, _scalar, dag, from_node
from .algebra.occurrences import section_layout
from .algebra.placement import ContextRequired, map_occurrence, place_square, resolve_ambient
from .algebra.spaces import Space, require_space
from .dynamics.backend import Backend
from .dynamics.model import Dynamics
from .dynamics.preparation import dynamics_space, silent_channels
from .measurement.instrument import (
    Instrument, kraus_endpoints, kraus_group, kraus_source, kraus_tensor_factors, place_instrument, place_kraus,
)
from .numerics.coordinates import _numpy, export_array, frozen_matrix
from .numerics.execution import validate_selection
from .numerics.lowering import lowerer, numeric_value, storage_info
from .numerics.map_execution import build_plan, coordinates, export_plan, factor, select_plan
from .numerics.density_coordinates import DensityCoordinates, pack, unpack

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
    segments: tuple[tuple[float, float], ...]

    def __setstate__(self, state):
        # Earlier intervals store a single absolute start and duration.
        if len(state) == 8:
            state = (*state, ((state[1], state[2]),) if state[2] else ())
        for member, value in zip(fields(self), state, strict=True):
            object.__setattr__(self, member.name, value)

    @property
    def options(self):
        return dict(rtol=self.rtol, atol=self.atol, max_step=self.max_step)


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False, repr=False)
class OperatorMap:
    """An immutable expression for a linear map on operators.

    Use operator_map for numerical coordinates, or construct the map from
    evolution and Kraus operations. Applying a composed map preserves its
    stages, including their execution settings and unnormalized weights.
    """

    _kind: str = field(repr=False)
    _terms: tuple = field(repr=False)
    _source: DensityCoordinates | None = field(repr=False)
    _target: DensityCoordinates | None = field(repr=False)
    _selection: tuple = field(repr=False)
    _bindings: object = field(init=False, repr=False)

    def __init__(self):
        raise TypeError("construct an OperatorMap with operator_map, evolution_map, kraus_map, instrument_map or identity_map")

    def __repr__(self) -> str:
        return "OperatorMap()"

    def _set(self, kind, terms, source, target, selection):
        if any(endpoint is not None and endpoint.restricted for endpoint in (source, target)):
            raise ValueError("restricted OperatorSpace map domains are no longer supported; "
                             "use an explicit mathematical projection or retain the old version to export the map")
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_terms", terms)
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_selection", selection)
        object.__setattr__(self, "_bindings", None)

    def __getstate__(self):
        return self._kind, self._terms, self._source, self._target, self._selection

    def __setstate__(self, state):
        self._set(*state)

    @classmethod
    def _from_terms(cls, kind, terms=(), *, source=None, target=None, selection=_UNPINNED):
        result = object.__new__(cls)
        result._set(kind, terms, source, target, selection)
        return result

    @property
    def source(self) -> Space:
        return self._bind(self._input_layout()).source.space

    @property
    def target(self) -> Space:
        return self._bind(self._input_layout()).target.space

    def _source_hint(self) -> Space | DensityCoordinates | None:
        if self._source is not None:
            return self._source
        if self._kind == "scale":
            return self._terms[0]._source_hint()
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
            if isinstance(hint, DensityCoordinates) or not right._preserves_space():
                return hint
            return left._source_hint() or hint
        if self._kind in ("add", "subtract"):
            hints = [hint for term in self._terms if (hint := term._source_hint()) is not None]
            declared = [hint for hint in hints if isinstance(hint, DensityCoordinates)]
            if declared:
                return _shared_source(declared)
            if hints and all(hint == hints[0] for hint in hints):
                return hints[0]
        return None

    def _preserves_space(self) -> bool:
        """Can a downstream domain determine this map's input without reversing a transition?"""
        if self._kind == "scale":
            return self._terms[0]._preserves_space()
        if self._kind in ("compose", "add", "subtract"):
            return all(child._preserves_space() for child in self._terms)
        return self._kind in ("identity", "evolution")

    def _declared_layouts(self):
        """Actual finite-map endpoints, excluding contextual generator hints."""
        if self._source is not None:
            bound = self._bind(self._source)
            return bound.source, bound.target
        if self._target is not None:
            return None
        if self._kind == "scale":
            return self._terms[0]._declared_layouts()
        if self._kind == "kraus":
            endpoints = kraus_endpoints(self._terms)
        elif self._kind == "instrument":
            instrument, _ = self._terms
            endpoints = ((instrument.source, instrument.target)
                         if instrument.source is not None else None)
        else:
            return None
        return None if endpoints is None else tuple(DensityCoordinates(space) for space in endpoints)

    def _input_layout(self, space=None):
        if space is not None:
            require_space(space)
        hint = self._source_hint()
        if isinstance(hint, DensityCoordinates) and (space is None or space == hint.space):
            return hint
        if space is None:
            if self._target is not None:
                try:
                    return self._source_for(self._target.space)
                except SpaceError as error:
                    raise SpaceError(f"target space does not determine a joint source space: {error}") from error
            space = hint
        if space is None:
            raise SpaceError("operator map needs a joint source space; pass space=")
        return DensityCoordinates(space)

    def _bind(self, source: DensityCoordinates) -> _BoundMap:
        # A process-wide strong key would retain the map's imported coefficients.
        bind = self._bindings
        if bind is None:
            bind = lru_cache(maxsize=64)(partial(OperatorMap._bind_layout, proxy(self)))
            object.__setattr__(self, "_bindings", bind)
        return bind(source)

    def _bind_layout(self, source: DensityCoordinates, output_space: Space | None = None) -> _BoundMap:
        """Resolve endpoints and Kraus placement without touching numerical data."""
        fixed = self._source
        if fixed is not None and fixed != source:
            inner = self._bind(fixed)
            return _bind_local_map(inner, source, output_space)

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
            declared_output = self._target.space if self._target is not None else output_space
            if output_space is not None and output_space != declared_output:
                raise SpaceError("requested target conflicts with the map's declared target")
            try:
                if kind == "kraus":
                    local = terms
                    endpoints = kraus_endpoints(terms)
                    operators, output = place_kraus(terms, source.space, declared_output)
                else:
                    instrument, outcome = terms
                    local = instrument.outcomes[outcome]
                    endpoints = instrument.source, instrument.target
                    placed = place_instrument(instrument, source.space, declared_output)
                    operators, output = placed.outcomes[outcome], placed.target
            except SpaceError as error:
                if declared_output is not None:
                    raise SpaceError(f"Kraus source and target spaces are incompatible with this map: {error}") from error
                raise SpaceError(f"Kraus source does not match input space: {error}") from error
            target = self._target or DensityCoordinates(output)
            if target.space != output:
                raise SpaceError("Kraus target does not match the output space")
            placement = (kraus_tensor_factors(*endpoints, source.space, output)
                         if endpoints is not None else None)
            return _BoundMap("kraus", (operators, None) if placement is None else (local, placement),
                             source, target, self._selection)

        if kind == "scale":
            child, coefficient = terms
            inner = child._select(source, output_space)
            return _BoundMap(kind, (inner, coefficient), source, inner.target)

        left, right = terms
        if kind == "compose":
            try:
                right = right._bind(source)
            except SpaceError:
                if output_space is None:
                    raise
                # A uniquely reversible endpoint can distinguish two destructive sites.
                intermediate = left._source_for(output_space)
                right = right._select(source, intermediate.space)
            left = left._select(right.target, output_space)
            if left.kind == "identity":
                return right
            if right.kind == "identity":
                return left
        else:
            right = right._select(source, output_space)
            left = left._select(source, output_space)
        target = left.target
        if kind != "compose":
            if target.space != right.target.space:
                raise SpaceError(f"{_OPERATION_NAMES[kind]} requires matching target Hilbert spaces")
        return _BoundMap(kind, (left, right), source, target)

    def _select(self, source, target=None):
        """Resolve an endpoint constraint supplied by adjacent mathematical maps."""
        if target is None:
            return self._bind(source)
        fixed = self._source
        if fixed is None or fixed == source:
            if self._kind in ("kraus", "instrument", "scale", "add", "subtract", "compose"):
                bound = self._bind_layout(source, target)
            else:
                bound = self._bind(source)
        else:
            bound = _bind_local_map(self._bind(fixed), source, target)
        if bound.target.space != target:
            raise SpaceError("requested target does not match this operator map's output space")
        return bound

    def _matrix(self, *, space: Space | None = None,
                backend=None, device=None, precision=None):
        """Materialize coordinates, respecting stage settings and the requested export environment."""
        bound = self._bind(self._input_layout(space))
        plan = select_plan(bound, (), backend, device, precision)
        result = export_array(plan.output, coordinates(plan))
        if not _numpy().isfinite(result).all():
            raise ValueError("non-finite operator map coordinates")
        return result

    def _combine(self, kind, other):
        if not isinstance(other, OperatorMap):
            return NotImplemented
        a, b = self._declared_layouts(), other._declared_layouts()
        source = None
        if a is not None and b is not None:
            if kind == "compose" and a[0].space == b[1].space:
                source = b[0]
            elif kind != "compose" and a[0] == b[0] and a[1].space == b[1].space:
                source = a[0]
        # Complete local maps compose before extension. An intermediate
        # sector need not be present in the eventual ambient space.
        return self._from_terms(kind, (self, other), source=source)

    def __matmul__(self, other: OperatorMap | Operator | Scalar | Number) -> OperatorMap | Operator | Scalar:
        if isinstance(other, OperatorMap):
            return self._combine("compose", other)
        if not isinstance(other, (Operator, Scalar, Number)):
            return NotImplemented
        return apply(self, other)

    def __add__(self, other: OperatorMap) -> OperatorMap:
        return self._combine("add", other)

    def __sub__(self, other: OperatorMap) -> OperatorMap:
        return self._combine("subtract", other)

    def __mul__(self, coefficient: Number) -> OperatorMap:
        if not isinstance(coefficient, Number):
            return NotImplemented
        coefficient = number(coefficient)
        return self if coefficient == 1 else self._from_terms("scale", (self, coefficient))

    __rmul__ = __mul__

    def __neg__(self) -> OperatorMap:
        return self * -1

    def __truediv__(self, divisor: Number) -> OperatorMap:
        if not isinstance(divisor, Number):
            return NotImplemented
        return self * (1 / number(divisor))

    def _source_for(self, target: Space) -> DensityCoordinates:
        """Read the endpoint relation in reverse, without choosing a new tensor factor."""
        if self._source is not None:
            inner = self._bind(self._source)
            if target == inner.target.space:
                return inner.source
            source, _, _ = map_occurrence(inner.target.space, inner.source.space, target)
            return DensityCoordinates(source)

        kind, terms = self._kind, self._terms
        if kind == "scale":
            return terms[0]._source_for(target)
        if kind in ("identity", "evolution"):
            return DensityCoordinates(target)
        if kind == "compose":
            left, right = terms
            intermediate = left._source_for(target)
            return right._source_for(intermediate.space)
        if kind in ("add", "subtract"):
            candidates = []
            for term in terms:
                try:
                    candidates.append(term._source_for(target))
                except SpaceError:
                    continue
            if (source := _shared_source(candidates)) is not None:
                return source
            raise SpaceError("operator map has no unique source for this rhs; pass space=")
        if kind == "instrument":
            terms = _instrument_terms(terms[0])
        try:
            _, source = place_kraus(tuple(dag(k) for k in terms), target)
        except SpaceError as error:
            raise SpaceError(f"cannot infer the map's source for this rhs: {error}") from error
        return DensityCoordinates(source)


def apply(mapping: OperatorMap, other: Operator | Scalar | Number, *, backend=None, device=None, precision=None) -> Operator | Scalar:
    """Apply the map, optionally choosing settings for unpinned stages and the result."""
    if not isinstance(mapping, OperatorMap):
        raise TypeError("apply requires an OperatorMap")
    if not isinstance(other, (Operator, Scalar)):
        if isinstance(other, Number):
            other = _scalar(other)
            if other is NotImplemented:
                raise TypeError("an operator-map input scalar must be a finite number, not a boolean")
        else:
            raise SpaceError("operator map requires an endomorphism, including a scalar on the tensor unit")
    if other._expression.source is OPEN:
        try:
            expr = resolve_ambient(other._expression)
        except ContextRequired:
            expr = place_square(other._expression, mapping._input_layout().space)
        other = from_node(expr)
    space = other.source
    if space != other.target:
        raise SpaceError("operator map requires an endomorphism on a declared space")
    bound = mapping._bind(mapping._input_layout(space))
    if bound.kind == "identity" and backend is device is precision is None:
        return other
    owners, single = storage_info(other._expression)
    plan = select_plan(bound, owners, backend, device, precision)
    from .numerics.support import support

    from .numerics.factor_states import product_terms

    view = product_terms(other._expression)
    proved = None if view is not None and view.profitable(gram=False) else support(other._expression)
    if plan.homogeneous:
        values = _encode(bound.source, other, plan.output)
        values, proved = plan.apply(lambda _: values, proved)
        return _decode(bound.target, values, plan.output, single=plan.single or single, support=proved)

    encoded = {}

    def read(exe):
        if exe not in encoded:
            encoded[exe] = _encode(bound.source, other, exe)
        return encoded[exe]

    values, proved = plan.apply(read, proved)
    return _decode(bound.target, values, plan.output, single=plan.single or single, support=proved)


def solve(mapping: OperatorMap, rhs: Operator | Scalar | Number, *, space: Space | None = None,
          backend=None, device=None, precision=None) -> Operator | Scalar:
    """Solve mapping @ x = rhs without normalizing, materializing only for the solve."""
    if not isinstance(mapping, OperatorMap):
        raise TypeError("solve requires an OperatorMap")
    if not isinstance(rhs, (Operator, Scalar)):
        if isinstance(rhs, Number):
            rhs = _scalar(rhs)
            if rhs is NotImplemented:
                raise TypeError("a scalar rhs must be a finite number, not a boolean")
        else:
            raise SpaceError("rhs must be an endomorphism on the map's target space")
    if space is None:
        try:
            expr = resolve_ambient(rhs._expression)
        except ContextRequired:
            source = mapping._input_layout()  # A declared map can bind a contextual rhs.
        else:
            if expr.source != expr.target:
                raise SpaceError("rhs must be an endomorphism on the map's target space")
            source = mapping._source_for(expr.source)
            rhs = from_node(expr)
    else:
        source = mapping._input_layout(space)
    bound = mapping._bind(source)
    if source.dim != bound.target.dim:
        raise ValueError("solve requires a square operator map")
    owners, single = storage_info(rhs._expression)
    plan = select_plan(bound, owners, backend, device, precision)
    exe = plan.output
    coords = _encode(bound.target, rhs, exe)
    from .numerics.resident import dense

    coords = dense(coords, exe).view(bound.target.dim, 1)
    return _decode(source, exe.runtime.solve(factor(plan), coords), exe,
                   single=plan.single or single)


_OPERATION_NAMES = {"compose": "composition", "add": "addition", "subtract": "subtraction"}


def _instrument_terms(instrument):
    return tuple(k for group in instrument.outcomes.values() for k in group)


def _shared_source(layouts):
    return next((layout for layout in layouts if all(other == layout for other in layouts)), None)


def _bind_local_map(inner, source, target=None):
    a, b = inner.source.space, inner.target.space
    options = {} if target is None else {"target": target}
    output, src, dst = map_occurrence(a, b, source.space, **options)
    support_in, inputs, _ = section_layout(source.space, src)
    support_out, outputs, _ = section_layout(output, dst)
    # Apply the same operator-space map to every pair of spectator indices.
    # The spectator can contain many configurations. They form one coherent
    # space, so off-diagonal configuration pairs belong to the same batch.
    part = inner
    if (support_in, support_out) != (a, b):
        part = _BoundMap("local", (inner, inputs, outputs), DensityCoordinates(support_in), DensityCoordinates(support_out))
    if support_in != source.space:
        include = source.space.inclusion(support_in)
        restrict = _BoundMap("kraus", ((dag(include),), None), source, part.source)
        part = _BoundMap("compose", (part, restrict), source, part.target)
    if support_out != output:
        include = output.inclusion(support_out)
        target = DensityCoordinates(output)
        inject = _BoundMap("kraus", ((include,), None), part.target, target)
        part = _BoundMap("compose", (inject, part), source, target)
    return part


@dataclass(frozen=True, eq=False)
class _BoundMap:
    kind: str
    terms: tuple
    source: DensityCoordinates
    target: DensityCoordinates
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

    @cached_property
    def support_terms(self):
        operators, placement = self.terms
        if placement is not None:
            operators, _ = place_kraus(operators, self.source.space, self.target.space)
        return tuple(operator._expression for operator in operators)


def _encode(layout, op, exe):
    from .numerics.factor_states import product_terms
    from .numerics.resident import resident_data

    if op._expression.source is OPEN:
        op = from_node(place_square(op._expression, layout.space))
    if op.source != layout.space or op.target != layout.space:
        raise SpaceError("operator must act on the map's declared space")
    view = product_terms(op._expression)
    if view is not None and view.profitable(gram=False):
        from .numerics.factor_states import imported_products
        from .numerics.lowering import storage_owners

        owners = storage_owners(op._expression)
        if all(exe.compatible(owner) for owner in owners):
            return view
        # Every factor keeps the ordinary migration contract, including idle
        # spectators that this particular map does not touch.
        from .numerics.lowering import move_value

        return product_terms(move_value(op, exe)._expression)
    values = resident_data(op._expression, exe)
    return values.view(layout.dim, 1)


def _decode(layout, coords, exe, *, single, support=None):
    from .numerics.factor_states import ProductTerms

    if isinstance(coords, ProductTerms):
        if coords.source != layout.space or coords.target != layout.space:
            raise RuntimeError("factor result does not match the map's full endpoint")
        return from_node(coords.expression())
    return numeric_value(coords.view(layout.space.dim, layout.space.dim), exe, layout.space, layout.space,
                         single_history=single, support=support)


def _layout(endpoint: Space) -> DensityCoordinates:
    if isinstance(endpoint, DensityCoordinates):
        raise TypeError("numerical coordinates are not a public map endpoint; declare a Hilbert Space. "
                        "Express projection with kraus_map; restricted operator domains are not supported.")
    if isinstance(endpoint, Space):
        return DensityCoordinates(endpoint)
    raise TypeError("map endpoints must be a Hilbert Space")


def operator_map(entries: ArrayLike, *, source: Space,
                 target: Space | None = None) -> OperatorMap:
    """Import a matrix acting on column-stacked operators. The default target is the source."""
    source = _layout(source)
    target = source if target is None else _layout(target)
    data = frozen_matrix(entries, (target.dim, source.dim))
    return OperatorMap._from_terms("coordinates", (data,), source=source, target=target)


def identity_map(source: Space | None = None) -> OperatorMap:
    """The identity on operators; the operand can supply its Hilbert space."""
    layout = None if source is None else _layout(source)
    return OperatorMap._from_terms("identity", source=layout)


def kraus_map(operators: _Linear | Number | Iterable[_Linear | Number], *, source: Space | None = None,
              target: Space | None = None, backend=None, device=None, precision=None) -> OperatorMap:
    """Build X -> sum(K @ X @ K^dagger), without normalizing or requiring completeness."""
    terms = kraus_group(operators)
    source = None if source is None else _layout(source)
    target = None if target is None else _layout(target)
    name = validate_selection(backend, device, precision)
    return OperatorMap._from_terms("kraus", terms, source=source, target=target, selection=(name, device, precision))


def instrument_map(instrument: Instrument, outcome: Hashable, *, source: Space | None = None,
                   target: Space | None = None, backend=None, device=None, precision=None) -> OperatorMap:
    """The unnormalized operation for one outcome of an instrument."""
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    instrument.outcomes[outcome]
    source = None if source is None else _layout(source)
    target = None if target is None else _layout(target)
    name = validate_selection(backend, device, precision)
    return OperatorMap._from_terms("instrument", (instrument, outcome), source=source, target=target,
                                   selection=(name, device, precision))
