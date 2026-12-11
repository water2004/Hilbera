"""Public language views of native linear maps on full operator domains."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from numbers import Integral, Number
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from . import _core
from .algebra.expression import OPEN, number, wrap_expression
from .algebra.linear import Operator, Scalar, SpaceError, _Linear, _scalar, dag, from_native, from_node
from .algebra.placement import ContextRequired, place_square, resolve_ambient
from .algebra.spaces import Space, require_space, wrap_space
from .dynamics.backend import Backend
from .dynamics.model import Dynamics, wrap_dynamics
from .measurement.instrument import Instrument, kraus_group, place_kraus, wrap_instrument
from .numerics.coordinates import _numpy, export_array, frozen_matrix
from .numerics.execution import validate_selection
from .numerics.lowering import numeric_value, storage_info
from .numerics.map_execution import coordinates, select_plan, execute_map
from .numerics.density_coordinates import DensityCoordinates

_UNPINNED = (None, None, None)
_map_views = WeakValueDictionary()
_bound_views = WeakValueDictionary()

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def _native_space(value):
    if value is None:
        return _core.MathSpace()
    if isinstance(value, DensityCoordinates):
        if value.restricted:
            raise ValueError("restricted OperatorSpace map domains are no longer supported; "
                             "use an explicit mathematical projection or retain the old version to export the map")
        value = value.space
    require_space(value)
    return value._native


class EvolutionInterval:
    __slots__ = ("_native",)

    def __init__(self, model, start, duration, no_jump, adapter, rtol, atol, max_step, segments):
        selectors = tuple(int(value) if isinstance(value, Integral) and not isinstance(value, bool)
                          else value._expression._native if isinstance(value, Operator) else value
                          for value in no_jump)
        object.__setattr__(self, "_native", _core.make_evolution_interval(
            model._native, start, duration, selectors, adapter, rtol, atol, max_step, tuple(segments)))

    def __setattr__(self, name, value):
        raise AttributeError("evolution intervals are immutable")

    @property
    def model(self):
        return wrap_dynamics(self._native.model)

    @property
    def no_jump(self):
        return tuple(from_node(wrap_expression(item)) if isinstance(item, _core.NativeExpression) else item
                     for item in self._native.no_jump)

    @property
    def start(self): return self._native.start
    @property
    def duration(self): return self._native.duration
    @property
    def adapter(self): return self._native.adapter
    @property
    def rtol(self): return self._native.rtol
    @property
    def atol(self): return self._native.atol
    @property
    def max_step(self): return self._native.max_step
    @property
    def segments(self): return tuple(self._native.segments)

    @property
    def options(self):
        return dict(rtol=self.rtol, atol=self.atol, max_step=self.max_step)

    def __reduce__(self):
        return EvolutionInterval, (self.model, self.start, self.duration, self.no_jump, self.adapter,
                                   self.rtol, self.atol, self.max_step, self.segments)

    def __setstate__(self, state):
        raise ValueError("unsupported serialized evolution interval; recreate the model with this version")


def wrap_interval(native):
    result = object.__new__(EvolutionInterval)
    object.__setattr__(result, "_native", native)
    return result


def _map_terms(native, *, bound=False):
    kind = native.kind
    if kind == "identity": return ()
    if kind == "coordinates": return (native.coordinates,)
    if kind == "evolution":
        interval = wrap_interval(native.interval)
        return (interval, tuple(native.silent)) if bound else (interval,)
    if kind == "kraus":
        terms = tuple(from_node(wrap_expression(expr)) for expr in native.amplitudes)
        return (terms, None) if bound else terms
    if kind == "bilateral":
        return tuple(from_node(wrap_expression(expr)) for expr in native.amplitudes)
    if kind == "instrument":
        instrument = wrap_instrument(native.instrument)
        return instrument, instrument._labels[native.outcome]
    child_views = tuple(_wrap_bound(item) if bound else wrap_map(item) for item in native.children)
    if kind == "scale": return child_views[0], native.coefficient
    if kind == "local": return child_views[0], tuple(native.input_axes), tuple(native.output_axes)
    return child_views


class OperatorMap:
    """An immutable native expression for a linear map on full operator spaces."""
    __slots__ = ("_native", "__weakref__")

    def __init__(self):
        raise TypeError("construct an OperatorMap with operator_map, evolution_map, kraus_map, instrument_map or identity_map")

    def __setattr__(self, name, value):
        raise AttributeError("operator maps are immutable")

    @classmethod
    def _from_terms(cls, kind, terms=(), *, source=None, target=None, selection=_UNPINNED):
        children, amplitudes, instrument, outcome, interval, data, coefficient = (), (), None, 0, None, None, 1 + 0j
        if kind in ("compose", "add", "subtract"):
            children = tuple(child._native for child in terms)
        elif kind == "scale":
            children, coefficient = (terms[0]._native,), terms[1]
        elif kind in ("kraus", "bilateral"):
            amplitudes = tuple(term._expression._native for term in terms)
        elif kind == "instrument":
            instrument = terms[0]._native
            outcome = terms[0]._lookup[terms[1]]
        elif kind == "evolution":
            interval = terms[0]._native
        elif kind == "coordinates":
            data, = terms
        native = _core.make_operator_map(kind, children, _native_space(source), _native_space(target),
                                         amplitudes, instrument, outcome, interval, data, coefficient,
                                         None if selection == _UNPINNED else selection)
        return wrap_map(native)

    @property
    def _kind(self): return self._native.kind
    @property
    def _terms(self): return _map_terms(self._native)
    @property
    def _source(self):
        space = wrap_space(self._native.source)
        return None if space is None else DensityCoordinates(space)
    @property
    def _target(self):
        space = wrap_space(self._native.target)
        return None if space is None else DensityCoordinates(space)
    @property
    def _selection(self):
        return self._native.selection or _UNPINNED

    @property
    def source(self):
        return wrap_space(self._native.bind(self._native.input_space()).source)

    @property
    def target(self):
        return wrap_space(self._native.bind(self._native.input_space()).target)

    def _input_layout(self, space=None):
        return DensityCoordinates(wrap_space(self._native.input_space(_native_space(space))))

    def _bind(self, source):
        return _wrap_bound(self._native.bind(_native_space(source)))

    def _bind_layout(self, source, output_space=None):
        return _wrap_bound(self._native.bind(_native_space(source), _native_space(output_space)))

    def _select(self, source, target=None):
        return self._bind_layout(source, target)

    def _source_for(self, target):
        return DensityCoordinates(wrap_space(self._native.source_for(_native_space(target))))

    def _matrix(self, *, space=None, backend=None, device=None, precision=None):
        bound = self._bind(self._input_layout(space))
        plan = select_plan(bound, (), backend, device, precision)
        result = export_array(plan.output, coordinates(plan))
        if not _numpy().isfinite(result).all():
            raise ValueError("non-finite operator map coordinates")
        return result

    def _combine(self, kind, other):
        if not isinstance(other, OperatorMap):
            return NotImplemented
        return wrap_map(self._native.combine(kind, other._native))

    def __matmul__(self, other):
        if isinstance(other, OperatorMap):
            return self._combine("compose", other)
        if not isinstance(other, (Operator, Scalar, Number)):
            return NotImplemented
        return apply(self, other)

    def __add__(self, other): return self._combine("add", other)
    def __sub__(self, other): return self._combine("subtract", other)

    def __mul__(self, coefficient):
        if not isinstance(coefficient, Number): return NotImplemented
        return wrap_map(self._native.scaled(number(coefficient)))

    __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __truediv__(self, divisor):
        if not isinstance(divisor, Number): return NotImplemented
        return self * (1 / number(divisor))

    def __repr__(self): return "OperatorMap()"
    def __hash__(self): return self._native.id
    def __eq__(self, other):
        return self is other or isinstance(other, OperatorMap) and self._native.id == other._native.id

    def __reduce__(self):
        return _restore_map, (1, self._kind, self._terms, wrap_space(self._native.source),
                              wrap_space(self._native.target), self._selection)

    def __setstate__(self, state):
        raise ValueError("unsupported serialized OperatorMap schema; recreate the map with this version")


def _restore_map(version, kind, terms, source, target, selection):
    if version != 1:
        raise ValueError("unsupported serialized OperatorMap schema; recreate the map with this version")
    return OperatorMap._from_terms(kind, terms, source=source, target=target, selection=selection)


def wrap_map(native):
    known = _map_views.get(native.id)
    if known is not None: return known
    result = object.__new__(OperatorMap)
    object.__setattr__(result, "_native", native)
    _map_views[native.id] = result
    return result


class _BoundMap:
    """Inspection view for external Python adapters, never an owning math DAG."""
    def __init__(self, native): self._native = native
    @property
    def kind(self): return self._native.kind
    @property
    def terms(self): return _map_terms(self._native, bound=True)
    @property
    def source(self): return DensityCoordinates(wrap_space(self._native.source))
    @property
    def target(self): return DensityCoordinates(wrap_space(self._native.target))
    @property
    def selection(self): return self._native.selection or _UNPINNED

    @property
    def support_terms(self):
        return tuple(wrap_expression(expr) for expr in self._native.amplitudes)


def _wrap_bound(native):
    known = _bound_views.get(native.id)
    if known is not None: return known
    result = _BoundMap(native)
    _bound_views[native.id] = result
    return result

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
    expression = other._native_expression
    native = execute_map(mapping._native, expression, backend, device, precision)
    return other if native is expression else from_native(native)


def solve(mapping: OperatorMap, rhs: Operator | Scalar | Number, *, space: Space | None = None,
          backend=None, device=None, precision=None, rtol=None, atol=None) -> Operator | Scalar:
    """Solve the complete invertible map without changing the RHS weight.

    Native analysis selects local, sparse block, certified iterative or bounded
    dense execution. ``atol`` defaults to zero to preserve tiny branch weights;
    ``rtol`` defaults to 1e-9 (FP64) or 3e-5 (FP32).
    """
    if not isinstance(mapping, OperatorMap):
        raise TypeError("solve requires an OperatorMap")
    if not isinstance(rhs, (Operator, Scalar)):
        if isinstance(rhs, Number):
            rhs = _scalar(rhs)
            if rhs is NotImplemented:
                raise TypeError("a scalar rhs must be a finite number, not a boolean")
        else:
            raise SpaceError("rhs must be an endomorphism on the map's target space")
    if space is not None:
        require_space(space)
    native = execute_map(mapping._native, rhs._native_expression, backend, device, precision,
                         solve=True, space=None if space is None else space._native, rtol=rtol, atol=atol)
    return from_native(native)


def _layout(endpoint: Space) -> DensityCoordinates:
    if isinstance(endpoint, DensityCoordinates):
        raise TypeError("numerical coordinates are not a public map endpoint; declare a Hilbert Space. "
                        "Express projection with kraus_map; restricted operator domains are not supported.")
    if isinstance(endpoint, Space):
        return DensityCoordinates(endpoint)
    raise TypeError("map endpoints must be a Hilbert Space")


def operator_map(entries: ArrayLike | None = None, *, source: Space | None = None,
                 target: Space | None = None, left: _Linear | Number | None = None,
                 right: _Linear | Number | None = None) -> OperatorMap:
    """Construct a linear map on complete operator spaces.

    ``operator_map(entries, source=H)`` imports column-stacked coordinates.
    ``operator_map(left=A, right=B)`` represents ``X -> A @ X @ B``;
    an omitted factor is identity. There is no implicit adjoint on ``right``.
    Physical endpoints are inferred from the factors or declared with
    ``source`` and ``target``. A rectangular left factor requires a matching
    right factor so that the result is an endomorphism of the target space.
    """
    if left is not None or right is not None:
        if entries is not None:
            raise TypeError("operator_map accepts either coordinates or left/right factors")
        factors = []
        for value in (left, right):
            if value is None:
                value = _scalar(1)
            elif not isinstance(value, _Linear):
                value = _scalar(value) if isinstance(value, Number) else NotImplemented
                if value is NotImplemented:
                    raise TypeError("left/right factors must be Hilbert linear maps or finite scalars")
            factors.append(value)
        return OperatorMap._from_terms("bilateral", (factors[0], dag(factors[1])),
                                       source=source, target=target)
    if entries is None:
        raise TypeError("operator_map requires coordinates or a left/right factor")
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
