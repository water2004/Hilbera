"""Symbolic linear maps on operators, with independent layout binding and execution."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from weakref import ReferenceType, ref
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import LinAlgError, LinAlgWarning, get_lapack_funcs, lu_factor, lu_solve
from scipy.sparse import hstack, kron

from .algebra.linear import Bra, Operator, SpaceError, dag
from .algebra.placement import factors, on, replace_factor, tensor_axes
from .algebra.spaces import Space
from .dynamics.backend import Backend, CompiledDynamics
from .dynamics.model import Dynamics
from .dynamics.preparation import dynamics_space, operator_flow, prepare_dynamics, silent_channels, target_space
from .measurement.instrument import Instrument, kraus_source, place_instrument, place_kraus, validate_kraus
from .numerics.coordinates import Lowerer, frozen_matrix
from .numerics.operator_space import (
    OperatorSpace, kraus_action, matrix_from_action, require_layout, restore_tensor_columns, tensor_columns,
)


@dataclass(frozen=True, slots=True)
class EvolutionInterval:
    model: Dynamics | CompiledDynamics
    start: float
    duration: float
    no_jump: tuple[Operator, ...]
    backend: Backend | None
    rtol: float
    atol: float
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
        coefficients = np.asarray(coefficients)
        expected = (target_layout.dim, source_layout.dim)
        if coefficients.shape != expected:
            raise ValueError(f"expected map coefficients of shape {expected}, got {coefficients.shape}")
        self._set("coordinates", (frozen_matrix(coefficients),), source_layout, target_layout, None)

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
                    operators, output = place_kraus(terms, source.space)
                else:
                    instrument, outcome = terms
                    placed = place_instrument(instrument, source.space)
                    operators, output = placed.outcomes[outcome], placed.target
            except SpaceError as error:
                raise SpaceError(f"Kraus source layout does not match input space: {error}") from error
            if output is None:
                raise SpaceError("an operator map needs a surviving Hilbert space")
            target = self._target or OperatorSpace(output)
            if target.space != output:
                raise SpaceError("Kraus target layout does not match the output space")
            return _BoundMap("kraus", operators, source, target)

        left, right = terms
        right = right._bind(source)
        left = left._bind(right.target if kind == "compose" else source)
        if kind != "compose" and left.target != right.target:
            raise SpaceError(f"{_OPERATION_NAMES[kind]} requires matching target operator layouts")
        return _BoundMap(kind, (left, right), source, left.target)

    def _prepare(self, *, space=None, layout=None):
        bound = self._bind(self._input_layout(space, layout))
        bound.prepare()
        if self._bound is bound:
            return self
        return self._from_terms(self._kind, self._terms, source=self._source, target=self._target, bound=bound)

    def matrix(self, *, space: Space | None = None, layout: OperatorSpace | None = None):
        """Explicitly materialize a matrix in the source and target layouts."""
        return _coordinates(self._bind(self._input_layout(space, layout))).copy()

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
        return bound.target.decode(bound.apply(bound.source.encode(other)))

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
        coords = bound.target.encode(rhs)
        return source.decode(lu_solve(_factor(bound), coords, check_finite=False))


_OPERATION_NAMES = {"compose": "composition", "add": "addition", "subtract": "subtraction"}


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
    _matrix: ReferenceType | None = field(default=None, init=False, repr=False)

    @cached_property
    def _numerical(self):
        if self.kind == "evolution":
            interval, model, silent = self.terms
            if not interval.duration:
                return None
            compiled = prepare_dynamics(model, interval.backend, layout=self.source)
            return operator_flow(compiled, self.source, silent)
        if self.kind == "kraus":
            lower = Lowerer()
            operators = tuple(lower(k.expression) for k in self.terms)
            if self.target.blocks:
                _check_kraus_blocks(self.source, self.target, operators)
            return operators
        return None

    def prepare(self):
        if self.kind in ("compose", "add", "subtract"):
            for child in self.terms:
                child.prepare()
        elif self.kind == "local":
            self.terms[0].prepare()
        elif self.kind in ("evolution", "kraus"):
            _ = self._numerical

    def apply(self, coordinates):
        if self._matrix is not None and (matrix := self._matrix()) is not None:
            return matrix @ coordinates
        kind, terms = self.kind, self.terms
        if kind == "identity":
            return coordinates
        if kind == "coordinates":
            return terms[0] @ coordinates
        if kind == "evolution":
            interval = terms[0]
            flow = self._numerical
            return coordinates if flow is None else flow.apply(
                coordinates, interval.start, interval.duration, **interval.options)
        if kind == "compose":
            return terms[0].apply(terms[1].apply(coordinates))
        if kind in ("add", "subtract"):
            left, right = (term.apply(coordinates) for term in terms)
            return left + right if kind == "add" else left - right
        if coordinates.ndim == 2:
            return np.column_stack([self.apply(column) for column in coordinates.T])
        if kind == "local":
            inner, axes, output_axes = terms
            columns = tensor_columns(coordinates, self.source.space, axes)
            return restore_tensor_columns(inner.apply(columns), self.target.space, output_axes)
        rho = self.source._unpack(coordinates)
        return self.target._pack(kraus_action(self._numerical, rho), check=False)


def _block_slices(layout):
    offset = 0
    for block in layout.blocks or (layout.space,):
        yield slice(offset, offset + block.dim)
        offset += block.dim


def _check_kraus_blocks(source, target, operators):
    # For each source block X, a forbidden output block is sum(K_a X K_b^dag).
    # Test its coefficients as cross products of flattened K blocks, in bounded
    # batches. Inspect the sum so independent Kraus terms may cancel leakage.
    target_slices = tuple(_block_slices(target))
    for columns in _block_slices(source):
        blocks = [tuple(k[rows, columns] for k in operators) for rows in target_slices]
        for i, a in enumerate(blocks):
            for b in blocks[:i]:
                overlaps = [(u, v) for u, v in zip(a, b, strict=True) if u.nnz and v.nnz]
                if not overlaps:
                    continue
                left, right = zip(*overlaps, strict=True)
                left = hstack([k.reshape((-1, 1)) for k in left], format="csr")
                right = hstack([k.reshape((-1, 1)).conj() for k in right], format="csr").T
                batch = max(1, 8192 // right.shape[1])
                for first in range(0, left.shape[0], batch):
                    if (left[first:first + batch] @ right).count_nonzero():
                        raise ValueError("Kraus map produces off-block entries in the target layout")


def _kraus_images(source, operators):
    for columns in _block_slices(source):
        restricted = (k[:, columns] for k in operators)
        terms = (kron(k.conj(), k, format="csr") for k in restricted)
        first = next(terms)
        yield sum(terms, first)


@lru_cache(maxsize=12)
def _coordinates(bound):
    kind, terms = bound.kind, bound.terms
    if kind == "coordinates":
        value = terms[0]
    elif kind == "identity":
        value = np.eye(bound.source.dim, dtype=complex)
    elif kind == "kraus":
        value = np.empty((bound.target.dim, bound.source.dim), dtype=complex)
        first = 0
        for image in _kraus_images(bound.source, bound._numerical):
            last = first + image.shape[1]
            if bound.target.blocks:
                image = image[bound.target.indices, :]
            value[:, first:last] = image.toarray()
            first = last
    elif kind == "evolution":
        interval = terms[0]
        flow = bound._numerical
        value = np.eye(bound.source.dim, dtype=complex) if flow is None else flow.matrix(
            interval.start, interval.duration, **interval.options)
    elif kind in ("compose", "add", "subtract"):
        left, right = map(_coordinates, terms)
        value = left @ right if kind == "compose" else left + right if kind == "add" else left - right
    else:
        value = matrix_from_action(bound.apply, bound.source.dim, bound.target.dim)
    object.__setattr__(bound, "_matrix", ref(value))
    return value


@lru_cache(maxsize=4)
def _factor(bound: _BoundMap):
    coefficients = _coordinates(bound)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        try:
            factor = lu_factor(coefficients, check_finite=False)
        except LinAlgWarning as error:
            raise LinAlgError("operator map is singular") from error
    estimate = get_lapack_funcs("gecon", (factor[0],))
    rcond, info = estimate(factor[0], np.linalg.norm(coefficients, 1))
    if info != 0 or not np.isfinite(rcond) or rcond <= 0:
        raise LinAlgError("operator map is numerically singular")
    if rcond < np.finfo(coefficients.real.dtype).eps:
        warnings.warn(f"operator map is ill-conditioned (rcond={rcond:g})", LinAlgWarning, stacklevel=3)
    return factor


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
