"""Contextual linear maps on operators and their compiled coordinate forms."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from math import prod
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, LinAlgWarning, get_lapack_funcs, lu_factor, lu_solve
from scipy.sparse import csr_array, kron

from .algebra.expression import OPEN, is_endomorphism
from .algebra.linear import Bra, Operator, SpaceError, dag
from .algebra.placement import common_space, factors, on, replace_factor, tensor_axes
from .algebra.spaces import Space, SumSpace, require_space
from .measurement.instrument import Instrument, place_instrument
from .numerics.coordinates import Lowerer, _frozen_array, matrix, operator


def _covers_sum(space: Space, blocks: tuple[Space, ...]) -> bool:
    if not isinstance(space, SumSpace):
        return False
    # Match each block before expanding its children, so a nested sum can stay whole.
    pending = [space.right_space, space.left_space]
    for block in blocks:
        while pending:
            part = pending.pop()
            if part == block:
                break
            if not isinstance(part, SumSpace):
                return False
            pending.extend((part.right_space, part.left_space))
        else:
            return False
    return not pending


@dataclass(frozen=True, slots=True, init=False)
class OperatorSpace:
    """Column-stacked endomorphisms on a space, optionally block diagonal.

    Nonempty blocks must partition the declared direct sum in its existing
    order. A nested sum can be kept as one block or split into its summands.
    """

    space: Space
    blocks: tuple[Space, ...]
    indices: NDArray[np.intp] = field(compare=False, repr=False)

    def __init__(self, space: Space, *, blocks: Iterable[Space] = ()):
        require_space(space)
        blocks = tuple(blocks)
        for block in blocks:
            require_space(block)
        if blocks and not _covers_sum(space, blocks):
            raise SpaceError("blocks must cover the declared direct sum in order")

        if blocks:
            offset = 0
            parts = []
            for block in blocks:
                positions = np.arange(offset, offset + block.dim, dtype=np.intp)
                parts.append((positions[:, None] * space.dim + positions).ravel())
                offset += block.dim
            indices = np.concatenate(parts)
        else:
            indices = np.arange(space.dim**2, dtype=np.intp)

        object.__setattr__(self, "space", space)
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "indices", np.frombuffer(indices.tobytes(), dtype=np.intp))

    @property
    def dim(self) -> int:
        return self.indices.size

    def encode(self, op: Operator, *, check: bool = True) -> NDArray[np.complex128]:
        """Extract coordinates, rejecting any nonzero off-block entries unless check=False."""
        if not isinstance(op, Operator):
            raise TypeError("encode requires an Operator")
        if op.source != self.space or op.target != self.space:
            raise SpaceError("operator must act on the layout's declared space")
        flat = matrix(op).ravel(order="F")
        if not self.blocks:
            return flat
        coords = flat[self.indices]
        if check and np.count_nonzero(flat) != np.count_nonzero(coords):
            raise ValueError("operator has nonzero off-block entries")
        return coords

    def decode(self, coords: ArrayLike) -> Operator:
        """Build an operator with zero off-block entries, without normalization."""
        coords = np.asarray(coords)
        if coords.shape != (self.dim,):
            raise ValueError(f"expected operator coordinates of shape {(self.dim,)}, got {coords.shape}")
        if self.blocks:
            flat = np.zeros(self.space.dim**2, dtype=coords.dtype)
            flat[self.indices] = coords
        else:
            flat = coords
        entries = flat.reshape((self.space.dim, self.space.dim), order="F")
        return operator(entries, source=self.space, target=self.space)


def _require_layout(layout: OperatorSpace) -> None:
    if not isinstance(layout, OperatorSpace):
        raise TypeError("expected an OperatorSpace layout")


@dataclass(frozen=True, slots=True)
class _MatrixMap:
    source_layout: OperatorSpace
    target_layout: OperatorSpace
    coefficients: NDArray[np.complex128] = field(repr=False)


@dataclass(frozen=True, slots=True)
class _DeferredMap:
    apply: Callable[[Operator], Operator]
    prepare: Callable[[OperatorSpace], OperatorMap]


@dataclass(frozen=True, slots=True)
class _MapExpression:
    operation: str
    left: OperatorMap
    right: OperatorMap


@dataclass(frozen=True, eq=False, init=False)
class OperatorMap:
    """A linear map on operators, optionally compiled for concrete layouts."""

    _data: _MatrixMap | _DeferredMap | _MapExpression = field(repr=False)
    _default_space: Space | None
    _source_constraint: OperatorSpace | None = field(repr=False)

    def __init__(self, source_layout: OperatorSpace, target_layout: OperatorSpace, _coefficients: ArrayLike):
        _require_layout(source_layout)
        _require_layout(target_layout)
        coefficients = np.asarray(_coefficients)
        expected = (target_layout.dim, source_layout.dim)
        if coefficients.shape != expected:
            raise ValueError(f"expected map coefficients of shape {expected}, got {coefficients.shape}")
        object.__setattr__(self, "_data", _MatrixMap(source_layout, target_layout, _frozen_array(coefficients)))
        object.__setattr__(self, "_default_space", source_layout.space)
        object.__setattr__(self, "_source_constraint", source_layout)

    @classmethod
    def _deferred(cls, default_space: Space | None, apply: Callable[[Operator], Operator],
                  prepare: Callable[[OperatorSpace], OperatorMap]) -> OperatorMap:
        """Apply on the actual input space; prepare must compile on the supplied layout."""
        if default_space is not None:
            require_space(default_space)
        return cls._symbolic(_DeferredMap(apply, prepare), default_space)

    @classmethod
    def _symbolic(cls, data: _DeferredMap | _MapExpression, default_space: Space | None,
                  source_constraint: OperatorSpace | None = None) -> OperatorMap:
        result = object.__new__(cls)
        object.__setattr__(result, "_data", data)
        object.__setattr__(result, "_default_space", default_space)
        object.__setattr__(result, "_source_constraint", source_constraint)
        return result

    @property
    def source_layout(self) -> OperatorSpace:
        return self._concrete()._data.source_layout

    @property
    def target_layout(self) -> OperatorSpace:
        return self._concrete()._data.target_layout

    @property
    def _coefficients(self) -> NDArray[np.complex128]:
        return self._concrete()._data.coefficients

    def _concrete(self, *, space: Space | None = None, layout: OperatorSpace | None = None) -> OperatorMap:
        source = layout or self._source_constraint
        if space is not None and source is not None and source.space != space:
            raise SpaceError("compiled map source layout belongs to a different Hilbert space")
        if source is None:
            space = space or self._default_space
            if space is None:
                raise SpaceError("operator map needs a joint source layout for numerical inspection or solve")
            source = OperatorSpace(space)
        if isinstance(self._data, _MatrixMap) and source == self._source_constraint:
            return self
        return self._prepare_at(source)

    def _check_source(self, space: Space, layout: OperatorSpace | None) -> None:
        # None represents a full context carried by a symbolic operator.
        source = self._source_constraint
        if source is not None and (source.space != space or source.blocks != _blocks(layout)):
            if source.blocks and source.space != space:
                raise SpaceError("a block-restricted map cannot determine its action on a joint operator")
            raise SpaceError("operator map requires matching source and intermediate operator layouts")

    @lru_cache(maxsize=16)
    def _prepare_at(self, layout: OperatorSpace) -> OperatorMap:
        self._check_source(layout.space, layout)
        data = self._data
        if isinstance(data, _MatrixMap):
            return self
        if isinstance(data, _DeferredMap):
            result = data.prepare(layout)
            if not isinstance(result, OperatorMap) or not isinstance(result._data, _MatrixMap):
                raise TypeError("operator map preparation must return a compiled OperatorMap")
            if result.source_layout != layout:
                raise SpaceError("operator map preparation returned a different source layout")
            return result
        right = data.right._prepare_at(layout)
        intermediate = right.target_layout if data.operation == "composition" else layout
        left = data.left._prepare_at(intermediate)
        return left._combine(data.operation, right)

    def _apply_at(self, value: Operator, layout: OperatorSpace | None) -> tuple[Operator, OperatorSpace | None]:
        data = self._data
        if isinstance(data, _MatrixMap) and value.source != data.source_layout.space and not _blocks(layout):
            return self._apply_locally(value), None
        self._check_source(value.source, layout)
        if isinstance(data, _MatrixMap):
            coords = data.source_layout.encode(value)
            return data.target_layout.decode(data.coefficients @ coords), data.target_layout
        if isinstance(data, _DeferredMap):
            if layout is not None and layout.blocks:
                return self._prepare_at(layout)._apply_at(value, layout)
            result = data.apply(value)
            if not isinstance(result, Operator):
                raise SpaceError("operator map must return an operator on a surviving space")
            return _concrete_operator(result), None
        right, right_layout = data.right._apply_at(value, layout)
        if data.operation == "composition":
            return data.left._apply_at(right, right_layout)
        left, left_layout = data.left._apply_at(value, layout)
        if left.source != right.source or _blocks(left_layout) != _blocks(right_layout):
            raise SpaceError(f"{data.operation} requires matching target operator layouts")
        return (left + right if data.operation == "addition" else left - right), left_layout

    def __matmul__(self, other: OperatorMap | Operator) -> OperatorMap | Operator:
        if isinstance(other, OperatorMap):
            return self._combine("composition", other)
        if isinstance(other, Operator):
            other = _concrete_operator(other)
            if isinstance(self._data, _MatrixMap) and other.source != self._data.source_layout.space:
                return self._apply_at(other, None)[0]
            return self._apply_at(other, self._source_constraint)[0]
        return NotImplemented

    def _apply_locally(self, rho):
        if self.source_layout.blocks or self.target_layout.blocks:
            raise SpaceError("a block-restricted map cannot determine its action on a joint operator")
        source, target = self.source_layout.space, self.target_layout.space
        joint = rho.source
        rectangular = source != target
        axes = tensor_axes(source, joint, exact=rectangular)
        shape = tuple(space.dim for space in factors(joint))
        spectators = tuple(i for i in range(len(shape)) if i not in axes)
        rest = tuple(shape[i] for i in spectators)
        n = len(shape)
        pair_order = (*axes, *(n + i for i in axes), *spectators, *(n + i for i in spectators))
        # Each pair of spectator indices labels a block, not a marginal state.
        block = matrix(rho).reshape(shape + shape).transpose(pair_order)
        cols = block.reshape((source.dim, source.dim, prod(rest), prod(rest))).reshape(
            (source.dim**2, prod(rest)**2), order="F",
        )
        out = (self._coefficients @ cols).reshape((target.dim, target.dim, prod(rest), prod(rest)), order="F")
        active_shape = tuple(space.dim for space in factors(target))
        result_space = replace_factor(source, target, joint) if rectangular else joint
        output_axes = tuple(range(axes[0], axes[0] + len(active_shape))) if rectangular else axes
        m = len(factors(result_space))
        remaining = tuple(i for i in range(m) if i not in output_axes)
        out_order = (*output_axes, *(m + i for i in output_axes), *remaining, *(m + i for i in remaining))
        full = out.reshape(active_shape * 2 + rest * 2).transpose(np.argsort(out_order))
        return operator(full.reshape((result_space.dim, result_space.dim)), source=result_space, target=result_space)

    def __add__(self, other: OperatorMap) -> OperatorMap:
        if not isinstance(other, OperatorMap):
            return NotImplemented
        return self._combine("addition", other)

    def __sub__(self, other: OperatorMap) -> OperatorMap:
        if not isinstance(other, OperatorMap):
            return NotImplemented
        return self._combine("subtraction", other)

    def _combine(self, operation: str, other: OperatorMap) -> OperatorMap:
        left, right = self._data, other._data
        if isinstance(left, _MatrixMap) and isinstance(right, _MatrixMap):
            if operation == "composition":
                if left.source_layout != right.target_layout:
                    raise SpaceError("composition requires matching intermediate operator layouts")
                return OperatorMap(right.source_layout, left.target_layout, left.coefficients @ right.coefficients)
            if (left.source_layout, left.target_layout) != (right.source_layout, right.target_layout):
                raise SpaceError(f"{operation} requires matching source and target operator layouts")
            coefficients = (left.coefficients + right.coefficients if operation == "addition"
                            else left.coefficients - right.coefficients)
            return OperatorMap(left.source_layout, left.target_layout, coefficients)
        if operation == "composition":
            return self._symbolic(_MapExpression(operation, self, other), other._default_space,
                                  other._source_constraint)
        source, other_source = self._source_constraint, other._source_constraint
        if source is not None and other_source is not None and source != other_source:
            raise SpaceError(f"{operation} requires matching source operator layouts")
        source = source or other_source
        default = source.space if source is not None else None
        if default is None:
            candidates = {self._default_space, other._default_space} - {None}
            if len(candidates) == 1:
                default, = candidates
        return self._symbolic(_MapExpression(operation, self, other), default, source)

    def solve(self, rhs: Operator) -> Operator:
        """Solve self @ x = rhs for an operator in the source layout (square maps only)."""
        return self._concrete()._solve(rhs)

    def _solve(self, rhs: Operator) -> Operator:
        if self.source_layout.dim != self.target_layout.dim:
            raise ValueError("solve requires a square operator map")
        coords = self.target_layout.encode(rhs)
        return self.source_layout.decode(lu_solve(_factor(self), coords, check_finite=False))


def _blocks(layout: OperatorSpace | None) -> tuple[Space, ...]:
    return layout.blocks if layout is not None else ()


def _concrete_operator(value: Operator) -> Operator:
    source = value.source
    if source is None or source != value.target:
        raise SpaceError("operator map requires an endomorphism on a declared space")
    return on(value, source) if value.expression.source is OPEN else value


@lru_cache(maxsize=4)
def _factor(map_: OperatorMap):
    coefficients = map_._coefficients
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
    """Return the identity map on operators, optionally on a compiled layout."""
    if layout is None:
        return OperatorMap._deferred(None, lambda value: value, identity_map)
    _require_layout(layout)
    return OperatorMap(layout, layout, np.eye(layout.dim))


def _kraus_layout(layout: OperatorSpace | None, space: Space, endpoint: str) -> OperatorSpace:
    if layout is None:
        return OperatorSpace(space)
    _require_layout(layout)
    if layout.space != space:
        raise SpaceError(f"{endpoint} layout does not match the Kraus {endpoint} space")
    return layout


def _kraus_default(operators: tuple[Operator | Bra, ...]) -> Space | None:
    expressions = tuple(k.expression for k in operators)
    first = expressions[0]
    if first.source is not OPEN and all((expr.source, expr.target) == (first.source, first.target)
                                        for expr in expressions):
        return first.source
    if not any(isinstance(k, Bra) for k in operators):
        return common_space(expressions)
    return None


def kraus_map(operators: Iterable[Operator | Bra], *, source: OperatorSpace | None = None,
              target: OperatorSpace | None = None) -> OperatorMap:
    """Build X -> sum(K @ X @ K^dagger) in the input operator's context.

    Explicit layouts compile the map and require the summed action to preserve
    the declared target blocks. No trace-preservation condition is imposed.
    """
    operators = tuple(operators)
    if not operators:
        raise ValueError("kraus_map requires at least one Kraus operator")
    if any(not isinstance(k, (Operator, Bra)) for k in operators):
        raise TypeError("Kraus terms must be operators or destructive bras")
    if source is not None:
        _require_layout(source)
    if target is not None:
        _require_layout(target)
    role = "target" if source is None and target is not None else "source"
    default = None

    def bind(space):
        try:
            return tuple(on(k, space) for k in operators)
        except SpaceError as error:
            raise SpaceError(f"Kraus {role} layout: {error}") from error

    if source is None:
        if target is not None and all(is_endomorphism(k.expression) for k in operators):
            source = OperatorSpace(target.space)
        else:
            default = _kraus_default(operators)
            if target is not None:
                if default is None:
                    raise SpaceError("a joint source layout is required for these Kraus terms")
                source = OperatorSpace(default)
    return _kraus_action(default, bind, source, target)


def _kraus_target(operators: tuple[Operator | Bra, ...]) -> Space:
    first = operators[0]
    if first.target is None:
        raise SpaceError("a Kraus map to operator coordinates needs a surviving Hilbert space")
    if any((k.source, k.target) != (first.source, first.target) for k in operators):
        raise SpaceError("Kraus operators must share a source and target space")
    return first.target


def _kraus_action(default: Space | None, bind: Callable[[Space], tuple[Operator | Bra, ...]],
                  source: OperatorSpace | None, target: OperatorSpace | None) -> OperatorMap:
    def prepare(layout):
        return _compile_kraus(bind(layout.space), layout, target)

    def apply(value):
        terms = bind(value.source)
        _kraus_target(terms)
        result = terms[0] @ value @ dag(terms[0])
        for k in terms[1:]:
            result = result + k @ value @ dag(k)
        return result

    return prepare(source) if source is not None else OperatorMap._deferred(default, apply, prepare)


def _compile_kraus(operators: tuple[Operator | Bra, ...], source: OperatorSpace,
                   target: OperatorSpace | None) -> OperatorMap:
    target_space = _kraus_target(operators)
    _kraus_layout(source, operators[0].source, "source")
    target = _kraus_layout(target, target_space, "target")

    lower = Lowerer()
    matrices = tuple(lower(k.expression) for k in operators)
    coefficients = np.empty((target.dim, source.dim), dtype=complex)
    offset = column = 0
    for block in source.blocks or (source.space,):
        width = block.dim**2
        image = csr_array((target.space.dim**2, width), dtype=complex)
        # In column-stacked order, vec(K X K^dagger) = (conj(K) kron K) vec(X).
        # Form only columns belonging to one source block at a time.
        for k in matrices:
            restricted = k[:, offset:offset + block.dim]
            image += kron(restricted.conj(), restricted, format="csr")
        if target.blocks:
            retained = image[target.indices, :]
            if image.count_nonzero() != retained.count_nonzero():
                raise ValueError("Kraus map produces off-block entries in the target layout")
            image = retained
        coefficients[:, column:column + width] = image.toarray()
        offset += block.dim
        column += width
    return OperatorMap(source, target, coefficients)


def instrument_map(instrument: Instrument, outcome: Hashable, *, source: OperatorSpace | None = None,
                   target: OperatorSpace | None = None) -> OperatorMap:
    """Build the unnormalized map for one outcome, taking context from its input."""
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    instrument.outcomes[outcome]  # Reject unknown outcomes even without a source layout.
    if source is not None:
        _require_layout(source)
    if target is not None:
        _require_layout(target)
    default = instrument.source
    if source is None and default is None:
        terms = tuple(k for group in instrument.outcomes.values() for k in group)
        if target is not None and all(is_endomorphism(k.expression) for k in terms):
            default = target.space
        else:
            default = _kraus_default(terms)
    if source is None and target is not None:
        if default is None:
            raise SpaceError("an instrument with unresolved space needs a joint source layout")
        source = OperatorSpace(default)

    def bind(space):
        return place_instrument(instrument, space).outcomes[outcome]

    return _kraus_action(default, bind, source, target)
