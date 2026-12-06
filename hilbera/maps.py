"""Numerical, space-checked linear maps on operator coordinates."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from math import prod
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, LinAlgWarning, get_lapack_funcs, lu_factor, lu_solve
from scipy.sparse import csr_array, kron

from .algebra.expression import is_endomorphism
from .algebra.linear import Bra, Operator, SpaceError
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


@dataclass(frozen=True, slots=True, eq=False, init=False)
class OperatorMap:
    """A linear map with coefficient rows in the target and columns in the source."""

    source_layout: OperatorSpace
    target_layout: OperatorSpace
    _coefficients: NDArray[np.complex128] = field(repr=False)

    def __init__(self, source_layout: OperatorSpace, target_layout: OperatorSpace, _coefficients: ArrayLike):
        _require_layout(source_layout)
        _require_layout(target_layout)
        coefficients = np.asarray(_coefficients)
        expected = (target_layout.dim, source_layout.dim)
        if coefficients.shape != expected:
            raise ValueError(f"expected map coefficients of shape {expected}, got {coefficients.shape}")
        object.__setattr__(self, "source_layout", source_layout)
        object.__setattr__(self, "target_layout", target_layout)
        object.__setattr__(self, "_coefficients", _frozen_array(coefficients))

    def __matmul__(self, other: OperatorMap | Operator) -> OperatorMap | Operator:
        if isinstance(other, OperatorMap):
            if self.source_layout != other.target_layout:
                raise SpaceError("composition requires matching intermediate operator layouts")
            return OperatorMap(other.source_layout, self.target_layout, self._coefficients @ other._coefficients)
        if isinstance(other, Operator):
            if other.source == other.target and other.source != self.source_layout.space:
                return self._apply_locally(other)
            return self.target_layout.decode(self._coefficients @ self.source_layout.encode(other))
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
        if (self.source_layout, self.target_layout) != (other.source_layout, other.target_layout):
            raise SpaceError("addition requires matching source and target operator layouts")
        return OperatorMap(self.source_layout, self.target_layout, self._coefficients + other._coefficients)

    def __sub__(self, other: OperatorMap) -> OperatorMap:
        if not isinstance(other, OperatorMap):
            return NotImplemented
        if (self.source_layout, self.target_layout) != (other.source_layout, other.target_layout):
            raise SpaceError("subtraction requires matching source and target operator layouts")
        return OperatorMap(self.source_layout, self.target_layout, self._coefficients - other._coefficients)

    def solve(self, rhs: Operator) -> Operator:
        """Solve self @ x = rhs for an operator in the source layout (square maps only)."""
        if self.source_layout.dim != self.target_layout.dim:
            raise ValueError("solve requires a square operator map")
        coords = self.target_layout.encode(rhs)
        return self.source_layout.decode(lu_solve(_factor(self), coords, check_finite=False))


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


def identity_map(layout: OperatorSpace) -> OperatorMap:
    """Return the operator map that leaves the layout's coordinates unchanged."""
    _require_layout(layout)
    return OperatorMap(layout, layout, np.eye(layout.dim))


def _kraus_layout(layout: OperatorSpace | None, space: Space, endpoint: str) -> OperatorSpace:
    if layout is None:
        return OperatorSpace(space)
    _require_layout(layout)
    if layout.space != space:
        raise SpaceError(f"{endpoint} layout does not match the Kraus {endpoint} space")
    return layout


def kraus_map(operators: Iterable[Operator | Bra], *, source: OperatorSpace | None = None,
              target: OperatorSpace | None = None) -> OperatorMap:
    """Build X -> sum(K @ X @ K^dagger) with full layouts by default.

    The summed map must produce zero off-block entries on every source basis
    operator. No trace-preservation or completeness condition is imposed.
    """
    operators = tuple(operators)
    if not operators:
        raise ValueError("kraus_map requires at least one Kraus operator")
    if any(not isinstance(k, (Operator, Bra)) for k in operators):
        raise TypeError("Kraus terms must be operators or destructive bras")
    if source is not None:
        _require_layout(source)
        space = source.space
    elif all(is_endomorphism(k.expression) for k in operators):
        if target is not None:
            _require_layout(target)
        space = target.space if target is not None else common_space(tuple(k.expression for k in operators))
    else:
        space = operators[0].source
        if any(k.source != space for k in operators):
            raise SpaceError("rectangular Kraus terms must share a source space")
    if space is None:
        raise SpaceError("a joint source layout is required for these Kraus terms")
    try:
        operators = tuple(on(k, space) for k in operators)
    except SpaceError as error:
        role = "target" if source is None and target is not None else "source"
        raise SpaceError(f"Kraus {role} layout: {error}") from error
    first = operators[0]
    if first.target is None:
        raise SpaceError("a Kraus map to operator coordinates needs a surviving Hilbert space")
    if any((k.source, k.target) != (first.source, first.target) for k in operators):
        raise SpaceError("Kraus operators must share a source and target space")
    source = _kraus_layout(source, first.source, "source")
    target = _kraus_layout(target, first.target, "target")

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
    """Build the unnormalized linear map for one instrument outcome."""
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    if source is not None:
        _require_layout(source)
        instrument = place_instrument(instrument, source.space)
    elif instrument.source is not None:
        source = OperatorSpace(instrument.source)
    else:
        raise SpaceError("an instrument with unresolved space needs a joint source layout")
    return kraus_map(instrument.outcomes[outcome], source=source, target=target)
