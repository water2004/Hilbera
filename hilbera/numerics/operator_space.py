"""Coordinates for linear density maps, independently of their execution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from math import prod

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..algebra.expression import OPEN
from ..algebra.linear import Operator, SpaceError
from ..algebra.placement import factors
from ..algebra.spaces import Space, SumSpace, require_space
from .coordinates import matrix, operator


def _covers_sum(space: Space, blocks: tuple[Space, ...]) -> bool:
    if not isinstance(space, SumSpace):
        return False
    # A nested direct sum may be retained whole, or split into its children.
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


@dataclass(frozen=True, init=False)
class OperatorSpace:
    """Column-stacked endomorphisms, optionally on an ordered direct-sum partition."""

    space: Space
    blocks: tuple[Space, ...]

    def __init__(self, space: Space, *, blocks: Iterable[Space] = ()):
        require_space(space)
        blocks = tuple(blocks)
        for block in blocks:
            require_space(block)
        if blocks and not _covers_sum(space, blocks):
            raise SpaceError("blocks must cover the declared direct sum in order")
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "blocks", blocks)

    @property
    def dim(self) -> int:
        return sum(block.dim**2 for block in self.blocks) if self.blocks else self.space.dim**2

    @cached_property
    def indices(self) -> NDArray[np.intp]:
        """Immutable indices into the full column-stacked coordinates."""
        if self.blocks:
            offset = 0
            parts = []
            for block in self.blocks:
                positions = np.arange(offset, offset + block.dim, dtype=np.intp)
                parts.append((positions[:, None] * self.space.dim + positions).ravel())
                offset += block.dim
            indices = np.concatenate(parts)
        else:
            indices = np.arange(self.dim, dtype=np.intp)
        return np.frombuffer(indices.tobytes(), dtype=np.intp)

    def _pack(self, entries, *, check=True):
        flat = entries.ravel(order="F")
        if not self.blocks:
            return flat
        coords = flat[self.indices]
        if check and np.count_nonzero(flat) != np.count_nonzero(coords):
            raise ValueError("operator has nonzero off-block entries")
        return coords

    def _unpack(self, coords):
        if coords.shape != (self.dim,):
            raise ValueError(f"expected operator coordinates of shape {(self.dim,)}, got {coords.shape}")
        if self.blocks:
            flat = np.zeros(self.space.dim**2, dtype=coords.dtype)
            flat[self.indices] = coords
        else:
            flat = coords
        return flat.reshape((self.space.dim, self.space.dim), order="F")

    def encode(self, op: Operator, *, check: bool = True) -> NDArray[np.complex128]:
        """Extract coordinates; allow off-block projection only with check=False."""
        if not isinstance(op, Operator):
            raise TypeError("encode requires an Operator")
        if op.expression.source is OPEN:
            entries = matrix(op, space=self.space)
        else:
            if op.source != self.space or op.target != self.space:
                raise SpaceError("operator must act on the layout's declared space")
            entries = matrix(op)
        return self._pack(entries, check=check)

    def decode(self, coords: ArrayLike) -> Operator:
        """Build an operator with zero off-block entries, without normalization."""
        return operator(self._unpack(np.asarray(coords)), source=self.space, target=self.space)


def require_layout(layout: OperatorSpace) -> None:
    if not isinstance(layout, OperatorSpace):
        raise TypeError("expected an OperatorSpace layout")


def kraus_action(operators, entries):
    """Apply the Kraus sum to dense or sparse operator coordinates."""
    return sum((k.conj() @ (k @ entries).T).T for k in operators)


def _tensor_geometry(space, axes):
    dims = tuple(factor.dim for factor in factors(space))
    n = len(dims)
    spectators = tuple(i for i in range(n) if i not in axes)
    active = prod(dims[i] for i in axes)
    rest = prod(dims[i] for i in spectators)
    order = (*axes, *(n + i for i in axes), *spectators, *(n + i for i in spectators))
    return dims, active, rest, order


def tensor_columns(coords, space, axes):
    """Active operator coordinates, one column for each pair of spectator indices."""
    dims, active, rest, order = _tensor_geometry(space, axes)
    entries = coords.reshape((space.dim, space.dim), order="F")
    blocks = entries.reshape(dims * 2).transpose(order)
    return blocks.reshape((active, active, rest, rest)).reshape((active**2, rest**2), order="F")


def restore_tensor_columns(columns, space, axes):
    dims, active, rest, order = _tensor_geometry(space, axes)
    blocks = columns.reshape((active, active, rest, rest), order="F")
    entries = blocks.reshape(tuple((dims * 2)[i] for i in order)).transpose(np.argsort(order))
    return entries.reshape((space.dim, space.dim)).ravel(order="F")


def matrix_from_action(apply, source_dim, target_dim=None):
    """Materialize a linear action in batches, bounding integration workspace."""
    value = np.empty((source_dim if target_dim is None else target_dim, source_dim), dtype=complex)
    batch = max(1, 8192 // source_dim)
    for first in range(0, source_dim, batch):
        last = min(first + batch, source_dim)
        basis = np.zeros((source_dim, last - first), dtype=complex)
        basis[np.arange(first, last), np.arange(last - first)] = 1
        value[:, first:last] = apply(basis)
    return value
