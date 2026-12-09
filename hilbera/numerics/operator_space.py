"""Coordinates for linear density maps, independently of their execution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING

from ..algebra.expression import OPEN
from ..algebra.linear import Operator, Scalar, SpaceError
from ..algebra.spaces import UNIT, Space, SumSpace, require_space, sectors
from .basis_order import column_permutation, invert_indices, tensor_geometry
from .coordinates import _hilbert_matrix, matrix, operator

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def _covers_sum(space, blocks):
    if not isinstance(space, SumSpace):
        return False
    parts = tuple(part for block in blocks for part in sectors(block))
    return len(parts) == len(set(parts)) and set(parts) == set(sectors(space))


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
            raise SpaceError("blocks must partition the declared direct-sum sectors exactly once")
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "blocks", blocks)

    def __getstate__(self):
        return {"space": self.space, "blocks": self.blocks}

    def __setstate__(self, state):
        # Old pickles may include a cached NumPy index vector; restored NumPy
        # buffers are writable. Derive all coordinate indices from the layout.
        self.__init__(state["space"], blocks=state["blocks"])

    @property
    def dim(self) -> int:
        return sum(block.dim**2 for block in self.blocks) if self.blocks else self.space.dim**2

    @cached_property
    def _block_rows(self):
        """Each block's canonical coordinates in the ambient Hilbert basis."""
        if not self.blocks:
            return (tuple(range(self.space.dim)),)
        offsets, offset = {}, 0
        for part in sectors(self.space):
            offsets[part] = offset
            offset += part.dim
        return tuple(tuple(offsets[part] + i for part in sectors(block) for i in range(part.dim))
                     for block in self.blocks)

    @cached_property
    def _positions(self):
        if self.blocks:
            return tuple(row + col * self.space.dim for positions in self._block_rows
                         for col in positions for row in positions)
        return range(self.dim)

    @cached_property
    def indices(self) -> NDArray:
        """Export the indices into full column-stacked coordinates."""
        import numpy as np

        indices = np.asarray(self._positions, dtype=np.intp)
        return np.frombuffer(indices.tobytes(), dtype=np.intp)

    def _pack(self, entries, *, check=True):
        import numpy as np

        flat = entries.ravel(order="F")
        if not self.blocks:
            return flat
        coords = flat[self.indices]
        if check and np.count_nonzero(flat) != np.count_nonzero(coords):
            raise ValueError("operator has nonzero off-block entries")
        return coords

    def _unpack(self, coords):
        import numpy as np

        if coords.shape != (self.dim,):
            raise ValueError(f"expected operator coordinates of shape {(self.dim,)}, got {coords.shape}")
        if self.blocks:
            flat = np.zeros(self.space.dim**2, dtype=coords.dtype)
            flat[self.indices] = coords
        else:
            flat = coords
        return flat.reshape((self.space.dim, self.space.dim), order="F")

    def encode(self, op: Operator | Scalar, *, check: bool = True, backend=None, device=None, precision=None) -> NDArray:
        """Extract coordinates; allow off-block projection only with check=False."""
        if not isinstance(check, bool):
            raise TypeError("check must be True or False")
        if isinstance(op, Scalar) and self.space is UNIT:
            return self._pack(_hilbert_matrix(op, None, backend, device, precision), check=check)
        if not isinstance(op, Operator):
            raise TypeError("encode requires an Operator, or a Scalar on the tensor unit")
        space = self.space if op._expression.source is OPEN else None
        if space is None and (op.source != self.space or op.target != self.space):
            raise SpaceError("operator must act on the layout's declared space")
        entries = matrix(op, space=space, backend=backend, device=device, precision=precision)
        return self._pack(entries, check=check)

    def decode(self, coords: ArrayLike) -> Operator | Scalar:
        """Restore an operator (a Scalar on UNIT), without normalization."""
        import numpy as np

        return operator(self._unpack(np.asarray(coords)), source=self.space)


def pack(layout, data, exe, *, check=True):
    n = layout.space.dim
    values = data.view(n * n, 1)
    if not layout.blocks:
        return values
    r = exe.runtime
    ix = layout_index(layout, 1, exe)
    result = r.gather(values, ix, layout.dim, 1)
    if check:
        restored = r.place([result], [ix], n * n, 1)
        if r.max_abs(r.linear([values, restored], [1, -1])) != 0:
            raise ValueError("operator has nonzero off-block entries")
    return result


def includes_layout(target, source):
    """Whether every coordinate in source is also present in target."""
    if target.space != source.space:
        return False
    if not target.blocks or target == source:
        return True
    if not source.blocks:
        return len(target.blocks) == 1 and target.blocks[0] == target.space

    groups = tuple(frozenset(sectors(block)) for block in target.blocks)
    return all(any(set(sectors(block)).issubset(group) for group in groups) for block in source.blocks)


def expand_layout(source, target, columns, exe):
    """Embed a narrower layout into a compatible one, with zero new entries."""
    if not target.blocks:
        return unpack(source, columns, exe).view(target.dim, columns.cols)
    ix = _layout_embedding(source, target, columns.cols, exe)
    return exe.runtime.place([columns], [ix], target.dim, columns.cols)


@lru_cache(maxsize=24)
def _layout_embedding(source, target, columns, exe):
    positions = {index: row for row, index in enumerate(target._positions)}
    rows = [positions[index] for index in source._positions]
    return exe.runtime.indices([col * target.dim + row for col in range(columns) for row in rows])


def pack_columns(layout, columns, exe):
    """Compress a batch already proved to preserve a blocked layout."""
    if not layout.blocks:
        return columns
    return exe.runtime.gather(columns, layout_index(layout, columns.cols, exe), layout.dim, columns.cols)


def unpack(layout, data, exe):
    n = layout.space.dim
    if not layout.blocks:
        return data.view(n, n) if data.cols == 1 else data
    values = exe.runtime.place([data], [layout_index(layout, data.cols, exe)], n * n, data.cols)
    return values.view(n, n) if data.cols == 1 else values


def basis_batches(exe, dim, workspace_rows):
    """Columns of a coordinate identity with bounded application workspace."""
    r = exe.runtime
    batch = max(1, 8192 // max(1, workspace_rows))
    for start in range(0, dim, batch):
        cols = min(batch, dim - start)
        ix = r.indices(range(start, start + (dim + 1) * cols, dim + 1))
        yield r.place([r.full(cols, 1, 1)], [ix], dim, cols)


@lru_cache(maxsize=24)
def layout_index(layout, columns, exe):
    n = layout.space.dim**2
    return exe.runtime.indices([c * n + i for c in range(columns) for i in layout._positions])


def grouped_density(exe, array, space, axes):
    """Gather active operator coordinates into columns indexed by spectator pairs."""
    perm, _, active, rest = density_permutation(exe, space, axes, array.cols)
    return exe.runtime.gather(array, perm, active**2, rest**2 * array.cols)


def ungrouped_density(exe, array, space, axes, columns):
    _, inverse, _, _ = density_permutation(exe, space, axes, columns)
    return exe.runtime.gather(array, inverse, space.dim**2, columns)


@lru_cache(maxsize=16)
def grouped_projector_index(exe, space, axes):
    """Reindex a density formed from columns of grouped ket amplitudes."""
    basis, active, rest = tensor_geometry(space, axes)
    forward = [basis[i * rest + j] for j in range(rest) for i in range(active)]
    positions = invert_indices(forward)
    return exe.runtime.indices([row + space.dim * col for col in positions for row in positions])


@lru_cache(maxsize=12)
def density_permutation(exe, space, axes, columns):
    basis, active, rest = tensor_geometry(space, axes)
    n = space.dim
    positions = tuple(basis[row * rest + x] + n * basis[col * rest + y]
                      for y in range(rest) for x in range(rest)
                      for col in range(active) for row in range(active))
    return (*column_permutation(exe, positions, columns), active, rest)
