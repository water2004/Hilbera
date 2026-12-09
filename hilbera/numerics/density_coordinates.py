"""Private coordinate selections for the existing linear density executor.

A selection never changes a map's mathematical domain. Only a proved invariant
selection may be propagated; a generic exported matrix always uses End(H).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING

from ..algebra.spaces import Space, require_space
from .basis_order import column_permutation, invert_indices, tensor_geometry

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class DensityCoordinates:
    """Full column stacking or a proved set of retained matrix coordinates."""

    space: Space
    positions: tuple[int, ...] | None = None

    def __post_init__(self):
        require_space(self.space)
        if self.positions is not None:
            positions = tuple(self.positions)
            if (len(set(positions)) != len(positions) or
                    any(not isinstance(i, int) or not 0 <= i < self.space.dim**2 for i in positions)):
                raise ValueError("density coordinates must be distinct indices in End(H)")
            object.__setattr__(self, "positions", positions)

    @property
    def restricted(self):
        return self.positions is not None

    @property
    def dim(self) -> int:
        return len(self.positions) if self.restricted else self.space.dim**2

    @cached_property
    def support(self):
        n = self.space.dim
        return frozenset((i % n, i // n) for i in self.positions) if self.restricted else None

    @cached_property
    def _block_rows(self):
        """Recognize a union of full diagonal blocks, without assuming one.

        Arbitrary non-Hermitian supports and rectangular coherence blocks do
        not satisfy this check. Their general coordinate flow stays available.
        """
        if not self.restricted:
            return (tuple(range(self.space.dim)),)
        parents = {}

        def root(i):
            parents.setdefault(i, i)
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for i, j in self.support:
            a, b = root(i), root(j)
            parents[a] = b
        groups = {}
        for i in parents:
            groups.setdefault(root(i), []).append(i)
        blocks = tuple(sorted((tuple(sorted(rows)) for rows in groups.values())))
        return blocks if sum(len(rows)**2 for rows in blocks) == self.dim else None

    @cached_property
    def _positions(self):
        return self.positions if self.restricted else range(self.dim)

    @cached_property
    def indices(self) -> NDArray:
        """Export the indices into full column-stacked coordinates."""
        import numpy as np

        indices = np.asarray(self._positions, dtype=np.intp)
        return np.frombuffer(indices.tobytes(), dtype=np.intp)

    def _pack(self, entries, *, check=True):
        import numpy as np

        flat = entries.ravel(order="F")
        if not self.restricted:
            return flat
        coords = flat[self.indices]
        if check and np.count_nonzero(flat) != np.count_nonzero(coords):
            raise ValueError("operator has nonzero entries outside the proved support")
        return coords

    def _unpack(self, coords):
        import numpy as np

        if coords.shape != (self.dim,):
            raise ValueError(f"expected operator coordinates of shape {(self.dim,)}, got {coords.shape}")
        if self.restricted:
            flat = np.zeros(self.space.dim**2, dtype=coords.dtype)
            flat[self.indices] = coords
        else:
            flat = coords
        return flat.reshape((self.space.dim, self.space.dim), order="F")

def pack(layout, data, exe, *, check=True):
    n = layout.space.dim
    values = data.view(n * n, 1)
    if not layout.restricted:
        return values
    r = exe.runtime
    ix = layout_index(layout, 1, exe)
    result = r.gather(values, ix, layout.dim, 1)
    if check:
        restored = r.place([result], [ix], n * n, 1)
        if r.max_abs(r.linear([values, restored], [1, -1])) != 0:
            raise ValueError("operator has nonzero entries outside the proved support")
    return result


def pack_columns(layout, columns, exe):
    """Compress a batch already proved to preserve the selection."""
    if not layout.restricted:
        return columns
    return exe.runtime.gather(columns, layout_index(layout, columns.cols, exe), layout.dim, columns.cols)


def unpack(layout, data, exe):
    n = layout.space.dim
    if not layout.restricted:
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
