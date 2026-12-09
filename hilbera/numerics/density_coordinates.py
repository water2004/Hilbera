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

    @cached_property
    def _hash(self):
        return hash((self.space, self.positions))

    def __hash__(self):
        # The immutable selection is reused by every stage. Hash its long
        # coordinate tuple once while retaining ordinary value equality.
        return self._hash

    @property
    def restricted(self):
        return self.positions is not None

    @property
    def dim(self) -> int:
        return len(self.positions) if self.restricted else self.space.dim**2

    @cached_property
    def support(self):
        from .resident import coordinate_support

        return coordinate_support(self.positions, self.space.dim) if self.restricted else None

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
    from .resident import CoordinateData, dense

    if isinstance(data, CoordinateData):
        if not layout.restricted:
            return dense(data, exe).view(layout.dim, 1)
        if check and not set(data.indices).issubset(layout.positions):
            raise ValueError("coordinate storage extends outside the proved support")
        return data.gather(exe, layout.positions)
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
    from .resident import CoordinateData, dense

    if isinstance(columns, CoordinateData):
        if not layout.restricted:
            return dense(columns, exe)
        positions = (layout.positions if columns.cols == 1 else
                     tuple(i + layout.space.dim**2 * c
                           for c in range(columns.cols) for i in layout.positions))
        return columns.gather(exe, positions, rows=layout.dim, cols=columns.cols)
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


class RestrictedDensityBatch:
    """Local operator rows and *all* occupied spectator-coordinate pairs.

    This is only a change of storage coordinates. The caller proves that
    each spectator slice is invariant before applying a local propagator.
    Holes in the rectangular cover are explicit zeros; no partial trace or
    positivity argument is used to infer which local coherences are needed.
    """

    @classmethod
    def analyze(cls, layout, axes, active):
        from math import prod

        from ..algebra.spaces import factors
        from .sparse_coordinates import HOST_COORDINATE_CAPACITY

        if not layout.restricted or not layout.dim or 4 * layout.dim > HOST_COORDINATE_CAPACITY:
            return None
        dims = tuple(part.dim for part in factors(layout.space))
        strides = tuple(prod(dims[i + 1:]) for i in range(len(dims)))
        spectators = tuple(i for i in range(len(dims)) if i not in axes)
        rest = prod(dims[i] for i in spectators)
        decoded = {}

        def split(index):
            if index not in decoded:
                digits = tuple(index // stride % dim for stride, dim in zip(strides, dims, strict=True))
                left = right = 0
                for axis in axes:
                    left = left * dims[axis] + digits[axis]
                for axis in spectators:
                    right = right * dims[axis] + digits[axis]
                decoded[index] = left, right
            return decoded[index]

        pairs, slices = [], {}
        for position in layout.positions:
            row, col = position % layout.space.dim, position // layout.space.dim
            i, x = split(row)
            j, y = split(col)
            local, spectator = i + active.dim * j, x + rest * y
            pairs.append((local, spectator))
            slices.setdefault(spectator, set()).add(local)
        local_positions = sorted({position for positions in slices.values() for position in positions})
        local = DensityCoordinates(active, None if len(local_positions) == active.dim**2 else tuple(local_positions))
        index = {position: i for i, position in enumerate(local_positions)}
        columns = {position: i for i, position in enumerate(sorted(slices))}
        slots = tuple(index[i] + local.dim * columns[j] for i, j in pairs)
        patterns = tuple(frozenset(positions) for positions in {frozenset(p) for p in slices.values()})
        return cls(layout, local, slots, len(columns)), patterns

    def __init__(self, layout, local, slots, columns):
        self.layout, self.local = layout, local
        self.slots, self.columns = slots, columns
        self.size = local.dim * columns
        # A complete cover is a permutation, so neither zero filling nor
        # a duplicate rectangular working array is necessary.
        self.complete = self.size == layout.dim
        self.identity = self.complete and all(i == j for i, j in enumerate(slots))
        self._indices = lru_cache(maxsize=4)(self._make_indices)

    def _make_indices(self, exe, columns):
        r = exe.runtime
        output = r.indices([c * self.size + i for c in range(columns) for i in self.slots])
        if self.identity or not self.complete:
            return output, None
        inverse = invert_indices(self.slots)
        input = r.indices([c * self.size + i for c in range(columns) for i in inverse])
        return output, input

    def group(self, exe, values):
        columns = self.columns * values.cols
        if self.identity:
            return values.view(self.local.dim, columns)
        out, inside = self._indices(exe, values.cols)
        if self.complete:
            return exe.runtime.gather(values, inside, self.local.dim, columns)
        return exe.runtime.place([values], [out], self.local.dim, columns)

    def restore(self, exe, values, columns):
        if self.identity:
            return values.view(self.layout.dim, columns)
        out, _ = self._indices(exe, columns)
        return exe.runtime.gather(values, out, self.layout.dim, columns)
