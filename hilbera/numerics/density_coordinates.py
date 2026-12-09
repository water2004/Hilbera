"""Language and explicit NumPy views of native density coordinate selections.

The native selection owns geometry, invariant support and Runtime indices.
Selections are storage choices and do not change a map's mathematical domain.
"""
from __future__ import annotations

from .. import _core
from ..algebra.spaces import require_space, wrap_space


class DensityCoordinates:
    __slots__ = ("_native",)

    def __init__(self, space, positions=None):
        require_space(space)
        self._native = _core.DensityCoordinates(space._native, positions)

    @classmethod
    def _wrap(cls, native):
        result = object.__new__(cls)
        result._native = native
        return result

    @classmethod
    def from_support(cls, space, support):
        return cls._wrap(_core.density_coordinates_from_support(space._native, support))

    @property
    def space(self): return wrap_space(self._native.space)
    @property
    def positions(self): return self._native.positions
    @property
    def restricted(self): return self._native.restricted
    @property
    def dim(self): return self._native.dim
    @property
    def support(self): return self._native.support
    @property
    def _block_rows(self): return self._native.block_rows
    @property
    def _positions(self): return self._native.all_positions
    @property
    def indices(self):
        import numpy as np
        return np.frombuffer(self._native.position_bytes, dtype=np.int64)

    def __hash__(self): return hash(self._native)
    def __eq__(self, other):
        return isinstance(other, DensityCoordinates) and self._native == other._native
    def __repr__(self):
        return f"DensityCoordinates(space={self.space!r}, positions={self.positions!r})"

    def _pack(self, entries, *, check=True):
        # Explicit external-array export used by optional Python backends.
        import numpy as np
        flat = entries.ravel(order="F")
        if not self.restricted:
            return flat
        result = flat[self.indices]
        if check and np.count_nonzero(flat) != np.count_nonzero(result):
            raise ValueError("operator has nonzero entries outside the proved support")
        return result

    def _unpack(self, coords):
        import numpy as np
        if coords.shape != (self.dim,):
            raise ValueError(f"expected operator coordinates of shape {(self.dim,)}, got {coords.shape}")
        if self.restricted:
            values = np.zeros(self.space.dim**2, dtype=coords.dtype)
            values[self.indices] = coords
        else:
            values = coords
        return values.reshape((self.space.dim, self.space.dim), order="F")


def pack(layout, data, exe, *, check=True):
    return layout._native.pack(exe.runtime, data, check)


def pack_columns(layout, data, exe):
    return layout._native.pack_columns(exe.runtime, data)


def unpack(layout, data, exe):
    return layout._native.unpack(exe.runtime, data)


def layout_index(layout, columns, exe):
    return layout._native.indices(exe.runtime, columns)


def basis_batches(exe, dim, workspace_rows):
    # Protocol fallback for an external Python Backend's explicit matrix().
    # Native plans materialize and execute the complete batch loop internally.
    batch = max(1, 8192 // max(1, workspace_rows))
    for start in range(0, dim, batch):
        yield _core.density_basis_batch(exe.runtime, dim, start, min(batch, dim-start))


def grouped_density(exe, array, space, axes):
    return _core.grouped_density(exe.runtime, array, space._native, axes)


def ungrouped_density(exe, array, space, axes, columns):
    return _core.ungrouped_density(exe.runtime, array, space._native, axes, columns)


def grouped_projector_index(exe, space, axes):
    return _core.grouped_projector_indices(exe.runtime, space._native, axes)


def density_permutation(exe, space, axes, columns):
    return _core.density_permutation(exe.runtime, space._native, axes, columns)


class RestrictedDensityBatch:
    __slots__ = ("_native",)

    def __init__(self, layout, local, slots, columns):
        self._native = _core.RestrictedDensityBatch(layout._native, local._native, slots, columns)

    @classmethod
    def analyze(cls, layout, axes, active):
        native = _core.RestrictedDensityBatch.analyze(layout._native, axes, active._native)
        if native is None:
            return None
        result = object.__new__(cls)
        result._native = native
        return result, tuple(frozenset(p) for p in native.patterns)

    @property
    def layout(self): return DensityCoordinates._wrap(self._native.layout)
    @property
    def local(self): return DensityCoordinates._wrap(self._native.local)
    @property
    def slots(self): return tuple(self._native.slots)
    @property
    def columns(self): return self._native.columns
    @property
    def size(self): return self._native.size
    @property
    def complete(self): return self._native.complete
    @property
    def identity(self): return self._native.identity

    def group(self, exe, values):
        return self._native.group(exe.runtime, values)

    def restore(self, exe, values, columns):
        return self._native.restore(exe.runtime, values, columns)
