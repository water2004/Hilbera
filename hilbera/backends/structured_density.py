"""External Backend protocol view of native density execution plans.

All support closure, geometry, cost selection, sparse assembly and propagation
are owned by the native plan. This module only adapts method signatures.
"""
from .. import _core
from .native_generator import solver_options


class DensityFlow:
    def __init__(self, prepared, layout, silent):
        self.exe, self.layout = prepared.exe, layout
        self.silent = tuple(silent)
        self.kernel = prepared.full if hasattr(prepared, "full") else prepared
        self._native = _core.prepare_density(prepared._native, layout._native, self.silent)

    @property
    def propagation_dimensions(self):
        return tuple(self._native.propagation_dimensions)

    @property
    def diagnostics(self): return self._native.diagnostics
    @property
    def strategy(self): return self._native.strategy
    @property
    def coordinate_bytes(self): return self._native.storage_bytes

    def apply(self, coordinates, start, duration, *, rtol=None, atol=None, max_step=None):
        options = solver_options(self.exe, start, duration, rtol, atol, max_step)
        return self._native.apply(coordinates, options)

    def matrix(self, start, duration, *, rtol=None, atol=None, max_step=None):
        options = solver_options(self.exe, start, duration, rtol, atol, max_step)
        return self._native.matrix(options)


def tensor_density_flow(layout, components, full, silent):
    from .native import prepare
    return DensityFlow(prepare(full.model, execution=full.exe), layout, silent)
