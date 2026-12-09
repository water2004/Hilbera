"""External Backend protocol adapter over the shared native preparation."""

from .. import _core
from ..numerics.execution import execution as select, uniform
from .native_generator import NativeGenerator, solver_options


class _Prepared:
    def __init__(self, model, exe):
        self.model, self.exe = model, exe
        self._native = _core.prepare_native(exe._native, model._native)

    @property
    def full(self):
        return NativeGenerator(self.model, self.exe, _native=self._native.full)

    @property
    def components(self):
        return tuple((tuple(axes), NativeGenerator._wrap(kernel, self.exe), tuple(ids))
                     for axes, kernel, ids in self._native.components)

    def coherent(self, state, start, duration, *, rtol, atol, max_step):
        return self._native.coherent(state, solver_options(self.exe, start, duration, rtol, atol, max_step))

    def once(self, state, start, duration, *, rng, mixed, rtol, atol, max_step):
        draw = None if rng is None else lambda: uniform(rng)
        return self._native.once(state, solver_options(self.exe, start, duration, rtol, atol, max_step), mixed, draw)

    def operator_flow(self, layout, silent):
        from .structured_density import DensityFlow
        return DensityFlow(self, layout, silent)


def prepare(model, *, execution=None):
    return _Prepared(model, execution or select("native"))
