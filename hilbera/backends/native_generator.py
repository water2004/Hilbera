"""Inspection and external-backend adapters for a native prepared kernel."""

from math import inf, tau

from .. import _core
from ..algebra.expression import wrap_expression
from ..dynamics.backend import interior_bounds
from ..dynamics.model import Dynamics
from ..algebra.spaces import wrap_space
from ..numerics.lowering import lowerer
from ..numerics.lindblad_structure import LindbladStructure


def solver_options(exe, start, duration, rtol, atol, max_step, max_frequency=0, *, timed=False):
    if timed and duration:
        interior_bounds(start, start + duration)
    defaults = exe.tolerances
    rtol = defaults[0] if rtol is None else rtol
    atol = defaults[1] if atol is None else atol
    if exe.fp32 and rtol < 8 * exe.epsilon:
        raise ValueError("rtol below the fp32 resolution; choose fp64 for this tolerance")
    step = inf if max_step is None else max_step
    if max_frequency:
        step = min(step, tau / (8 * float(max_frequency)))
    return _core.Options(start, duration, rtol, atol, step)


class NativeGenerator:
    def __init__(self, model, exe, *, _native=None):
        self.model, self.exe = model, exe
        self._native = (_core.prepare_native(exe._native, model._native).full if _native is None else _native)

    @classmethod
    def _wrap(cls, native, exe):
        model = Dynamics._from_terms(wrap_space(native.space),
                    tuple(wrap_expression(x) for x in native.coherent_terms),
                    tuple(wrap_expression(x) for x in native.channels))
        return cls(model, exe, _native=native)

    @property
    def structure(self):
        return LindbladStructure(self.model, lowerer(self.exe), _native=self._native.analysis)

    @property
    def core(self): return self._native.core
    @property
    def positions(self): return self._native.positions
    @property
    def factor_modes(self): return self._native.factor_modes
    @property
    def callback_factors(self):
        return tuple((tuple(axes), self._wrap(kernel, self.exe)) for axes, kernel in self._native.callback_factors)
    @property
    def static_drift(self): return self._native.static_drift
    @property
    def waiting_frequency(self): return self._native.waiting_frequency

    def waiting(self, duration, *, mixed=False):
        return self._native.waiting(duration, mixed)

    def restricted(self, positions, *, byte_budget=None):
        result = (self._native.restricted(positions) if byte_budget is None else
                  self._native.restricted(positions, byte_budget))
        return None if result is None else self._wrap(result, self.exe)
