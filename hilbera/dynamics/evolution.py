"""Public evolution, time boundaries, and normalized endpoint checks."""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite, sqrt

import numpy as np

from ..algebra.linear import Operator, real
from ..algebra.spaces import Space
from ..maps import EvolutionInterval, OperatorMap
from ..numerics.coordinates import Lowerer, ket
from ..numerics.operator_space import OperatorSpace
from ..numerics.states import STATE_TOL, State, density_from_array, norm2, state_array
from .backend import Backend, CompiledDynamics
from .model import Dynamics
from .preparation import dynamics_context, operator_flow, prepare_dynamics


def compile(model: Dynamics | OperatorMap, *, backend: Backend | None = None, space: Space | None = None,
            layout: OperatorSpace | None = None) -> CompiledDynamics | OperatorMap:
    """Prepare a generator or map for repeated execution, without materializing a map.

    A layout supplies the space if omitted. Native is the default for blocked
    layouts, and QuTiP otherwise. Choose a map's backend in its evolution terms.
    """
    if isinstance(model, OperatorMap):
        if backend is not None:
            raise TypeError("choose a map's backend when defining its evolution terms")
        return model._prepare(space=space, layout=layout)
    if not isinstance(model, Dynamics):
        raise TypeError("compile requires a Dynamics model or OperatorMap")
    return prepare_dynamics(model, backend, space, layout)


def _time_options(duration, start, breakpoints, max_step, rtol, atol):
    duration, start = real(duration, "duration"), real(start, "start")
    stop = start + duration
    if duration < 0 or not isfinite(stop) or (duration and stop <= start):
        raise ValueError("duration must be nonnegative and representable at the start time")
    rtol, atol = real(rtol, "rtol"), real(atol, "atol")
    if max_step is not None:
        max_step = real(max_step, "max_step")
    if rtol <= 0 or atol <= 0 or (max_step is not None and max_step <= 0):
        raise ValueError("solver tolerances and max_step must be positive")
    breaks = tuple(sorted({real(t, "breakpoint") for t in breakpoints}))
    if any(not start < t < stop for t in breaks):
        raise ValueError("breakpoints must be absolute times strictly inside the interval")

    times = (start, *breaks, stop) if duration else (start,)
    return times, dict(rtol=rtol, atol=atol, max_step=max_step)


def evolution_map(model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
                  space: Space | None = None, layout: OperatorSpace | None = None,
                  no_jump: Iterable[Operator] = (), max_step: float | None = None,
                  rtol: float = 1e-9, atol: float = 1e-11, backend: Backend | None = None) -> OperatorMap:
    """The linear density map for one continuous interval, without normalization.

    With no_jump, omit recycling in the selected collapse terms and keep their
    loss. Specify a space or layout to bind the input, or supply it at use.
    """
    times, options = _time_options(duration, start, (), max_step, rtol, atol)
    space, layout = dynamics_context(model, backend, space, layout)
    interval = EvolutionInterval(model, times[0], float(duration), tuple(no_jump), backend, **options)
    source = layout or (OperatorSpace(space) if space is not None else None)
    return OperatorMap._from_terms("evolution", (interval,), source=source)


def _normalized(result, shape, rtol, atol):
    value = np.asarray(result, dtype=np.complex128)
    if value.shape != shape or not np.isfinite(value).all():
        raise RuntimeError("backend returned an invalid state")
    # This checks integration drift, not global solution error or positivity.
    budget = min(0.05, max(STATE_TOL, 32 * (rtol + sqrt(value.size) * atol)))
    if value.ndim == 1:
        weight = norm2(value)
        if weight <= 0 or abs(weight - 1) > budget:
            raise RuntimeError("integration lost ket normalization; tighten solver tolerances")
        return value / sqrt(weight)
    mass = np.trace(value)
    defect = np.max(np.abs(value - value.conj().T), initial=0.0)
    if mass.real <= 0 or abs(mass - 1) > budget or defect > budget:
        raise RuntimeError("integration lost density normalization or Hermiticity; tighten solver tolerances")
    return (value + value.conj().T) / (2 * mass.real)


def _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, rng, layout=None):
    times, options = _time_options(duration, start, breakpoints, max_step, rtol, atol)
    coords = state_array(state, Lowerer())
    compiled = prepare_dynamics(model, backend, state.space, layout)
    layout = compiled.layout or layout
    if rng is not None and layout is not None and layout.blocks:
        raise ValueError("sampled evolution does not support blocked operator layouts")
    sampled = rng is not None and bool(compiled.model.collapse_terms)
    density_evolution = coords.ndim == 2 or (rng is None and (layout is not None or bool(compiled.model.collapse_terms)))
    if density_evolution and not sampled:
        if coords.ndim == 1:
            coords = np.outer(coords, coords.conj())
        layout = layout or OperatorSpace(state.space)
        packed = layout._pack(coords)
        if len(times) > 1:
            flow = operator_flow(compiled, layout, ())
            for left, right in zip(times, times[1:]):
                interval = float(duration) if len(times) == 2 else right - left
                end = layout._unpack(flow.apply(packed, left, interval, **options))
                coords = _normalized(end, coords.shape, options["rtol"], options["atol"])
                packed = layout._pack(coords, check=False)
        return density_from_array(coords, state.space)

    solver = compiled._prepared.once if sampled else compiled._prepared.coherent
    if sampled:
        options["rng"] = rng
    for left, right in zip(times, times[1:]):
        output = solver(coords, left, right, **options)
        coords = _normalized(output, coords.shape, options["rtol"], options["atol"])
    return ket(state.space, coords) if coords.ndim == 1 else density_from_array(coords, state.space)


def evolve(state: State, model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
           breakpoints: Iterable[float] = (), max_step: float | None = None,
           rtol: float = 1e-9, atol: float = 1e-11, backend: Backend | None = None,
           layout: OperatorSpace | None = None) -> State:
    """Deterministic endpoint; a compiled or explicit layout selects density evolution."""
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, None, layout)


def evolve_once(state: State, model: Dynamics | CompiledDynamics, duration: float, *,
                rng: np.random.Generator, start: float = 0, breakpoints: Iterable[float] = (),
                max_step: float | None = None, rtol: float = 1e-9, atol: float = 1e-11,
                backend: Backend | None = None) -> State:
    """Sample one endpoint under the declared decomposition, preserving the input representation."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("evolve_once requires a NumPy Generator")
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, rng)
