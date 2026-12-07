"""Public evolution, time boundaries, and normalized endpoint checks."""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite, sqrt

from ..algebra.linear import Ket, Operator, real
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator
from ..maps import EvolutionInterval, OperatorMap
from ..numerics.lowering import numeric_value
from ..numerics.operator_space import OperatorSpace, pack, unpack
from ..numerics.states import State, state_data
from .backend import Backend, CompiledDynamics
from .model import Dynamics
from .preparation import dynamics_context, operator_flow, prepare_dynamics


def compile(model: Dynamics | OperatorMap, *, backend: Backend | None = None, space: Space | None = None,
            layout: OperatorSpace | None = None) -> CompiledDynamics | OperatorMap:
    """Prepare a generator or map for repeated execution, without materializing a map.

    A layout supplies the space if omitted. Uses the configured execution
    environment unless an explicit dynamics backend was requested.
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
    if duration < 0 or not isfinite(start + duration):
        raise ValueError("duration must be nonnegative with a finite end time")
    if rtol is not None:
        rtol = real(rtol, "rtol")
    if atol is not None:
        atol = real(atol, "atol")
    if max_step is not None:
        max_step = real(max_step, "max_step")
    if any(value is not None and value <= 0 for value in (rtol, atol, max_step)):
        raise ValueError("solver tolerances and max_step must be positive")
    breaks = tuple(sorted({real(t, "breakpoint") for t in breakpoints}))
    if any(not 0 < t - start < duration for t in breaks):
        raise ValueError("breakpoints must be absolute times strictly inside the interval")

    return start, duration, breaks, dict(rtol=rtol, atol=atol, max_step=max_step)


def evolution_map(model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
                  space: Space | None = None, layout: OperatorSpace | None = None,
                  no_jump: Iterable[Operator] = (), max_step: float | None = None,
                  rtol: float | None = None, atol: float | None = None, backend: Backend | None = None) -> OperatorMap:
    """The linear density map for one continuous interval, without normalization.

    With no_jump, omit recycling in the selected collapse terms and keep their
    loss. Specify a space or layout to bind the input, or supply it at use.
    """
    start, duration, _, options = _time_options(duration, start, (), max_step, rtol, atol)
    space, layout = dynamics_context(model, backend, space, layout)
    interval = EvolutionInterval(model, start, duration, tuple(no_jump), backend, **options)
    source = layout or (OperatorSpace(space) if space is not None else None)
    return OperatorMap._from_terms("evolution", (interval,), source=source)


def _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend,
           sample, rng, layout=None):
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    start, duration, boundaries, options = _time_options(duration, start, breakpoints, max_step, rtol, atol)
    starts = (start, *boundaries)
    segments = [(left, right - left) for left, right in zip(starts, boundaries)]
    if duration:
        segments.append((starts[-1], duration - (starts[-1] - start)))
    compiled = prepare_dynamics(model, backend, state.space, layout)
    exe, space = compiled.execution, state.space
    r = exe.runtime
    default_rtol, default_atol = exe.tolerances
    options["rtol"] = rtol = default_rtol if options["rtol"] is None else options["rtol"]
    options["atol"] = atol = default_atol if options["atol"] is None else options["atol"]
    coords = state_data(state, exe)
    pure = isinstance(state, Ket)
    layout = compiled.layout or layout
    if sample and layout is not None and layout.blocks:
        raise ValueError("sampled evolution does not support blocked operator layouts")
    sampled = sample and bool(compiled.model.collapse_terms)
    density_evolution = not pure or (not sample and (layout is not None or bool(compiled.model.collapse_terms)))
    if density_evolution and pure:
        coords = r.matmul(coords, coords, False, True)
        pure = False

    def normalize(end):
        if (end.rows, end.cols) != (coords.rows, coords.cols):
            raise RuntimeError("backend returned an invalid state shape")
        budget = min(0.05, max(exe.state_tolerance(space.dim), 32 * (rtol + sqrt(end.size) * atol)))
        return r.normalized(end, pure, budget)

    if sampled:
        for left, interval in segments:
            coords = normalize(compiled._prepared.once(coords, left, interval, rng=rng, mixed=not pure, **options))
    elif density_evolution:
        layout = layout or OperatorSpace(space)
        packed = pack(layout, coords, exe)
        if segments:
            flow = operator_flow(compiled, layout, ())
            for left, interval in segments:
                end = unpack(layout, flow.apply(packed, left, interval, **options), exe)
                coords = normalize(end)
                packed = pack(layout, coords, exe, check=False)
    else:
        for left, interval in segments:
            coords = normalize(compiled._prepared.coherent(coords, left, interval, **options))
    return numeric_value(coords, exe, None if pure else space, space, positive=not pure, normalized=True)


def evolve(state: State, model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
           breakpoints: Iterable[float] = (), max_step: float | None = None,
           rtol: float | None = None, atol: float | None = None, backend: Backend | None = None,
           layout: OperatorSpace | None = None) -> State:
    """Deterministic endpoint; a compiled or explicit layout selects density evolution."""
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, False, None, layout)


def evolve_once(state: State, model: Dynamics | CompiledDynamics, duration: float, *,
                rng=None, start: float = 0, breakpoints: Iterable[float] = (),
                max_step: float | None = None, rtol: float | None = None, atol: float | None = None,
                backend: Backend | None = None) -> State:
    """Sample one endpoint under the declared decomposition, preserving the input representation."""
    if rng is not None and not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide random()")
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, True, rng)
