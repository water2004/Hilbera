"""Public evolution, time boundaries, and normalized endpoint checks."""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite, sqrt
from numbers import Integral

from ..algebra.space_base import UNIT
from ..algebra.linear import Ket, Operator, real
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator
from ..maps import EvolutionInterval, OperatorMap
from ..numerics.execution import execution, validate_selection
from ..numerics.lowering import numeric_value, storage_info
from ..numerics.operator_space import OperatorSpace, pack, unpack
from ..numerics.states import State, state_data
from .backend import Backend
from .model import Dynamics
from .preparation import (
    adapter_and_backend, dynamics_owners, operator_flow, prepare_dynamics, require_dynamics, target_space,
)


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
    if isinstance(breakpoints, (str, bytes)):
        raise TypeError("breakpoints must be an iterable of absolute times")
    try:
        points = iter(breakpoints)
    except TypeError as error:
        raise TypeError("breakpoints must be an iterable of absolute times") from error
    breaks = tuple(sorted({real(t, "breakpoint") for t in points}))
    if any(not 0 < t - start < duration for t in breaks):
        raise ValueError("breakpoints must be absolute times strictly inside the interval")

    if breaks:
        starts = (start, *breaks)
        segments = tuple((a, b - a) for a, b in zip(starts, breaks))
        # Subtract elapsed time first to preserve a short final duration at a large start.
        segments += ((starts[-1], duration - (starts[-1] - start)),)
    else:
        segments = ((start, duration),) if duration else ()
    return start, duration, segments, dict(rtol=rtol, atol=atol, max_step=max_step)


def evolution_map(model: Dynamics, duration: float, *, start: float = 0,
                  space: Space | None = None, layout: OperatorSpace | None = None,
                  no_jump: int | Operator | Iterable[int | Operator] = (), breakpoints: Iterable[float] = (),
                  max_step: float | None = None,
                  rtol: float | None = None, atol: float | None = None, backend: Backend | str | None = None,
                  device: int | None = None, precision: str | None = None) -> OperatorMap:
    """The linear density map for one continuous interval, without normalization.

    With no_jump, omit recycling in the selected collapse terms and keep their
    loss. Select by a uniquely identifying operator or a zero-based index in
    collapse declaration order. Multiple selectors suppress several distinct channels.
    The input operator supplies the system space. Absolute breakpoints split a
    piecewise drive at the same times as evolve().
    """
    start, duration, segments, options = _time_options(duration, start, breakpoints, max_step, rtol, atol)
    require_dynamics(model)
    space = target_space(space, layout)
    adapter, name = adapter_and_backend(backend)
    name = validate_selection(name, device, precision)
    if isinstance(no_jump, (str, bytes)):
        raise TypeError("no_jump expects a channel index, amplitude, or iterable of selectors")
    if isinstance(no_jump, (Integral, Operator)):
        selectors = (no_jump,)
    else:
        try:
            selectors = tuple(no_jump)
        except TypeError as error:
            raise TypeError("no_jump expects a channel index, amplitude, or iterable of selectors") from error
    interval = EvolutionInterval(model, start, duration, selectors, adapter, segments=segments, **options)
    source = layout or (OperatorSpace(space) if space is not None else None)
    return OperatorMap._from_terms("evolution", (interval,), source=source, selection=(name, device, precision))


def _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, device, precision,
           sample, rng, layout):
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    _, _, segments, options = _time_options(duration, start, breakpoints, max_step, rtol, atol)
    require_dynamics(model)
    space = target_space(state.space, layout)
    adapter, backend = adapter_and_backend(backend)
    owners, single = storage_info(state._expression)
    exe = execution(backend, device=device, precision=precision, owners=owners | dynamics_owners(model))
    prepared = prepare_dynamics(model, space, exe, adapter)
    r = exe.runtime
    default_rtol, default_atol = exe.tolerances
    options["rtol"] = rtol = default_rtol if options["rtol"] is None else options["rtol"]
    options["atol"] = atol = default_atol if options["atol"] is None else options["atol"]
    coords = state_data(state, exe)
    pure = isinstance(state, Ket)
    sampled = sample and bool(model._collapse_terms)
    density_evolution = not pure or (not sample and (layout is not None or bool(model._collapse_terms)))
    if density_evolution and pure:
        coords = r.matmul(coords, coords, False, True)
        pure = False

    def normalize(end):
        if (end.rows, end.cols) != (coords.rows, coords.cols):
            raise RuntimeError("backend returned an invalid state shape")
        budget = min(0.05, max(exe.state_tolerance(space.dim, single_history=single),
                               32 * (rtol + sqrt(end.size) * atol)))
        return r.normalized(end, pure, budget)

    if sampled:
        for left, interval in segments:
            coords = normalize(prepared.generator.once(coords, left, interval, rng=rng, mixed=not pure, **options))
    elif density_evolution:
        layout = layout or OperatorSpace(space)
        if segments:
            flow = operator_flow(prepared, layout, ())
            for i, (left, interval) in enumerate(segments):
                packed = pack(layout, coords, exe, check=i == 0)
                end = unpack(layout, flow.apply(packed, left, interval, **options), exe)
                coords = normalize(end)
        elif layout.blocks:
            pack(layout, coords, exe)
    else:
        for left, interval in segments:
            coords = normalize(prepared.generator.coherent(coords, left, interval, **options))
    return numeric_value(coords, exe, UNIT if pure else space, space, positive=not pure, normalized=True,
                         single_history=single)


def evolve(state: State, model: Dynamics, duration: float, *, start: float = 0,
           breakpoints: Iterable[float] = (), max_step: float | None = None,
           rtol: float | None = None, atol: float | None = None, backend: Backend | str | None = None,
           device: int | None = None, precision: str | None = None,
           layout: OperatorSpace | None = None) -> State:
    """Evolve a normalized state for duration microseconds.

    A ket stays a ket under coherent evolution. Dissipation or an explicit
    operator layout yields a density operator. A density input stays a density.
    Use evolution_map for a linear action on unnormalized inputs.
    """
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, device, precision,
                  False, None, layout)


def sample_evolution(state: State, model: Dynamics, duration: float, *, rng=None, start: float = 0,
                     breakpoints: Iterable[float] = (), max_step: float | None = None,
                     rtol: float | None = None, atol: float | None = None, backend: Backend | str | None = None,
                     device: int | None = None, precision: str | None = None) -> State:
    """Return the normalized endpoint of one realization of the declared jump channels.

    A ket stays a ket. A mixed input evolves as a density operator conditioned
    on the sampled jumps. An explicit rng must provide random() in [0, 1).
    """
    if rng is not None and not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide random()")
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, device, precision,
                  True, rng, None)
