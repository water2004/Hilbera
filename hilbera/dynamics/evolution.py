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
from ..numerics.density_coordinates import DensityCoordinates, pack, unpack
from ..numerics.effective_space import amplitude_support, effective_coordinates, hermitian_support
from ..numerics.support import projector_support, support
from ..numerics.states import State, state_data
from ..numerics.resident import CoordinateData, dense, normalized, projector, retained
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
                  space: Space | None = None,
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
    space = target_space(space)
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
    source = DensityCoordinates(space) if space is not None else None
    return OperatorMap._from_terms("evolution", (interval,), source=source, selection=(name, device, precision))


def _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, device, precision,
           sample, rng):
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    _, _, segments, options = _time_options(duration, start, breakpoints, max_step, rtol, atol)
    require_dynamics(model)
    space = state.space
    adapter, backend = adapter_and_backend(backend)
    owners, single = storage_info(state._expression)
    exe = execution(backend, device=device, precision=precision, owners=owners | dynamics_owners(model))
    bound = model._on(space)
    default_rtol, default_atol = exe.tolerances
    options["rtol"] = rtol = default_rtol if options["rtol"] is None else options["rtol"]
    options["atol"] = atol = default_atol if options["atol"] is None else options["atol"]
    if adapter is None and exe.backend in ("native", "cuda"):
        from ..numerics.factor_states import try_factor_evolution

        factored = try_factor_evolution(state, bound, exe, segments, options, sample=sample, rng=rng)
        if factored is not None:
            return factored
    initial_support = support(state._expression)
    pure = isinstance(state, Ket)
    sampled = sample and bool(model._collapse_terms)
    density_evolution = not pure or (not sample and bool(model._collapse_terms))
    # Discover the input's structure before evaluating joint density arrays.
    # A proof attaches to this result, never to the generator's mathematical
    # domain. The next stage can have a larger reachability closure.
    if segments and density_evolution:
        initial_density = projector_support(initial_support, space.dim) if pure else initial_support
        # State normalization corrects Hermitian roundoff by (X+X†)/2. A
        # tolerance-valid external density may have one-sided tiny entries.
        # Include their partners before choosing coordinates for all segments.
        selected = effective_coordinates(bound, support=hermitian_support(initial_density))
        proved = selected.support
    elif segments:
        selected = None
        proved = amplitude_support(bound, initial_support)
    else:
        selected, proved = None, initial_support
    prepared = prepare_dynamics(model, space, exe, adapter)
    r = exe.runtime
    coords = state_data(state, exe, preserve=True)
    if density_evolution and pure:
        coords = projector(coords, exe)
        pure = False
        if not segments:
            proved = projector_support(initial_support, space.dim)

    def normalize(end):
        if (end.rows, end.cols) != (coords.rows, coords.cols):
            raise RuntimeError("backend returned an invalid state shape")
        budget = min(0.05, max(exe.state_tolerance(space.dim, single_history=single),
                               32 * (rtol + sqrt(end.size) * atol)))
        return normalized(end, pure, budget, exe)

    native = exe.backend in ("native", "cuda") and adapter is None
    compact = None
    if pure and segments and native and proved:
        positions = tuple(sorted(i for i, _ in proved))
        compact = prepared.generator.compact(positions, sampled=sampled)
    if compact is not None:
        values = (coords.gather(exe, positions) if isinstance(coords, CoordinateData) else
                  r.gather(coords, r.indices(positions), len(positions), 1))
        for left, interval in segments:
            if sampled:
                values = compact.once(values, left, interval, rng=rng, mixed=False, **options)
            else:
                values = compact.coherent(values, left, interval, **options)
            end = normalize(retained(values, positions, space.dim, 1, exe))
            values = (end.values if isinstance(end, CoordinateData) else
                      r.gather(end, r.indices(positions), len(positions), 1))
        coords = end

    elif sampled:
        for left, interval in segments:
            coords = normalize(prepared.generator.once(dense(coords, exe), left, interval, rng=rng, mixed=not pure, **options))
        proved = None
    elif density_evolution:
        if segments:
            actual = selected if native else DensityCoordinates(space)
            flow = operator_flow(prepared, actual, ())
            for left, interval in segments:
                packed = pack(actual, coords, exe, check=False)
                values = flow.apply(packed, left, interval, **options)
                end = retained(values, actual.positions, space.dim, space.dim, exe)
                coords = normalize(end)
            proved = actual.support
    else:
        for left, interval in segments:
            coords = normalize(prepared.generator.coherent(dense(coords, exe), left, interval, **options))
        if segments:
            proved = None
    return numeric_value(coords, exe, UNIT if pure else space, space, positive=not pure, normalized=True,
                         single_history=single, support=proved)


def evolve(state: State, model: Dynamics, duration: float, *, start: float = 0,
           breakpoints: Iterable[float] = (), max_step: float | None = None,
           rtol: float | None = None, atol: float | None = None, backend: Backend | str | None = None,
           device: int | None = None, precision: str | None = None) -> State:
    """Evolve a normalized state for duration microseconds.

    A ket stays a ket under coherent evolution. Dissipation yields a density
    operator. A density input stays a density. Effective coordinates are proved
    automatically from the generator and this input without discarding coherence.
    Use evolution_map for a linear action on unnormalized inputs.
    """
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, device, precision,
                  False, None)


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
                  True, rng)
