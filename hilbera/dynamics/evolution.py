"""Validate and compose single-interval evolution independently of the solver."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import isfinite, sqrt

import numpy as np

from ..algebra.linear import Operator, SpaceError, real
from ..algebra.placement import common_space
from ..algebra.spaces import Space, require_space
from ..backends import NATIVE, QUTIP
from ..maps import OperatorMap, OperatorSpace, identity_map
from ..numerics.coordinates import Lowerer, ket
from ..numerics.states import STATE_TOL, State, density_from_array, norm2, state_array
from .backend import Backend, Prepared
from .model import Dynamics


@dataclass(frozen=True, slots=True, eq=False)
class CompiledDynamics:
    """One generator prepared for one particular backend."""

    model: Dynamics
    backend: Backend
    _prepared: Prepared = field(repr=False)
    layout: OperatorSpace | None = None


def _target_space(space, layout):
    if space is not None:
        require_space(space)
    if layout is not None:
        if not isinstance(layout, OperatorSpace) or (space is not None and space != layout.space):
            raise SpaceError("the operator space must describe the full dynamical system")
        return layout.space
    return space


@lru_cache(maxsize=32)
def _prepare(model, space, backend):
    model = model._on(space)
    return CompiledDynamics(model, backend, backend.prepare(model))


def compile(model: Dynamics | OperatorMap, *, backend: Backend | None = None, space: Space | None = None,
            layout: OperatorSpace | None = None) -> CompiledDynamics | OperatorMap:
    """Prepare a generator or linear operator map on a known space.

    A layout supplies the space if omitted. Native is the default for block
    layouts, and QuTiP otherwise. Layout invariance is checked by the density
    flow. For an OperatorMap, use the backend selected in its evolution terms.
    """
    if isinstance(model, OperatorMap):
        if backend is not None:
            raise TypeError("choose a map's backend when defining its evolution terms")
        return model._concrete(space=_target_space(space, layout), layout=layout)
    compiled = _compile(model, backend, space, layout)
    return compiled if layout is None else replace(compiled, layout=layout)


def _compile(model, backend, space, layout):
    if not isinstance(model, Dynamics) or (backend is not None and not isinstance(backend, Backend)):
        raise TypeError("compile requires a Dynamics model and a Backend")
    space = _target_space(space, layout)
    if space is None:
        space = model.space
    if space is None:
        space = common_space(model.coherent_terms + model.collapse_terms)
    if space is None:
        raise SpaceError("dynamics needs a space context; pass space= or layout=")
    if backend is None:
        backend = NATIVE if layout is not None and layout.blocks else QUTIP
    return _prepare(model, space, backend)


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


def _prepared_model(model, backend, layout, space):
    if isinstance(model, CompiledDynamics):
        if backend is not None and backend is not model.backend:
            raise ValueError("dynamics were compiled for a different backend")
        space = _target_space(space, layout)
        if space is not None and space != model.model.space:
            raise SpaceError("compiled dynamics must act on the requested full space")
        if layout is not None and model.layout is not None and layout != model.layout:
            raise SpaceError("dynamics were compiled for a different operator layout")
        return model
    return _compile(model, backend, space, layout)


@lru_cache(maxsize=32)
def _operator_flow(compiled, layout, silent):
    build = getattr(compiled._prepared, "operator_flow", None)
    if build is None:
        raise NotImplementedError(f"{compiled.backend.name} does not provide linear density propagation")
    return build(np.asarray(layout.indices, dtype=np.intp), silent)


def _silent_channels(model, no_jump):
    channels = model.collapse_terms
    silent = []
    for collapse in no_jump:
        matches = []
        if isinstance(collapse, Operator):
            expr = collapse.expression
            matches = [term for term, origin in zip(channels, model._collapse_origins, strict=True)
                       if expr is term or expr is origin]
        # The adapters select by expression identity, so a repeated bound
        # expression is ambiguous even if only one of its origins matched.
        if len(matches) != 1 or channels.count(matches[0]) != 1 or matches[0] in silent:
            raise ValueError("each no-jump operator must identify one distinct collapse term in the model")
        silent.append(matches[0])
    return tuple(silent)


def evolution_map(model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
                  space: Space | None = None, layout: OperatorSpace | None = None,
                  no_jump: Iterable[Operator] = (),
                  max_step: float | None = None, rtol: float = 1e-9, atol: float = 1e-11,
                  backend: Backend | None = None) -> OperatorMap:
    """Return the linear density map for one continuous interval.

    With no_jump, condition on no jump in the specified channels, while
    summing over all other records. Keep their total loss and omit only their
    recycling terms. The returned map never renormalizes. Select channels by
    their original collapse operators or their resolved expressions.

    An unprepared model without space or layout binds to the input operator
    when applied. A supplied space, layout, or compiled model prepares the map.
    """
    times, options = _time_options(duration, start, (), max_step, rtol, atol)
    if not isinstance(model, (Dynamics, CompiledDynamics)):
        raise TypeError("evolution_map requires a Dynamics or CompiledDynamics model")
    no_jump = tuple(no_jump)
    start, duration = times[0], float(duration)

    def prepare(source, space=None):
        compiled = _prepared_model(model, backend, source, space)
        source = compiled.layout or source or OperatorSpace(compiled.model.space)
        silent = _silent_channels(compiled.model, no_jump)
        flow = _operator_flow(compiled, source, silent) if duration else None
        return source, flow

    def materialize(source, *, space=None):
        source, flow = prepare(source, space)
        if flow is None:
            return identity_map(source)
        return OperatorMap(source, source, flow.matrix(start, duration, **options))

    if isinstance(model, CompiledDynamics) or layout is not None or space is not None:
        return materialize(layout, space=space)

    def apply(value):
        source, flow = prepare(None, value.source)
        if flow is None:
            return value
        return source.decode(flow.apply(source.encode(value), start, duration, **options))

    default = model.space or common_space(model.coherent_terms + model.collapse_terms)
    return OperatorMap._deferred(default, apply, materialize)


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
    compiled = _prepared_model(model, backend, layout, state.space)
    layout = compiled.layout or layout
    if rng is not None and layout is not None:
        if layout.blocks:
            raise ValueError("sampled evolution does not support blocked operator layouts")
        layout = None  # A full layout imposes no restrictions on trajectories.
    if layout is not None:
        if coords.ndim == 1:
            coords = np.outer(coords, coords.conj())
        packed = layout.encode(density_from_array(coords, state.space))
        if len(times) == 1:
            return density_from_array(coords, state.space)
        flow = _operator_flow(compiled, layout, ())
        indices = np.asarray(layout.indices, dtype=np.intp)
        for left, right in zip(times, times[1:]):
            interval = float(duration) if len(times) == 2 else right - left
            result = flow.apply(packed, left, interval, **options)
            values = np.zeros(coords.size, dtype=complex)
            values[indices] = result
            coords = _normalized(values.reshape(coords.shape, order="F"), coords.shape,
                                 options["rtol"], options["atol"])
            packed = coords.ravel(order="F")[indices]
        return density_from_array(coords, state.space)
    if rng is None:
        if coords.ndim == 1 and compiled.model.collapse_terms:
            coords = np.outer(coords, coords.conj())
        solver = compiled._prepared.deterministic
    else:
        solver = compiled._prepared.once
        options["rng"] = rng
    for start, stop in zip(times, times[1:]):
        output = solver(coords, start, stop, **options)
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
