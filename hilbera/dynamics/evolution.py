"""Validate and compose single-interval evolution independently of the solver."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import isfinite, sqrt

import numpy as np

from ..algebra.linear import SpaceError, real
from ..backends import QUTIP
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


def compile(model: Dynamics, *, backend: Backend = QUTIP) -> CompiledDynamics:
    """Prepare a single generator for repeated numerical use on one backend."""
    if not isinstance(model, Dynamics) or not isinstance(backend, Backend):
        raise TypeError("compile requires a Dynamics model and a Backend")
    return CompiledDynamics(model, backend, backend.prepare(model))


def _inputs(state, model, duration, start, breakpoints, max_step, rtol, atol, backend):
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

    if isinstance(model, CompiledDynamics):
        if backend is not None and backend is not model.backend:
            raise ValueError("dynamics were compiled for a different backend")
        compiled = model
    else:
        compiled = compile(model, backend=QUTIP if backend is None else backend)
    coords = state_array(state, Lowerer())
    if state.space != compiled.model.space:
        raise SpaceError("dynamics must act on the entire state space")
    times = (start, *breaks, stop) if duration else (start,)
    options = dict(rtol=rtol, atol=atol, max_step=max_step)
    return coords, compiled, times, options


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


def _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, rng):
    coords, compiled, times, options = _inputs(state, model, duration, start, breakpoints, max_step, rtol, atol, backend)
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
           rtol: float = 1e-9, atol: float = 1e-11, backend: Backend | None = None) -> State:
    """Deterministic endpoint; under dissipation a ket denotes its pure input density."""
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, None)


def evolve_once(state: State, model: Dynamics | CompiledDynamics, duration: float, *,
                rng: np.random.Generator, start: float = 0, breakpoints: Iterable[float] = (),
                max_step: float | None = None, rtol: float = 1e-9, atol: float = 1e-11,
                backend: Backend | None = None) -> State:
    """Sample one endpoint under the declared decomposition, preserving the input representation."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("evolve_once requires a NumPy Generator")
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, rng)
