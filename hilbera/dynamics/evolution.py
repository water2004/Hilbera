"""Validate and compose single-interval evolution independently of the solver."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from math import isfinite, sqrt

import numpy as np

from ..algebra.linear import Operator, SpaceError, real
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


def compile(model: Dynamics, *, backend: Backend = QUTIP) -> CompiledDynamics:
    """Prepare a single generator for repeated numerical use on one backend."""
    if not isinstance(model, Dynamics) or not isinstance(backend, Backend):
        raise TypeError("compile requires a Dynamics model and a Backend")
    return CompiledDynamics(model, backend, backend.prepare(model))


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


def _prepared_model(model, backend, layout):
    if isinstance(model, CompiledDynamics):
        if backend is not None and backend is not model.backend:
            raise ValueError("dynamics were compiled for a different backend")
        return model
    if backend is None:
        backend = NATIVE if isinstance(layout, OperatorSpace) and layout.blocks else QUTIP
    return compile(model, backend=backend)


@lru_cache(maxsize=32)
def _operator_flow(compiled, layout, silent=()):
    build = getattr(compiled._prepared, "operator_flow", None)
    if build is None:
        raise NotImplementedError(f"{compiled.backend.name} does not provide linear density propagation")
    return build(np.asarray(layout.indices, dtype=np.intp), silent)


def _operator_space(compiled, layout):
    if layout is None:
        return OperatorSpace(compiled.model.space)
    if not isinstance(layout, OperatorSpace) or layout.space != compiled.model.space:
        raise SpaceError("the operator space must describe the full dynamical system")
    return layout


def evolution_map(model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
                  layout: OperatorSpace | None = None, no_jump: Iterable[Operator] = (),
                  max_step: float | None = None, rtol: float = 1e-9, atol: float = 1e-11,
                  backend: Backend | None = None) -> OperatorMap:
    """Return the linear density map for one continuous interval.

    With no_jump, condition on no jump in the specified channels, while
    summing over all other records. Keep their total loss and omit only their
    recycling terms. The returned map never renormalizes. Use the same
    collapse operator objects that were passed to dissipator.
    """
    times, options = _time_options(duration, start, (), max_step, rtol, atol)
    compiled = _prepared_model(model, backend, layout)
    layout = _operator_space(compiled, layout)
    silent = []
    for collapse in no_jump:
        channels = compiled.model.collapse_terms
        if (not isinstance(collapse, Operator) or channels.count(collapse.expression) != 1
                or collapse.expression in silent):
            raise ValueError("each no-jump operator must identify one distinct collapse term in the model")
        silent.append(collapse.expression)
    if len(times) == 1:
        return identity_map(layout)
    flow = _operator_flow(compiled, layout, tuple(silent))
    return OperatorMap(layout, layout, flow.matrix(times[0], float(duration), **options))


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
    compiled = _prepared_model(model, backend, layout)
    coords = state_array(state, Lowerer())
    if state.space != compiled.model.space:
        raise SpaceError("dynamics must act on the entire state space")
    if layout is not None:
        layout = _operator_space(compiled, layout)
        if coords.ndim == 1:
            coords = np.outer(coords, coords.conj())
        packed = layout.encode(density_from_array(coords, state.space))
        if len(times) == 1:
            return density_from_array(coords, state.space)
        flow = _operator_flow(compiled, layout)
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
    """Deterministic endpoint; an explicit operator layout selects density evolution."""
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, None, layout)


def evolve_once(state: State, model: Dynamics | CompiledDynamics, duration: float, *,
                rng: np.random.Generator, start: float = 0, breakpoints: Iterable[float] = (),
                max_step: float | None = None, rtol: float = 1e-9, atol: float = 1e-11,
                backend: Backend | None = None) -> State:
    """Sample one endpoint under the declared decomposition, preserving the input representation."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("evolve_once requires a NumPy Generator")
    return _solve(state, model, duration, start, breakpoints, max_step, rtol, atol, backend, rng)
