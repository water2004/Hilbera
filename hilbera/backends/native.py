"""SciPy reference trajectories and structured linear density propagation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import isfinite

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.sparse.linalg import expm_multiply

from ..algebra.placement import factors, local_terms
from ..algebra.spaces import Space
from ..dynamics.backend import interior_bounds
from ..dynamics.model import Dynamics
from ..numerics.fourier import accumulate, adjoint_modes, product_modes
from ..numerics.lindblad import LindbladOperators
from ..numerics.operator_space import matrix_from_action, restore_tensor_columns, tensor_columns
from ..numerics.states import STATE_TOL, norm2
from .harmonic_flow import HarmonicFlow
from .operator_flow import OperatorFlow


class _Kernel(LindbladOperators):
    @cached_property
    def constant_no_jump(self):
        return -1j * self.static_h - self.static_loss / 2 if not self.timed else None

    @cached_property
    def spectrum(self):
        # Reuse a well-conditioned constant no-jump flow for different waiting times.
        if self.timed or self.shape[0] > 192:
            return None
        values, vectors = eig(self.constant_no_jump.toarray())
        if np.linalg.cond(vectors) > 1e5:
            return None
        return values, vectors, np.linalg.inv(vectors)

    @cached_property
    def harmonic_no_jump(self):
        if not self.timed or self.shape[0] > 192 or self.modes is None:
            return None
        h, channels = self.modes
        modes = {w: -1j * value for w, value in h.items()}
        for channel in channels:
            for w, value in product_modes(adjoint_modes(channel), channel, lambda a, b: a @ b).items():
                accumulate(modes, w, -0.5 * value)
        return HarmonicFlow(modes)


@dataclass(frozen=True, eq=False)
class _Prepared:
    model: Dynamics
    _kernel: _Kernel
    _axis_order: tuple[int, ...] | None

    @cached_property
    def _full(self):
        return self._kernel if self._axis_order is None else _Kernel(self.model)

    def coherent(self, state, start, stop, *, rtol, atol, max_step):
        value = _coherent(_view(state, self), self._kernel, start, stop, rtol, atol, max_step)
        return _unview(value, self)

    def once(self, state, start, stop, *, rng, rtol, atol, max_step):
        is_density = state.ndim == 2
        kernel = self._full if is_density else self._kernel
        value = state if is_density else _view(state, self)
        value = _sample(kernel, value, start, stop, is_density, rng, rtol, atol, max_step)
        return value if is_density else _unview(value, self)

    def operator_flow(self, layout, silent):
        if layout.blocks:
            return OperatorFlow(self._full, layout.indices, silent)
        flow = OperatorFlow(self._kernel, None, silent)
        if self._axis_order is None:
            return flow
        active_axes = self._axis_order[:len(factors(self._kernel.model.space))]
        return _LocalDensityFlow(flow, self.model.space, active_axes)


@dataclass(frozen=True, slots=True)
class _LocalDensityFlow:
    flow: OperatorFlow
    space: Space
    axes: tuple[int, ...]

    def apply(self, coordinates, start, duration, **options):
        if coordinates.ndim == 2:
            return np.column_stack([self.apply(column, start, duration, **options) for column in coordinates.T])
        columns = tensor_columns(coordinates, self.space, self.axes)
        end = self.flow.apply(columns, start, duration, **options)
        return restore_tensor_columns(end, self.space, self.axes)

    def matrix(self, start, duration, **options):
        return matrix_from_action(lambda coords: self.apply(coords, start, duration, **options), self.space.dim**2)


def prepare(model: Dynamics) -> _Prepared:
    local = local_terms(model.space, model.coherent_terms, model.collapse_terms)
    if local is None:
        return _Prepared(model, _Kernel(model), None)
    axes, space, coherent, collapse = local
    order = (*axes, *(i for i in range(len(factors(model.space))) if i not in axes))
    return _Prepared(model, _Kernel(Dynamics(space, coherent, collapse)), order)


def _view(vector, model):
    order = model._axis_order
    if order is None:
        return vector
    shape = tuple(s.dim for s in factors(model.model.space))
    return vector.reshape(shape).transpose(order).reshape((model._kernel.model.space.dim, -1))


def _unview(coords, model):
    order = model._axis_order
    if order is None:
        return coords.reshape(-1)
    shape = tuple(s.dim for s in factors(model.model.space))
    return coords.reshape(tuple(shape[i] for i in order)).transpose(np.argsort(order)).reshape(-1)


def _integrate(rhs, interval, value, rtol, atol, max_step, event=None):
    shape = value.shape
    result = solve_ivp(rhs, interval, value.reshape(-1), events=event, method="DOP853",
                       rtol=rtol, atol=atol, max_step=np.inf if max_step is None else max_step)
    if not result.success:
        raise RuntimeError(f"evolution failed: {result.message}")
    return result.y[:, -1].reshape(shape), float(result.t[-1]), result.status == 1


def _clock(start, stop):
    left, right = interior_bounds(start, stop)
    return lambda t: float(min(max(start + t, left), right))


def _coherent(vector, kernel, start, stop, rtol, atol, max_step):
    duration = stop - start
    if not kernel.timed:
        return expm_multiply((-1j * duration) * kernel.static_h, vector)
    clock = _clock(start, stop)

    def rhs(t, flat):
        H = kernel.hamiltonian(clock(t))
        return (-1j * (H @ flat.reshape(vector.shape))).reshape(-1)

    return _integrate(rhs, (0, duration), vector, rtol, atol, max_step)[0]


def _apply(op, state, is_density):
    left = op @ state
    return (op.conj() @ left.T).T if is_density else left


def _weight(state, is_density):
    return float(np.trace(state).real) if is_density else norm2(state)


def _waiting_time(kernel, state, elapsed, duration, clock, is_density, threshold, rtol, atol, max_step):
    spectrum = kernel.spectrum
    if spectrum is not None:
        values, vectors, inverse = spectrum
        transformed = inverse @ state if not is_density else None

        def flow(t):
            decay = np.exp(values * t)
            if is_density:
                return _apply((vectors * decay) @ inverse, state, True)
            return vectors @ (decay * transformed if state.ndim == 1 else decay[:, None] * transformed)

    elif not is_density and kernel.harmonic_no_jump is not None:
        start = clock(elapsed)

        def flow(t):
            return kernel.harmonic_no_jump.apply(state, start, t, rtol=rtol, atol=atol, max_step=max_step)

    elif not is_density and kernel.constant_no_jump is not None:
        def flow(t):
            return expm_multiply(t * kernel.constant_no_jump, state)

    else:
        flow = None

    if flow is not None:
        remaining = duration - elapsed
        end = flow(remaining)
        survival = _weight(end, is_density)
        initial_weight = _weight(state, is_density)
        if not isfinite(survival) or survival > initial_weight + STATE_TOL:
            raise RuntimeError("non-physical no-jump survival probability")
        if survival > threshold:
            return end, duration, False
        waiting = brentq(lambda t: (_weight(flow(t), is_density) if t else initial_weight) - threshold,
                         0, remaining, xtol=2e-14)
        return flow(waiting), elapsed + waiting, True

    def rhs(t, flat):
        H, _, loss = kernel.at(clock(t))
        g, s = -1j * H - loss / 2, flat.reshape(state.shape)
        derivative = g @ s
        if is_density:
            derivative += (g.conj() @ s.T).T
        return derivative.reshape(-1)

    def crossing(t, flat):
        return _weight(flat.reshape(state.shape), is_density) - threshold

    crossing.terminal = True
    crossing.direction = -1
    return _integrate(rhs, (elapsed, duration), state, rtol, atol, max_step, crossing)


def _sample(kernel, coords, start, stop, is_density, rng, rtol, atol, max_step):
    duration, clock = stop - start, _clock(start, stop)
    elapsed = 0.0
    while elapsed < duration:
        threshold = max(rng.random(), np.finfo(float).tiny) * _weight(coords, is_density)
        coords, time, jumped = _waiting_time(kernel, coords, elapsed, duration, clock, is_density,
                                            threshold, rtol, atol, max_step)
        if not jumped:
            weight = _weight(coords, is_density)
            if weight <= 0 or not isfinite(weight):
                raise RuntimeError("invalid no-jump weight")
            coords = coords / (weight if is_density else np.sqrt(weight))
            break
        # Only the norm is lost between jumps. Select a collapse term from its
        # squared action norm at the event time, without revealing the event.
        _, channels, _ = kernel.at(clock(time))
        candidates = [_apply(L, coords, is_density) for L in channels]
        probabilities = np.asarray([_weight(value, is_density) for value in candidates])
        if np.min(probabilities, initial=0) < -STATE_TOL:
            raise RuntimeError("negative collapse probability")
        probabilities = np.maximum(probabilities, 0)
        total = probabilities.sum()
        if total <= 0 or not isfinite(total):
            raise RuntimeError("jump located at zero or invalid total rate")
        chosen = rng.choice(len(candidates), p=probabilities / total)
        p = probabilities[chosen]
        coords = candidates[chosen] / (p if is_density else np.sqrt(p))
        if time <= elapsed:
            raise RuntimeError("jump time could not be resolved at this precision")
        elapsed = time
    return coords
