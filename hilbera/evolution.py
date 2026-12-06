"""Endpoint solvers for one specified generator and time interval."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import isfinite

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.sparse import csr_array
from scipy.sparse.linalg import expm_multiply

from .algebra import Ket, SpaceError, TensorSpace, ket
from .dynamics import Dynamics
from .lowering import Lowerer, real
from .states import STATE_TOL, State, density_from_array, norm2, state_array


def _require_hermitian(matrix):
    difference = matrix - matrix.conj().T
    scale = np.max(np.abs(matrix.data), initial=0.0)
    if np.max(np.abs(difference.data), initial=0.0) > 1e-12 * (1 + scale):
        raise ValueError("the total Hamiltonian must be Hermitian")


class _Kernel:
    def __init__(self, model: Dynamics):
        self.model = model
        self.lower = Lowerer()
        self.shape = (model.space.dim, model.space.dim)
        self.static_H, self.timed_H = self._split(model.coherent_terms)
        self.static_L, self.timed_L = self._split(model.collapse_terms)
        self.H = self._sum(self.static_H)
        self.static_channels = tuple((a, a.conj().T @ a) for a in self.static_L)
        self.loss = self._sum(k for _, k in self.static_channels)
        self.timed = bool(self.timed_H or self.timed_L)
        if not self.timed_H:
            _require_hermitian(self.H)

    def _split(self, terms):
        static, timed = [], []
        for term in terms:
            if self.lower.timed(term):
                timed.append(term)
            else:
                static.append(self.lower(term))
        return tuple(static), tuple(timed)

    def _sum(self, arrays):
        return sum(arrays, csr_array(self.shape, dtype=complex))

    def at(self, time):
        h = self.H
        if self.timed_H:
            h = h + self._sum(self.lower(term, time) for term in self.timed_H)
            _require_hermitian(h)
        channels, loss = self.static_channels, self.loss
        if self.timed_L:
            timed = tuple(self.lower(term, time) for term in self.timed_L)
            extra = tuple((c, c.conj().T @ c) for c in timed)
            channels = channels + extra
            loss = loss + self._sum(k for _, k in extra)
        return h, channels, loss

    @cached_property
    def spectrum(self):
        # A small, well-conditioned constant generator can be propagated to any
        # waiting time without resolving its fastest oscillations on an ODE grid.
        if self.timed or self.shape[0] > 192:
            return None
        g = (-1j * self.H - self.loss / 2).toarray()
        values, vectors = eig(g)
        if np.linalg.cond(vectors) > 1e5:
            return None
        inverse = np.linalg.inv(vectors)
        return values, vectors, inverse


def _local_tensor(model: Dynamics):
    """Recognize an explicitly tensored identity. Never lift an operator."""
    space = model.space
    if not isinstance(space, TensorSpace):
        return None
    terms = model.coherent_terms + model.collapse_terms
    for side, target in enumerate((space.left, space.right)):
        if all(term.operation == "tensor" and term.args[1 - side].operation == "identity" for term in terms):
            H = tuple(term.args[side] for term in model.coherent_terms)
            L = tuple(term.args[side] for term in model.collapse_terms)
            return side, Dynamics(target, H, L)
    return None


@dataclass(frozen=True, eq=False)
class CompiledDynamics:
    model: Dynamics
    _kernel: _Kernel
    _side: int | None

    @cached_property
    def _full(self):
        return self._kernel if self._side is None else _Kernel(self.model)


def compile(model: Dynamics) -> CompiledDynamics:
    """Prepare one generator for reuse. This does not specify a protocol or a state."""
    if not isinstance(model, Dynamics):
        raise TypeError("compile requires a Dynamics model")
    local = _local_tensor(model)
    if local is None:
        return CompiledDynamics(model, _Kernel(model), None)
    side, local_model = local
    return CompiledDynamics(model, _Kernel(local_model), side)


def _inputs(state, model, duration, start, rtol, atol):
    if not isinstance(model, CompiledDynamics):
        model = compile(model)
    duration, start = real(duration, "duration"), real(start, "start")
    rtol, atol = real(rtol, "rtol"), real(atol, "atol")
    if duration < 0 or not isfinite(start + duration) or (duration and start + duration <= start):
        raise ValueError("duration must be nonnegative and representable at the start time")
    if rtol <= 0 or atol <= 0:
        raise ValueError("solver tolerances must be positive")
    coords = state_array(state, Lowerer())
    if state.space != model.model.space:
        raise SpaceError("dynamics must act on the entire state space")
    return coords, model, duration, start, rtol, atol


def _view(vector, model):
    if model._side is None:
        return vector
    space = model.model.space
    split = vector.reshape(space.left.dim, space.right.dim)
    return split if model._side == 0 else split.T


def _unview(coords, model):
    return (coords.T if model._side == 1 else coords).reshape(-1)


def _integrate(rhs, interval, value, rtol, atol, event=None):
    shape = value.shape
    result = solve_ivp(rhs, interval, value.reshape(-1), events=event, method="DOP853", rtol=rtol, atol=atol)
    if not result.success:
        raise RuntimeError(f"evolution failed: {result.message}")
    return result.y[:, -1].reshape(shape), float(result.t[-1]), result.status == 1


def _coherent(vector, kernel, duration, start, rtol, atol):
    if not kernel.timed:
        return expm_multiply((-1j * duration) * kernel.H, vector)

    def rhs(t, flat):
        H, _, _ = kernel.at(start + t)
        return (-1j * (H @ flat.reshape(vector.shape))).reshape(-1)

    return _integrate(rhs, (0, duration), vector, rtol, atol)[0]


def _master(rho, kernel, duration, start, rtol, atol):
    def rhs(t, flat):
        h, channels, loss = kernel.at(start + t)
        s = flat.reshape(rho.shape)
        out = -1j * (h @ s - (h.T @ s.T).T)
        out -= (loss @ s + (loss.T @ s.T).T) / 2
        for c, _ in channels:
            out += (c.conj() @ (c @ s).T).T
        return out.reshape(-1)

    return _integrate(rhs, (0, duration), rho, rtol, atol)[0]


def evolve(state: State, model: Dynamics | CompiledDynamics, duration: float, *, start: float = 0,
           rtol: float = 1e-9, atol: float = 1e-11) -> State:
    """Deterministic evolution. A ket under dissipation means the initial pure density."""
    coords, model, duration, start, rtol, atol = _inputs(state, model, duration, start, rtol, atol)
    if isinstance(state, Ket) and not model.model.collapse_terms:
        if not duration:
            return state
        value = _coherent(_view(coords, model), model._kernel, duration, start, rtol, atol)
        return ket(state.space, _unview(value, model))
    if coords.ndim == 1:
        coords = np.outer(coords, coords.conj())
    if duration:
        coords = _master(coords, model._full, duration, start, rtol, atol)
    return density_from_array(coords, state.space)


def _waiting_time(kernel, state, elapsed, duration, start, threshold, rtol, atol):
    spectrum = kernel.spectrum
    if spectrum is not None:
        values, vectors, inverse = spectrum
        transformed = inverse @ state

        def flow(t):
            decay = np.exp(values * t)
            return vectors @ (decay * transformed if state.ndim == 1 else decay[:, None] * transformed)

        remaining = duration - elapsed
        end = flow(remaining)
        survival = norm2(end)
        if not isfinite(survival) or survival > norm2(state) + STATE_TOL:
            raise RuntimeError("non-physical no-jump survival probability")
        if survival > threshold:
            return end, duration, False
        waiting = brentq(lambda t: norm2(flow(t)) - threshold if t else norm2(state) - threshold,
                         0, remaining, xtol=2e-14)
        return flow(waiting), elapsed + waiting, True

    def rhs(t, flat):
        H, _, loss = kernel.at(start + t)
        return ((-1j * H - loss / 2) @ flat.reshape(state.shape)).reshape(-1)

    def crossing(t, flat):
        return norm2(flat) - threshold

    crossing.terminal = True
    crossing.direction = -1
    return _integrate(rhs, (elapsed, duration), state, rtol, atol, crossing)


def evolve_once(state: Ket, model: Dynamics | CompiledDynamics, duration: float, *,
                rng: np.random.Generator, start: float = 0, rtol: float = 1e-9, atol: float = 1e-11) -> Ket:
    """One pure-state realization of the prescribed collapse decomposition. Return only its ket."""
    if not isinstance(state, Ket) or not isinstance(rng, np.random.Generator):
        raise TypeError("evolve_once requires a Ket and a NumPy Generator")
    coords, model, duration, start, rtol, atol = _inputs(state, model, duration, start, rtol, atol)
    if not duration:
        return state
    kernel = model._kernel
    coords = _view(coords, model)
    if not model.model.collapse_terms:
        return ket(state.space, _unview(_coherent(coords, kernel, duration, start, rtol, atol), model))

    elapsed = 0.0
    while elapsed < duration:
        threshold = max(rng.random(), np.finfo(float).tiny) * norm2(coords)
        coords, time, jumped = _waiting_time(kernel, coords, elapsed, duration, start, threshold, rtol, atol)
        if not jumped:
            coords = coords / np.sqrt(norm2(coords))
            break
        # Only the norm is lost between jumps. Select a collapse term from its
        # squared action norm at the event time, without revealing the event.
        _, channels, _ = kernel.at(start + time)
        candidates = [L @ coords for L, _ in channels]
        probabilities = np.asarray([norm2(value) for value in candidates])
        total = probabilities.sum()
        if total <= 0 or not isfinite(total):
            raise RuntimeError("jump located at zero or invalid total rate")
        chosen = rng.choice(len(candidates), p=probabilities / total)
        coords = candidates[chosen] / np.sqrt(probabilities[chosen])
        if time <= elapsed:
            raise RuntimeError("jump time could not be resolved at this precision")
        elapsed = time
    return ket(state.space, _unview(coords, model))
