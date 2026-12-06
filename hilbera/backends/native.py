"""SciPy reference backend, with exact small constant-generator flows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, reduce
from math import isfinite
from operator import and_

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.sparse import csr_array
from scipy.sparse.linalg import expm_multiply

from ..algebra.expression import Expression
from ..algebra.placement import factors, tensor_lift
from ..algebra.spaces import TensorSpace
from ..dynamics.model import Dynamics
from ..numerics.coordinates import Lowerer
from ..numerics.fourier import accumulate, adjoint_modes, operator_modes, product_modes
from ..numerics.states import STATE_TOL, norm2
from .harmonic_flow import HarmonicFlow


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

    @cached_property
    def constant_no_jump(self):
        return -1j * self.H - self.loss / 2 if not self.timed else None

    @cached_property
    def harmonic_no_jump(self):
        if not self.timed or self.shape[0] > 192:
            return None
        modes = {0.0: -1j * self.H - self.loss / 2}
        h_modes = {0.0: self.H}
        for term in self.timed_H:
            terms = operator_modes(term, self.lower)
            if terms is None:
                return None
            for w, value in terms.items():
                accumulate(modes, w, -1j * value)
                accumulate(h_modes, w, value)
        for w, value in h_modes.items():
            partner = h_modes.get(-w, csr_array(self.shape, dtype=complex))
            difference = value - partner.conj().T
            if np.max(np.abs(difference.data), initial=0.0) > 1e-10:
                raise ValueError("the total harmonic Hamiltonian must be Hermitian")
        for term in self.timed_L:
            terms = operator_modes(term, self.lower)
            if terms is None:
                return None
            loss = product_modes(adjoint_modes(terms), terms, lambda a, b: a @ b)
            for w, value in loss.items():
                accumulate(modes, w, -0.5 * value)
        return HarmonicFlow(modes)


def _tensor_actions(term):
    """Recognize an identity spectator, including an ordered tensor placement."""
    if term.operation == "tensor":
        a, b = term.args
        if isinstance(term.source, TensorSpace):
            split, count = len(factors(term.source.left)), len(factors(term.source))
            if b.operation == "identity":
                yield tuple(range(split)), a
                yield from _tensor_actions(a)
            if a.operation == "identity":
                yield tuple(range(split, count)), b
                for axes, local in _tensor_actions(b):
                    yield tuple(split + i for i in axes), local
    elif term.operation == "compose":
        left, permutation = term.args
        if left.operation == "compose" and permutation.operation == "reorder":
            inverse, middle = left.args
            if inverse.operation == "dag" and inverse.args[0] is permutation:
                order = permutation.args[1]
                for axes, local in _tensor_actions(middle):
                    yield tuple(order[i] for i in axes), local
                return
    if term.operation in ("add", "compose", "scale", "dag", "power"):
        operators = tuple(arg for arg in term.args if isinstance(arg, Expression) and arg.source is not None)
        if operators and all(arg.source == arg.target == term.source for arg in operators):
            options = [_action_options(arg) for arg in operators]
            for (axes, space) in options[0]:
                key = axes, space
                if all(key in item for item in options):
                    active = dict(zip(operators, (item[key] for item in options), strict=True))
                    args = tuple(active.get(arg, arg) for arg in term.args)
                    yield axes, Expression(term.operation, args, space, space)


def _action_options(term):
    return {(axes, local.source): local for axes, local in _tensor_actions(term)}


def _local_tensor(model):
    """Remove only identities that are common spectators for every term."""
    full_axes = tuple(range(len(factors(model.space))))
    axes = full_axes
    while isinstance(model.space, TensorSpace):
        terms = model.coherent_terms + model.collapse_terms
        options = [_action_options(term) for term in terms]
        common = next((key for key in options[0] if all(key in item for item in options)), None)
        if common is not None:
            indices, space = common
            local = tuple(item[common] for item in options)
        else:
            if not all(options):
                break
            # One term can act on A alone while another acts on A and F.
            # The spectators of their union can still be removed.
            keys = tuple(min(item, key=lambda key: len(key[0])) for item in options)
            indices = tuple(sorted({axis for positions, _ in keys for axis in positions}))
            leaves = factors(model.space)
            if len(indices) == len(leaves):
                break
            space = reduce(and_, (leaves[i] for i in indices))
            local = tuple(tensor_lift(item[key], space, tuple(indices.index(i) for i in key[0]))
                          for item, key in zip(options, keys, strict=True))
        axes = tuple(axes[i] for i in indices)
        n = len(model.coherent_terms)
        model = Dynamics(space, local[:n], local[n:])
    if axes == full_axes:
        return None
    return (*axes, *(i for i in full_axes if i not in axes)), model


@dataclass(frozen=True, eq=False)
class _Prepared:
    model: Dynamics
    _kernel: _Kernel
    _axis_order: tuple[int, ...] | None

    @cached_property
    def _full(self):
        return self._kernel if self._axis_order is None else _Kernel(self.model)

    def deterministic(self, state, start, stop, *, rtol, atol, max_step):
        if state.ndim == 1:
            value = _coherent(_view(state, self), self._kernel, start, stop, rtol, atol, max_step)
            return _unview(value, self)
        return _master(state, self._full, start, stop, rtol, atol, max_step)

    def once(self, state, start, stop, *, rng, rtol, atol, max_step):
        if not self.model.collapse_terms:
            return self.deterministic(state, start, stop, rtol=rtol, atol=atol, max_step=max_step)
        is_density = state.ndim == 2
        kernel = self._full if is_density else self._kernel
        value = state if is_density else _view(state, self)
        value = _sample(kernel, value, start, stop, is_density, rng, rtol, atol, max_step)
        return value if is_density else _unview(value, self)

    def operator_flow(self, indices, silent):
        from .operator_flow import OperatorFlow
        return OperatorFlow(self.model, indices, silent)


def prepare(model: Dynamics) -> _Prepared:
    local = _local_tensor(model)
    if local is None:
        return _Prepared(model, _Kernel(model), None)
    order, local_model = local
    return _Prepared(model, _Kernel(local_model), order)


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
    # Evaluate a known discontinuity from inside this interval.
    left, right = np.nextafter(start, stop), np.nextafter(stop, start)
    return lambda t: float(min(max(start + t, left), right))


def _coherent(vector, kernel, start, stop, rtol, atol, max_step):
    duration = stop - start
    if not kernel.timed:
        return expm_multiply((-1j * duration) * kernel.H, vector)
    clock = _clock(start, stop)

    def rhs(t, flat):
        H, _, _ = kernel.at(clock(t))
        return (-1j * (H @ flat.reshape(vector.shape))).reshape(-1)

    return _integrate(rhs, (0, duration), vector, rtol, atol, max_step)[0]


def _master(rho, kernel, start, stop, rtol, atol, max_step):
    clock = _clock(start, stop)

    def rhs(t, flat):
        h, channels, loss = kernel.at(clock(t))
        s = flat.reshape(rho.shape)
        out = -1j * (h @ s - (h.T @ s.T).T)
        out -= (loss @ s + (loss.T @ s.T).T) / 2
        for c, _ in channels:
            out += (c.conj() @ (c @ s).T).T
        return out.reshape(-1)

    return _integrate(rhs, (0, stop - start), rho, rtol, atol, max_step)[0]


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
        candidates = [_apply(L, coords, is_density) for L, _ in channels]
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
