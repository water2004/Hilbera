"""Propagate independent components of a finite Fourier linear generator."""

from functools import lru_cache
from math import floor, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig, expm, solve
from scipy.sparse.csgraph import connected_components

from ..numerics.fourier import evaluate_modes


class _Component:
    def __init__(self, modes):
        self.modes = modes
        self.constant = not any(modes)
        self.period = None
        self.spectrum = None
        if self.constant:
            values, vectors = eig(modes[0.0])
            if np.linalg.cond(vectors) < 1e6:
                self.spectrum = values, vectors, np.linalg.inv(vectors)
        else:
            frequencies = [abs(w) for w in modes if w]
            fundamental = min(frequencies)
            if all(w % fundamental == 0 for w in frequencies):
                self.period = tau / fundamental

    def _integrate(self, state, start, stop, rtol, atol, max_step, dense=False):
        def rhs(t, values):
            return (evaluate_modes(self.modes, t) @ values.reshape(state.shape)).ravel()

        fastest = max(abs(w) for w in self.modes)
        step = (tau / 8) / fastest
        if max_step is not None:
            step = min(max_step, step)
        solution = solve_ivp(rhs, (start, stop), state.ravel(), method="DOP853", dense_output=dense,
                             rtol=rtol, atol=atol, max_step=step)
        if not solution.success:
            raise RuntimeError(f"harmonic evolution failed: {solution.message}")
        return solution

    @lru_cache(maxsize=16)
    def _fundamental_solution(self, rtol, atol, max_step):
        dim = next(iter(self.modes.values())).shape[0]
        identity = np.eye(dim, dtype=complex)
        return self._integrate(identity, 0.0, self.period, rtol, atol, max_step, dense=True).sol

    def propagate(self, state, start, duration, rtol, atol, max_step):
        if duration == 0:
            return state
        if self.constant:
            if self.spectrum is None:
                return expm(self.modes[0.0] * duration) @ state
            values, vectors, inverse = self.spectrum
            decay = np.exp(values * duration)
            return vectors @ ((decay if state.ndim == 1 else decay[:, None]) * (inverse @ state))

        if self.period is None:
            return self._integrate(state, start, start + duration, rtol, atol, max_step).y[:, -1].reshape(state.shape)

        dim = state.shape[0]
        solution = self._fundamental_solution(rtol, atol, max_step)
        first = start % self.period
        if first:
            start_frame = solution(first).reshape((dim, dim))
            singular = np.linalg.svd(start_frame, compute_uv=False)
            noise = max(atol, np.finfo(float).eps * singular[0])
            if singular[-1] * rtol <= noise:
                # A decayed frame can lose absolute accuracy even in one dimension.
                # Reach the next period boundary directly rather than inverting it.
                step = min(duration, self.period - first)
                if step:
                    integrated = self._integrate(state, first, first + step, rtol, atol, max_step)
                    state = integrated.y[:, -1].reshape(state.shape)
                duration -= step
                if not duration:
                    return state
                first = 0.0
            else:
                state = solve(start_frame, state)
        last = first + duration
        periods = floor(last / self.period)
        transition = np.linalg.matrix_power(solution(self.period).reshape((dim, dim)), periods)
        end_frame = solution(last - periods * self.period).reshape((dim, dim))
        return end_frame @ transition @ state


class HarmonicFlow:
    """Exact constant blocks and error-controlled integration of driven blocks."""

    def __init__(self, modes):
        support = next(iter(modes.values())).copy()
        support.data = (support.data != 0).astype(np.int8)
        for frequency, value in modes.items():
            if frequency == next(iter(modes)):
                continue
            edges = value.copy()
            edges.data = (edges.data != 0).astype(np.int8)
            support = support.maximum(edges)
        support.eliminate_zeros()
        count, labels = connected_components(support, directed=False)
        self.components = []
        for index in range(count):
            rows = np.flatnonzero(labels == index)
            part = {w: value[rows, :][:, rows].toarray() for w, value in modes.items()}
            part = {w: a for w, a in part.items() if w == 0 or np.any(a)}
            self.components.append((rows, _Component(part)))

    def apply(self, state, start, duration, *, rtol, atol, max_step):
        result = np.empty_like(state)
        for rows, component in self.components:
            result[rows] = component.propagate(state[rows], start, duration, rtol, atol, max_step)
        return result
