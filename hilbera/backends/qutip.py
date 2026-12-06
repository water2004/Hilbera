"""Private QuTiP endpoint solvers for Hilbera coordinate arrays."""

from __future__ import annotations

from functools import cached_property
from math import nextafter
from threading import Lock

import numpy as np
import qutip as qt
from scipy.sparse import csr_array, csr_matrix

from ..dynamics.model import Dynamics
from ..numerics.coordinates import Lowerer


def prepare(model: Dynamics) -> _Prepared:
    return _Prepared(model)


def _options(rtol, atol, max_step):
    # Verner's integrator is reentrant across separate prepared models.
    return {
        "method": "vern9", "rtol": rtol, "atol": atol,
        "max_step": 0 if max_step is None else max_step, "nsteps": 100000,
        "progress_bar": "", "store_states": False, "store_final_state": True,
    }


class _Prepared:
    def __init__(self, model: Dynamics):
        self._dim = model.space.dim
        self._collapse_terms = model.collapse_terms
        # QuTiP treats 1x1 objects as scalars, not as Liouvillian inputs.
        self._size = max(2, self._dim)
        lower = self._lower = Lowerer()
        zero = csr_array((self._dim, self._dim), dtype=complex)
        self._zero = self._operator(zero)
        static_h, timed_h = zero, []
        for term in model.coherent_terms:
            if lower.timed(term):
                timed_h.append(term)
            else:
                static_h = static_h + lower(term)
        self._h = self._evo(static_h, timed_h, hermitian=True)
        self._c_ops = [
            self._evo(zero, (term,)) if lower.timed(term) else self._operator(lower(term))
            for term in model.collapse_terms
        ]
        self._timed = bool(timed_h) or any(isinstance(c, qt.QobjEvo) for c in self._c_ops)
        self._solvers = {}
        self._lock = Lock()

    def _operator(self, matrix, *, hermitian=False):
        if hermitian:
            difference = matrix - matrix.conj().T
            scale = np.max(np.abs(matrix.data), initial=0.0)
            if np.max(np.abs(difference.data), initial=0.0) > 1e-12 * (1 + scale):
                raise ValueError("the total Hamiltonian must be Hermitian")
        data = csr_matrix(matrix, copy=self._dim != self._size)
        if self._dim != self._size:
            data.resize((self._size, self._size))
        return qt.Qobj(data, dims=[[self._size], [self._size]], dtype="csr")

    def _evo(self, static, timed, *, hermitian=False):
        if not timed:
            return self._operator(static, hermitian=hermitian)

        def at(t, interval):
            # QuTiP probes callables at zero for metadata during construction.
            if interval is None:
                return self._zero
            start, left, right, lower = interval
            time = min(max(start + t, left), right)
            matrix = sum((lower(term, time) for term in timed), static)
            return self._operator(matrix, hermitian=hermitian)

        return qt.QobjEvo(at, args={"interval": None}, function_style="pythonic")

    @cached_property
    def _coherent_liouvillian(self):
        return qt.liouvillian(self._h)

    def _solver(self, mode, rtol, atol, max_step):
        key = rtol, atol, max_step
        if mode in self._solvers and self._solvers[mode][0] == key:
            return self._solvers[mode][1]
        options = _options(rtol, atol, max_step)
        if mode == "se":
            solver = qt.SESolver(self._h, options={**options, "normalize_output": False})
        elif mode == "me":
            solver = qt.MESolver(self._h, self._c_ops, options={**options, "normalize_output": False})
        else:
            # A coherent superoperator evolves the density under one record,
            # rather than sampling a ket from its initial-state ensemble.
            generator = self._coherent_liouvillian if mode == "mc_density" else self._h
            options.update(
                keep_runs_results=True, norm_steps=100, norm_t_tol=1e-12,
                norm_tol=min(1e-4, max(rtol, atol, 1e-12)),
            )
            solver = qt.MCSolver(generator, self._c_ops, options=options)
        self._solvers[mode] = key, solver
        return solver

    def deterministic(self, state: np.ndarray, start: float, stop: float, *,
                      rtol: float, atol: float, max_step: float | None) -> np.ndarray:
        mode = "se" if state.ndim == 1 else "me"
        return self._run(mode, state, start, stop, rtol, atol, max_step)

    def once(self, state: np.ndarray, start: float, stop: float, *,
             rtol: float, atol: float, max_step: float | None,
             rng: np.random.Generator) -> np.ndarray:
        if not self._c_ops:
            return self.deterministic(state, start, stop, rtol=rtol, atol=atol, max_step=max_step)
        mode = "mc_ket" if state.ndim == 1 else "mc_density"
        return self._run(mode, state, start, stop, rtol, atol, max_step, rng)

    def operator_flow(self, indices, silent):
        if not np.array_equal(indices, np.arange(self._dim**2)):
            raise NotImplementedError("the QuTiP adapter evaluates full density maps; use Native for block layouts")
        return _OperatorFlow(self, silent)

    def _run(self, mode, state, start, stop, rtol, atol, max_step, rng=None, *, solver=None):
        if start == stop:
            return state.copy()
        is_ket = state.ndim == 1
        columns = 1 if is_ket else self._size
        coords = state.reshape(self._dim, -1)
        if self._dim != self._size:
            coords = np.pad(coords, ((0, 1), (0, int(not is_ket))))
        initial = qt.Qobj(coords, dims=[[self._size], [columns]], dtype="dense")
        times = (0.0, stop - start)
        args = None
        if self._timed:
            # Updating args invalidates QuTiP's callable cache across intervals.
            right = nextafter(stop, start)
            left = min(nextafter(start, stop), right)
            args = {"interval": (start, left, right, self._lower)}
        with self._lock:
            self._lower.reset_time()
            if solver is None:
                solver = self._solver(mode, rtol, atol, max_step)
            if rng is None:
                # Deterministic run() initializes its integrator before updating args.
                if args is not None:
                    solver.rhs.arguments(args)
                final = solver.run(initial, times).final_state
            else:
                result = solver.run(initial, times, args=args, ntraj=1, seeds=[rng])
                final = result.runs_final_states[0]
            coords = final.full()
            return coords[:self._dim, 0] if is_ket else coords[:self._dim, :self._dim]


class _OperatorFlow:
    def __init__(self, prepared, silent):
        self._prepared = prepared
        self._generator = qt.liouvillian(prepared._h, prepared._c_ops)
        for expression, collapse in zip(prepared._collapse_terms, prepared._c_ops, strict=True):
            if expression in silent:
                self._generator -= qt.spre(collapse) @ qt.spost(collapse.dag())
        self._solver = None

    def matrix(self, start, duration, *, rtol, atol, max_step):
        prepared = self._prepared
        stop = start + duration
        args = None
        if prepared._timed:
            right = nextafter(stop, start)
            args = {"interval": (start, min(nextafter(start, stop), right), right, prepared._lower)}
        # Integrated as a linear map, not as individually normalized states.
        options = dict(_options(rtol, atol, max_step), normalize_output=False, store_states=True)
        with prepared._lock:
            prepared._lower.reset_time()
            result = qt.propagator(self._generator, duration, args=args, options=options).full()
        if prepared._dim != prepared._size:
            return result[:1, :1]
        return result

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        prepared = self._prepared
        key = rtol, atol, max_step
        if self._solver is None or self._solver[0] != key:
            solver = qt.MESolver(self._generator, options=dict(_options(*key), normalize_output=False))
            self._solver = key, solver
        else:
            solver = self._solver[1]
        # Evolve this operator directly; a weighted branch is not a unit-trace state.
        state = coords.reshape((prepared._dim, prepared._dim), order="F")
        end = prepared._run(None, state, start, start + duration, *key, solver=solver)
        return end.ravel(order="F")
