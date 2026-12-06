"""Private QuTiP endpoint solvers for Hilbera coordinate arrays."""

from __future__ import annotations

from functools import cached_property, partial
from threading import Lock

import numpy as np
import qutip as qt
from scipy.sparse import csr_matrix

from ..dynamics.backend import interior_bounds
from ..dynamics.model import Dynamics
from ..numerics.lindblad import LindbladOperators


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
        # QuTiP treats 1x1 objects as scalars, not as Liouvillian inputs.
        self._size = max(2, self._dim)
        self._operators = operators = LindbladOperators(model)
        self._zero = self._operator(operators.zero)
        self._h = self._evo(operators.hamiltonian) if operators.timed_h else self._operator(operators.static_h)
        self._c_ops = [self._evo(partial(operators.collapse, i)) if c is None else self._operator(c)
                       for i, c in enumerate(operators.static_collapse)]
        self._solvers = {}
        self._lock = Lock()

    def _operator(self, matrix):
        data = csr_matrix(matrix, copy=self._dim != self._size)
        if self._dim != self._size:
            data.resize((self._size, self._size))
        return qt.Qobj(data, dims=[[self._size], [self._size]], dtype="csr")

    def _evo(self, evaluate):
        def at(t, interval):
            # QuTiP probes callables at zero for metadata during construction.
            if interval is None:
                return self._zero
            start, left, right = interval
            return self._operator(evaluate(min(max(start + t, left), right)))

        return qt.QobjEvo(at, args={"interval": None}, function_style="pythonic")

    def _arguments(self, start, stop):
        if not self._operators.timed:
            return None
        return {"interval": (start, *interior_bounds(start, stop))}

    @cached_property
    def _coherent_liouvillian(self):
        return qt.liouvillian(self._h)

    def _solver(self, mode, rtol, atol, max_step):
        key = rtol, atol, max_step
        if mode in self._solvers and self._solvers[mode][0] == key:
            return self._solvers[mode][1]
        options = _options(*key)
        if mode == "se":
            solver = qt.SESolver(self._h, options={**options, "normalize_output": False})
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

    def coherent(self, state, start, stop, *, rtol, atol, max_step):
        return self._run("se", state, start, stop, rtol, atol, max_step)

    def once(self, state, start, stop, *, rtol, atol, max_step, rng):
        mode = "mc_ket" if state.ndim == 1 else "mc_density"
        return self._run(mode, state, start, stop, rtol, atol, max_step, rng)

    def operator_flow(self, layout, silent):
        if layout.blocks:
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
        args = self._arguments(start, stop)
        with self._lock:
            self._operators.lower.reset_time()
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
        for i in silent:
            collapse = prepared._c_ops[i]
            self._generator -= qt.spre(collapse) @ qt.spost(collapse.dag())
        self._solver = None

    def matrix(self, start, duration, *, rtol, atol, max_step):
        prepared = self._prepared
        args = prepared._arguments(start, start + duration)
        options = dict(_options(rtol, atol, max_step), normalize_output=False, store_states=True)
        with prepared._lock:
            prepared._operators.lower.reset_time()
            result = qt.propagator(self._generator, duration, args=args, options=options).full()
        if prepared._dim != prepared._size:
            return result[:1, :1]
        return result

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        if coords.ndim == 2:
            return np.column_stack([self.apply(value, start, duration, rtol=rtol, atol=atol, max_step=max_step)
                                    for value in coords.T])
        prepared = self._prepared
        key = rtol, atol, max_step
        if self._solver is None or self._solver[0] != key:
            solver = qt.MESolver(self._generator, options=dict(_options(*key), normalize_output=False))
            self._solver = key, solver
        else:
            solver = self._solver[1]
        state = coords.reshape((prepared._dim, prepared._dim), order="F")
        end = prepared._run(None, state, start, start + duration, *key, solver=solver)
        return end.ravel(order="F")
