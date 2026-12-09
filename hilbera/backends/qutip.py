"""Private QuTiP endpoint solvers for Hilbera coordinate arrays."""

from __future__ import annotations

from functools import cached_property
from threading import Lock

import numpy as np
import qutip as qt

from ..algebra.expression import evaluate_scalar, expression_timed
from ..dynamics.backend import interior_bounds
from ..dynamics.model import Dynamics
from ..numerics.coordinates import export_array, upload_array
from ..numerics.execution import execution as select, uniform
from ..numerics.fourier import operator_terms
from ..numerics.lowering import lowerer


def prepare(model: Dynamics, *, execution=None) -> _Prepared:
    return _Prepared(model, execution or select("qutip"))


def _options(rtol, atol, max_step):
    # Verner's integrator is reentrant across separate prepared models.
    return {
        "method": "vern9", "rtol": rtol, "atol": atol,
        "max_step": 0 if max_step is None else max_step, "nsteps": 100000,
        "progress_bar": "", "store_states": False, "store_final_state": True,
    }


class _Prepared:
    def __init__(self, model: Dynamics, exe):
        self.exe = exe
        self._dim = model.space.dim
        # QuTiP treats 1x1 objects as scalars, not as Liouvillian inputs.
        self._size = max(2, self._dim)
        H = tuple(term for expr in model._coherent_terms for term in operator_terms(expr))
        self._zero = self._operator(np.zeros((self._dim, self._dim), dtype=complex))
        self._terms = {}
        self._h = self._group(H, hermitian=True)
        self._c_ops = [self._group(operator_terms(expr)) for expr in model._collapse_terms]
        self._timed = isinstance(self._h, qt.QobjEvo) or any(isinstance(c, qt.QobjEvo) for c in self._c_ops)
        self._solvers = {}
        self._lock = Lock()

    def _operator(self, matrix):
        if self._dim != self._size:
            matrix = np.pad(matrix, ((0, 1), (0, 1)))
        return qt.Qobj(matrix, dims=[[self._size], [self._size]], dtype="dense")

    def _group(self, terms, *, hermitian=False):
        lower = lowerer(self.exe)
        terms = [(coefficient, export_array(self.exe, lower(expr))) for coefficient, expr in terms]

        def evaluate(time):
            if self._terms.get("time") != time:
                self._terms = {"time": time}
            total = np.zeros((self._dim, self._dim), dtype=complex)
            for coefficient, value in terms:
                if coefficient not in self._terms:
                    self._terms[coefficient] = evaluate_scalar(coefficient, time, resolve=lower.scalar)
                total += self._terms[coefficient] * value
            if hermitian and np.max(np.abs(total - total.conj().T)) > 1e-12 * (1 + np.max(np.abs(total))):
                raise ValueError("the total Hamiltonian must be Hermitian")
            return self._operator(total)

        if not any(expression_timed(coefficient) for coefficient, _ in terms):
            return evaluate(None)

        def at(t, interval):
            # QuTiP probes callables at zero for metadata during construction.
            if interval is None:
                return self._zero
            start, left, right = interval
            return evaluate(min(max(start + t, left), right))

        return qt.QobjEvo(at, args={"interval": None}, function_style="pythonic")

    def _arguments(self, start, duration):
        if not self._timed or not duration:
            return None
        return {"interval": (start, *interior_bounds(start, start + duration))}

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

    def coherent(self, state, start, duration, *, rtol, atol, max_step):
        values = export_array(self.exe, state)[:, 0]
        return upload_array(self.exe, self._run("se", values, start, duration, rtol, atol, max_step)[:, None])

    def once(self, state, start, duration, *, rtol, atol, max_step, rng, mixed):
        values = export_array(self.exe, state)
        if not isinstance(rng, np.random.Generator):
            draw = self.exe.runtime.uniform() if rng is None else uniform(rng)
            rng = np.random.default_rng(int(draw * (1 << 53)))
        if mixed:
            result = self._run("mc_density", values, start, duration, rtol, atol, max_step, rng)
        else:
            result = self._run("mc_ket", values[:, 0], start, duration, rtol, atol, max_step, rng)[:, None]
        return upload_array(self.exe, result)

    def operator_flow(self, layout, silent):
        if layout.restricted:
            raise NotImplementedError("the QuTiP adapter evaluates full density maps; use Native for block layouts")
        return _OperatorFlow(self, silent)

    def _run(self, mode, state, start, duration, rtol, atol, max_step, rng=None, *, solver=None):
        if not duration:
            return state.copy()
        is_ket = state.ndim == 1
        columns = 1 if is_ket else self._size
        coords = state.reshape(self._dim, -1)
        if self._dim != self._size:
            coords = np.pad(coords, ((0, 1), (0, int(not is_ket))))
        initial = qt.Qobj(coords, dims=[[self._size], [columns]], dtype="dense")
        times = (0.0, duration)
        args = self._arguments(start, duration)
        with self._lock:
            self._terms.clear()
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
        rtol, atol = _tolerances(prepared, rtol, atol)
        args = prepared._arguments(start, duration)
        options = dict(_options(rtol, atol, max_step), normalize_output=False, store_states=True)
        with prepared._lock:
            prepared._terms.clear()
            result = qt.propagator(self._generator, duration, args=args, options=options).full()
        if prepared._dim != prepared._size:
            result = result[:1, :1]
        return upload_array(prepared.exe, result)

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        prepared = self._prepared
        values = export_array(prepared.exe, coords)
        rtol, atol = _tolerances(prepared, rtol, atol)
        key = rtol, atol, max_step
        if self._solver is None or self._solver[0] != key:
            solver = qt.MESolver(self._generator, options=dict(_options(*key), normalize_output=False))
            self._solver = key, solver
        else:
            solver = self._solver[1]
        n = prepared._dim
        result = np.column_stack([prepared._run(None, column.reshape((n, n), order="F"),
                                                start, duration, *key, solver=solver).ravel(order="F")
                                  for column in values.T])
        return upload_array(prepared.exe, result)


def _tolerances(prepared, rtol, atol):
    r, a = prepared.exe.tolerances
    return r if rtol is None else rtol, a if atol is None else atol
