"""Lower the algebra's typed expressions to numerical coordinates."""

from __future__ import annotations

from math import isfinite
from numbers import Number, Real

import numpy as np
from scipy.sparse import block_diag, csr_array, eye_array, hstack, kron, vstack

from .algebra import Basis, Expression, Scalar, SpaceError, _Linear


def real(value, what: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{what} must be real")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{what} must be finite")
    return value


def number(value) -> complex:
    if not isinstance(value, Number) or isinstance(value, (bool, np.bool_)):
        raise TypeError("a scalar coefficient must be numeric")
    value = complex(value)
    if not np.isfinite(value):
        raise ValueError("a scalar coefficient must be finite")
    return value


class Lowerer:
    """Cache static subexpressions and share each evaluation of a timed coefficient."""

    def __init__(self):
        self._time_dependent: dict[Expression, bool] = {}
        self._static: dict[Expression, csr_array] = {}
        self._timed: dict[Expression, csr_array] = {}
        self._time: float | None = None

    def timed(self, expr: Expression) -> bool:
        if expr not in self._time_dependent:
            self._time_dependent[expr] = expr.operation == "time" or any(
                self.timed(arg) for arg in expr.args if isinstance(arg, Expression)
            )
        return self._time_dependent[expr]

    def __call__(self, expr: Expression, time: float | None = None) -> csr_array:
        if self.timed(expr):
            if time is None:
                raise ValueError("supply time to evaluate a time-dependent expression")
            if time != self._time:
                self._timed.clear()
                self._time = time
            cache = self._timed
        else:
            cache = self._static
        if expr not in cache:
            value = csr_array(self._evaluate(expr, time))
            if not np.isfinite(value.data).all():
                raise ValueError("non-finite expression")
            cache[expr] = value
        return cache[expr]

    def _evaluate(self, expr: Expression, time: float | None):
        def get(a):
            return self(a, time)

        match expr.operation, expr.args:
            case "array", (a,):
                return a
            case "scalar", (x,):
                return [[x]]
            case "time", (f,):
                return [[number(f(time))]]
            case "basis", (dim, index):
                return csr_array(([1.0 + 0j], ([index], [0])), shape=(dim, 1))
            case "identity", (dim,):
                return eye_array(dim, dtype=complex, format="csr")
            case "zero", (dim,):
                return csr_array((dim, dim), dtype=complex)
            case "include", (rows, cols, offset):
                i = np.arange(cols)
                return csr_array((np.ones(cols, complex), (offset + i, i)), shape=(rows, cols))
            case "swap", (m, n):
                i = np.arange(m * n)
                return csr_array((np.ones(m * n, complex), ((i % n) * m + i // n, i)), shape=(m * n, m * n))
            case "dag", (a,):
                return get(a).conj().T
            case "add", (a, b):
                return get(a) + get(b)
            case "scale", (coefficient, a):
                return get(coefficient)[0, 0] * get(a)
            case "reciprocal", (a,):
                return [[1 / complex(get(a)[0, 0])]]
            case "compose", (a, b):
                return get(a) @ get(b)
            case "power", (a, exponent):
                base = get(a)
                value = eye_array(base.shape[0], dtype=complex, format="csr")
                while exponent:
                    if exponent % 2:
                        value = value @ base
                    exponent //= 2
                    if exponent:
                        base = base @ base
                return value
            case "tensor", (a, b):
                return kron(get(a), get(b), format="csr")
            case "stack_kets", (a, b):
                return vstack((get(a), get(b)), format="csr")
            case "stack_bras", (a, b):
                return hstack((get(a), get(b)), format="csr")
            case "sum", (a, b):
                return block_diag((get(a), get(b)), format="csr")
        raise AssertionError(f"unknown expression: {expr.operation}")


def _basis_matrix(basis: Basis, space, lower: Lowerer, time: float | None):
    if not isinstance(basis, Basis) or basis.space != space:
        raise SpaceError("coordinate basis does not belong to this space")
    change = np.column_stack([lower(v.expression, time).toarray() for v in basis.vectors])
    if not np.allclose(change.conj().T @ change, np.eye(space.dim), rtol=0, atol=1e-12):
        raise ValueError("coordinate basis kets must be orthonormal")
    return change


def matrix(value: _Linear, *, source_basis: Basis | None = None, target_basis: Basis | None = None,
           time: float | None = None):
    """Inspect coordinates; this is never a prerequisite for an algebraic operation."""
    if not isinstance(value, _Linear) or isinstance(value, Scalar):
        raise TypeError("matrix requires a ket, bra, or operator")
    if time is not None:
        time = real(time, "time")
    lower = Lowerer()
    array = lower(value.expression, time).toarray()
    if source_basis is not None:
        array = array @ _basis_matrix(source_basis, value.source, lower, time)
    if target_basis is not None:
        array = _basis_matrix(target_basis, value.target, lower, time).conj().T @ array
    return array


def scalar_value(value: Scalar, *, time: float | None = None) -> complex:
    if not isinstance(value, Scalar):
        raise TypeError("scalar_value requires a scalar expression")
    return complex(Lowerer()(value.expression, None if time is None else real(time, "time"))[0, 0])
