"""Import numerical coordinates and lower typed expressions to sparse arrays."""

from __future__ import annotations

from functools import cache
from math import prod, tau

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import block_diag, csr_array, eye_array, hstack, issparse, kron, vstack

from ..algebra.expression import Expression
from ..algebra.linear import Bra, Ket, Operator, Scalar, SpaceError, from_expression, from_node, number, real
from ..algebra.placement import local_terms, on, resolve_ambient, tensor_lift
from ..algebra.spaces import Basis, Space, factors, require_space


def frozen_matrix(data: ArrayLike) -> NDArray[np.complex128]:
    array = np.asarray(data)
    if array.dtype.kind not in "iufc":
        raise TypeError("matrix entries must be numeric")
    array = array.astype(np.complex128, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("matrix entries must be finite")
    return np.frombuffer(array.tobytes(), dtype=np.complex128).reshape(array.shape)


def sparse_max_abs(matrix):
    return np.max(np.abs(matrix.data), initial=0.0)


def _sparse_coordinates(entries):
    if entries.dtype.kind not in "iufc":
        raise TypeError("matrix entries must be numeric")
    coordinates = csr_array(entries, dtype=np.complex128, copy=True)
    coordinates.sum_duplicates()
    coordinates.eliminate_zeros()
    if not np.isfinite(coordinates.data).all():
        raise ValueError("matrix entries must be finite")
    return tuple(np.frombuffer(v.tobytes(), dtype=v.dtype)
                 for v in (coordinates.data, coordinates.indices, coordinates.indptr)) + (coordinates.shape,)


def ket(space: Space, coordinates: ArrayLike) -> Ket:
    """Import a ket in the declared basis of space, without normalization."""
    require_space(space)
    array = np.asarray(coordinates)
    if array.shape != (space.dim,):
        raise ValueError(f"expected ket coordinates of shape {(space.dim,)}, got {array.shape}")
    return from_expression(None, space, "array", (frozen_matrix(array[:, None]),))


def operator(entries: ArrayLike | csr_array, *, source: Space, target: Space) -> Operator:
    """Import a matrix with explicit domain and codomain, in their declared bases."""
    require_space(source)
    require_space(target)
    array = entries if issparse(entries) else np.asarray(entries)
    expected = (target.dim, source.dim)
    if array.shape != expected:
        raise ValueError(f"expected operator matrix of shape {expected}, got {array.shape}")
    if issparse(array):
        return from_expression(source, target, "csr", _sparse_coordinates(array))
    return from_expression(source, target, "array", (frozen_matrix(array),))


def _lift_layout(space, axes):
    dims = tuple(factor.dim for factor in factors(space))
    spectators = tuple(i for i in range(len(dims)) if i not in axes)
    order = axes + spectators
    inverse = tuple(order.index(i) for i in range(len(dims)))
    return dims, order, inverse, prod(dims[i] for i in spectators)


def lift_coordinates(local, space, axes):
    """Extend a local matrix with spectator identities in ambient leaf order."""
    dims, order, inverse, spectators = _lift_layout(space, axes)
    if len(axes) == len(dims):
        return local
    grouped = kron(local, eye_array(spectators, dtype=complex, format="csr"), format="csr")
    if order == tuple(range(len(dims))):
        return grouped
    indices = np.arange(space.dim).reshape(tuple(dims[i] for i in order)).transpose(inverse).ravel()
    return grouped[indices, :][:, indices]


class Lowerer:
    """Cache static subexpressions and share each evaluation of a timed coefficient."""

    def __init__(self):
        self._time_dependent: dict[Expression, bool] = {}
        self._static: dict[Expression, csr_array] = {}
        self._timed: dict[Expression, csr_array] = {}
        self._time: float | None = None

    def reset_time(self) -> None:
        """Invalidate timed values at a new evaluation, keeping static coordinates."""
        self._timed.clear()
        self._time = None

    def timed(self, expr: Expression) -> bool:
        if expr not in self._time_dependent:
            if expr.operation == "power" and expr.args[1] == 0:
                self._time_dependent[expr] = False
            else:
                self._time_dependent[expr] = expr.operation in ("time", "harmonic") or any(
                    self.timed(arg) for arg in expr.args if isinstance(arg, Expression)
                )
        return self._time_dependent[expr]

    def __call__(self, expr: Expression, time: float | None = None) -> csr_array:
        expr = resolve_ambient(expr)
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

    def apply(self, expr: Expression, columns, time: float | None = None):
        """Apply to a few vectors without expanding spectator identities."""
        expr = resolve_ambient(expr)
        if columns.shape[1] <= 16:  # for wide operators the sparse product can be cheaper
            return self._apply(expr, columns, time)
        return self(expr, time) @ columns

    def _apply(self, expr, columns, time, adjoint=False):
        count = columns.shape[1]
        match expr.operation, expr.args:
            case "identity", _:
                return columns
            case "dag", (a,):
                return self._apply(a, columns, time, not adjoint)
            case "compose", (a, b):
                if adjoint:
                    a, b = b, a
                return self._apply(a, self._apply(b, columns, time, adjoint), time, adjoint)
            case "add", (a, b):
                return self._apply(a, columns, time, adjoint) + self._apply(b, columns, time, adjoint)
            case "scale", (c, a):
                coefficient = self(c, time)[0, 0]
                return (coefficient.conjugate() if adjoint else coefficient) * self._apply(a, columns, time, adjoint)
            case "lift", (a, axes):
                values = columns.toarray() if issparse(columns) else columns
                dims, order, inverse, spectators = _lift_layout(expr.source, axes)
                grouped = values.reshape((*dims, count)).transpose((*order, len(dims)))
                result = self._apply(a, grouped.reshape((a.source.dim, spectators * count)), time, adjoint)
                return result.reshape((*(dims[i] for i in order), count)).transpose((*inverse, len(dims))).reshape(
                    (expr.source.dim, count))
            case "tensor", (a, b):
                values = columns.toarray() if issparse(columns) else columns
                a_in, b_in = (arg.target if adjoint else arg.source for arg in (a, b))
                n, m = (space.dim if space is not None else 1 for space in (a_in, b_in))
                if b.operation == "identity":
                    result = self._apply(a, values.reshape((n, m * count)), time, adjoint)
                    return result.reshape((result.shape[0] * m, count))
                rhs = values.reshape((n, m, count)).transpose((1, 0, 2)).reshape((m, n * count))
                result = self._apply(b, rhs, time, adjoint)
                p = result.shape[0]
                rhs = result.reshape((p, n, count)).transpose((1, 0, 2)).reshape((n, p * count))
                result = self._apply(a, rhs, time, adjoint)
                return result.reshape((result.shape[0] * p, count))
            case "power", (_, 0):
                return columns
            case "power", _:
                # Exponentiate only the active matrix, keeping logarithmic cost in the exponent.
                action = local_terms(expr.source, (expr,), ())
                if action is not None:
                    axes, _, (local,), _ = action
                    return self._apply(tensor_lift(local, expr.source, axes), columns, time, adjoint)
        matrix = self(expr, time)
        return (matrix.conj().T if adjoint else matrix) @ columns

    def _evaluate(self, expr: Expression, time: float | None):
        def get(a):
            return self(a, time)

        match expr.operation, expr.args:
            case "array", (a,):
                return a
            case "csr", (data, indices, indptr, shape):
                return csr_array((data, indices, indptr), shape=shape)
            case "scalar", (x,):
                return [[x]]
            case "time", (f,):
                return [[number(f(time))]]
            case "harmonic", (omega,):
                return [[np.exp(1j * ((omega * time) % tau))]]
            case "basis", (dim, index):
                return csr_array(([1.0 + 0j], ([index], [0])), shape=(dim, 1))
            case "identity", (dim,):
                return eye_array(dim, dtype=complex, format="csr")
            case "zero", (dim,):
                return csr_array((dim, dim), dtype=complex)
            case "include", (rows, cols, offset):
                i = np.arange(cols)
                return csr_array((np.ones(cols, complex), (offset + i, i)), shape=(rows, cols))
            case "reorder", (dims, order):
                dim = prod(dims)
                if dim == 0 or order == tuple(range(len(dims))):
                    return eye_array(dim, dtype=complex, format="csr")
                strides = [1] * len(dims)
                for axis in range(len(dims) - 2, -1, -1):
                    strides[axis] = strides[axis + 1] * dims[axis + 1]
                # Read each target row's mixed-radix digits to find its source column.
                rows = np.arange(dim, dtype=np.intp)
                columns = np.zeros_like(rows)
                for axis in reversed(order):
                    columns += (rows % dims[axis]) * strides[axis]
                    rows //= dims[axis]
                return csr_array((np.ones(dim, complex), columns, np.arange(dim + 1, dtype=np.intp)),
                                 shape=(dim, dim))
            case "dag", (a,):
                return get(a).conj().T
            case "add", (a, b):
                return get(a) + get(b)
            case "scale", (coefficient, a):
                return get(coefficient)[0, 0] * get(a)
            case "reciprocal", (a,):
                return [[1 / complex(get(a)[0, 0])]]
            case "compose", (a, b):
                return self.apply(a, get(b), time)
            case "power", (a, exponent):
                if exponent == 0:
                    return eye_array(expr.source.dim, dtype=complex, format="csr")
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
            case "lift", (a, axes):
                return lift_coordinates(get(a), expr.source, axes)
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


def matrix(value: Ket | Bra | Operator, *, space: Space | None = None, source_basis: Basis | None = None,
           target_basis: Basis | None = None, time: float | None = None):
    """Inspect coordinates; this is never a prerequisite for an algebraic operation."""
    if not isinstance(value, (Ket, Bra, Operator)):
        raise TypeError("matrix requires a ket, bra, or operator")
    if space is not None:
        value = on(value, space)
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


def at_time(value: Operator, time: float, *, space: Space | None = None) -> Operator:
    """Fix the time of scalar coefficients without expanding the operator."""
    if not isinstance(value, Operator):
        raise TypeError("at_time requires an Operator")
    time = real(time, "time")
    if space is not None:
        value = on(value, space)
    lower = Lowerer()
    if not lower.timed(value.expression):
        return value

    @cache
    def freeze(expr):
        if not lower.timed(expr):
            return expr
        if expr.source is None and expr.target is None:
            return Expression("scalar", (complex(lower(expr, time)[0, 0]),), None, None)
        args = tuple(freeze(arg) if isinstance(arg, Expression) else arg for arg in expr.args)
        return Expression(expr.operation, args, expr.source, expr.target)

    return from_node(freeze(value.expression))
