"""Resolve typed linear expressions to arrays in one execution environment."""

from __future__ import annotations

from array import array
from collections import OrderedDict
from functools import lru_cache
from math import prod
from threading import RLock

from ..algebra.expression import Expression, evaluate_scalar
from ..algebra.linear import SpaceError, from_expression, from_node
from ..algebra.placement import resolve_ambient, tensor_lift, local_terms
from ..algebra.spaces import factors
from ..algebra.states import DensityOperator, density_expression
from .execution import execution


def shape(expr):
    return (1 if expr.target is None else expr.target.dim, 1 if expr.source is None else expr.source.dim)


def numeric_value(values, exe, source, target, *, normalized=False, positive=False):
    args = (exe, values, normalized)
    if positive:
        return density_expression(Expression("buffer", args, source, target), positive_by_construction=True)
    return from_expression(source, target, "buffer", args)


def storage_owners(expr):
    seen, owners, pending = set(), set(), [expr]
    while pending:
        term = pending.pop()
        if term in seen:
            continue
        seen.add(term)
        if term.operation == "buffer":
            owners.add(term.args[0])
        else:
            pending.extend(arg for arg in term.args if isinstance(arg, Expression))
    return owners


def transfer(value):
    """Explicitly migrate numerical leaves into the current execution environment."""
    exe = execution()

    @lru_cache(maxsize=None)
    def migrate(expr):
        if expr.operation == "buffer":
            owner, values, normalized = expr.args
            if exe.compatible(owner):
                return expr
            data = owner.runtime.download(values)
            if owner.fp32:
                single = array("f")
                single.frombytes(data)
                data = array("d", single).tobytes()
            out = exe.runtime.upload(values.rows, values.cols, data)
            return Expression("buffer", (exe, out, normalized and owner.fp32 == exe.fp32),
                              expr.source, expr.target)
        args = tuple(migrate(a) if isinstance(a, Expression) else a for a in expr.args)
        return expr if args == expr.args else Expression(expr.operation, args, expr.source, expr.target)

    expr = migrate(value.expression)
    if isinstance(value, DensityOperator):
        return density_expression(expr, positive_by_construction=value.positive_by_construction)
    return from_node(expr)


def _number_bytes(values):
    data = array("d")
    for value in values:
        z = complex(value)
        data.extend((z.real, z.imag))
    return data.tobytes()


def permuted_indices(dims, order):
    """The source linear index of each row in the permuted product basis."""
    strides = tuple(prod(dims[i + 1:]) for i in range(len(dims)))
    indices = [0]
    for axis in order:
        indices = [offset + i * strides[axis] for offset in indices for i in range(dims[axis])]
    return indices


def invert_indices(indices):
    inverse = [0] * len(indices)
    for row, column in enumerate(indices):
        inverse[column] = row
    return inverse


@lru_cache(maxsize=4)
def lowerer(exe):
    return DeviceLowerer(exe)


class DeviceLowerer:
    def __init__(self, exe):
        self.exe, self.runtime = exe, exe.runtime
        self._cache = OrderedDict()
        self._bytes = 0
        self._lock = RLock()

    def __call__(self, expr):
        expr = resolve_ambient(expr)
        if expr.operation == "buffer":
            owner, values, _ = expr.args
            if not self.exe.compatible(owner):
                raise ValueError(f"numerical value belongs to {owner.describe()}, not "
                                 f"{self.exe.describe()}; use transfer() explicitly")
            return values
        with self._lock:
            if expr in self._cache:
                self._cache.move_to_end(expr)
                return self._cache[expr]
        out = self._evaluate(expr)
        size = out.size * (8 if self.exe.fp32 else 16)
        if size <= 2**20 and not storage_owners(expr):
            with self._lock:
                if expr not in self._cache:
                    self._cache[expr] = out
                    self._bytes += size
                    while self._bytes > 16 * 2**20 or len(self._cache) > 512:
                        _, dropped = self._cache.popitem(last=False)
                        self._bytes -= dropped.size * (8 if self.exe.fp32 else 16)
        return out

    def zeros(self, rows, cols):
        return self.runtime.full(rows, cols, 0)

    def identity(self, n):
        positions = self.runtime.indices(range(0, n**2, n + 1))
        return self.runtime.place([self.runtime.full(n, 1, 1)], [positions], n, n)

    def _unit(self, rows, cols, positions):
        positions = list(positions)
        return self.runtime.place([self.runtime.full(len(positions), 1, 1)],
                                  [self.runtime.indices(positions)], rows, cols)

    def _region(self, a, rows, offset_row, offset_col):
        return self.runtime.indices([offset_row + r + rows * (offset_col + c)
                                     for c in range(a.cols) for r in range(a.rows)])

    def direct_sum(self, a, b, kind="sum"):
        rows = a.rows if kind == "stack_bras" else a.rows + b.rows
        cols = a.cols if kind == "stack_kets" else a.cols + b.cols
        offset_row = 0 if kind == "stack_bras" else a.rows
        offset_col = 0 if kind == "stack_kets" else a.cols
        return self.runtime.place([a, b], [self._region(a, rows, 0, 0),
                                           self._region(b, rows, offset_row, offset_col)], rows, cols)

    def scalar(self, expr):
        return evaluate_scalar(expr, resolve=lambda node: self.runtime.trace(self(node)))

    def _evaluate(self, expr):
        r = self.runtime
        op = expr.operation
        a = expr.args
        if expr.source is None and expr.target is None and op not in ("array", "csr", "compose"):
            return r.full(1, 1, self.scalar(expr))
        match op, a:
            case "array", (values,):
                rows, cols = shape(expr)
                data = values if isinstance(values, bytes) else values.tobytes(order="F")
                return r.upload(rows, cols, data)
            case "csr", (values, indices, pointers, (rows, cols)):
                ix = r.indices([row + rows * indices[j] for row in range(rows)
                                for j in range(pointers[row], pointers[row + 1])])
                entries = r.upload(len(values), 1, _number_bytes(values))
                return r.place([entries], [ix], rows, cols)
            case "basis", (dim, index):
                return self._unit(dim, 1, (index,))
            case "identity", (dim,):
                return self.identity(dim)
            case "zero", _:
                return self.zeros(*shape(expr))
            case "include", (rows, cols, offset):
                return self._unit(rows, cols, (offset + (rows + 1) * j for j in range(cols)))
            case "reorder", (dims, order):
                ix = permuted_indices(dims, order)
                n = len(ix)
                return self._unit(n, n, (i + n * j for i, j in enumerate(ix)))
            case "dag", (operand,):
                return r.transform(self(operand), True, True)
            case "add", (first, second):
                return r.linear([self(first), self(second)], [1, 1])
            case "scale", (coefficient, operand):
                return r.linear([self(operand)], [self.scalar(coefficient)])
            case "reciprocal", (coefficient,):
                return r.full(1, 1, 1 / self.scalar(coefficient))
            case "compose", (first, second):
                return self.apply(first, self(second))
            case "power", (operand, exponent):
                if exponent == 0:
                    return self.identity(expr.source.dim)
                base = self(operand)
                result = None
                while exponent:
                    if exponent & 1:
                        result = base if result is None else r.matmul(result, base)
                    exponent >>= 1
                    if exponent:
                        base = r.matmul(base, base)
                return result
            case "tensor", (first, second):
                return r.kron(self(first), self(second))
            case "lift", (local, axes):
                n = expr.source.dim
                return self.apply_lift(local, axes, expr.source, self.identity(n))
            case "sum" | "stack_kets" | "stack_bras", (first, second):
                return self.direct_sum(self(first), self(second), op)
        raise AssertionError(f"unknown operator expression: {op}")

    def apply_lift(self, local, axes, space, columns, adjoint=False):
        r = self.runtime
        dims = tuple(s.dim for s in factors(space))
        active = local.source.dim
        rest = columns.rows // active
        if rest == 1 and axes == tuple(range(len(dims))):
            return self.apply(local, columns, adjoint)
        spectators = tuple(i for i in range(len(dims)) if i not in axes)
        basis = permuted_indices(dims, axes + spectators)
        order = [basis[a * rest + b] for b in range(rest) for a in range(active)]
        gather, scatter = column_permutation(self.exe, tuple(order), columns.cols)
        grouped = r.gather(columns, gather, active, rest * columns.cols)
        acted = self.apply(local, grouped, adjoint)
        return r.gather(acted, scatter, columns.rows, columns.cols)

    def apply(self, expr, columns, adjoint=False):
        r = self.runtime
        match expr.operation, expr.args:
            case "identity", _:
                return columns
            case "zero", _:
                rows = shape(expr)[int(adjoint)]
                return self.zeros(rows, columns.cols)
            case "dag", (operand,):
                return self.apply(operand, columns, not adjoint)
            case "compose", (left, right):
                if adjoint:
                    left, right = right, left
                return self.apply(left, self.apply(right, columns, adjoint), adjoint)
            case "add", (left, right):
                return r.linear([self.apply(left, columns, adjoint), self.apply(right, columns, adjoint)], [1, 1])
            case "scale", (coefficient, operand):
                value = self.scalar(coefficient)
                return r.linear([self.apply(operand, columns, adjoint)], [value.conjugate() if adjoint else value])
            case "lift", (local, axes):
                return self.apply_lift(local, axes, expr.source, columns, adjoint)
            case "tensor", (a, b):
                axis = 0 if adjoint else 1
                n, m = shape(a)[axis], shape(b)[axis]
                count = columns.cols
                acted = self.apply(b, columns.view(m, n * count), adjoint)
                q = acted.rows
                index, _ = column_permutation(self.exe, tuple(j + q * i for j in range(q) for i in range(n)), count)
                grouped = r.gather(acted, index, n, q * count)
                acted = self.apply(a, grouped, adjoint)
                p = acted.rows
                _, index = column_permutation(self.exe, tuple(j + q * i for j in range(q) for i in range(p)), count)
                return r.gather(acted, index, p * q, count)
            case "include", (rows, cols, start):
                index = r.indices([c * rows + start + i for c in range(columns.cols) for i in range(cols)])
                if adjoint:
                    return r.gather(columns, index, cols, columns.cols)
                return r.place([columns], [index], rows, columns.cols)
            case "reorder", (dims, order):
                indices = tuple(permuted_indices(dims, order))
                forward, reverse = column_permutation(self.exe, indices, columns.cols)
                return r.gather(columns, reverse if adjoint else forward, columns.rows, columns.cols)
            case "csr", _:
                return r.spmm(_device_sparse(self.exe, expr, adjoint), columns)
            case "power", (_, 0):
                return columns
            case "power", _:
                # The power stays on the proven active factors, not the global identity lift.
                action = local_terms(expr.source, (expr,), ())
                if action is not None:
                    axes, _, (local,), _ = action
                    return self.apply(tensor_lift(local, expr.source, axes), columns, adjoint)
        return r.matmul(self(expr), columns, adjoint, False)


@lru_cache(maxsize=32)
def column_permutation(exe, indices, count):
    n = len(indices)
    reverse = invert_indices(indices)
    r = exe.runtime
    return (r.indices([c * n + i for c in range(count) for i in indices]),
            r.indices([c * n + i for c in range(count) for i in reverse]))


@lru_cache(maxsize=24)
def _device_sparse(exe, expr, adjoint):
    values, indices, offsets, (rows, cols) = expr.args
    if adjoint:
        transposed = [[] for _ in range(cols)]
        for row in range(rows):
            for i in range(offsets[row], offsets[row + 1]):
                transposed[indices[i]].append((row, values[i].conjugate()))
        rows, cols = cols, rows
        values, indices, offsets = [], [], [0]
        for column in transposed:
            for row, value in column:
                indices.append(row)
                values.append(value)
            offsets.append(len(values))
    return exe.runtime.sparse(rows, cols, offsets, indices, values)
