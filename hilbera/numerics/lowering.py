"""Resolve typed linear expressions to arrays in one execution environment."""

from __future__ import annotations

from array import array
from collections import OrderedDict
from functools import lru_cache
from threading import RLock

from ..algebra.expression import Expression, evaluate_scalar
from ..algebra.linear import SpaceError, from_expression, from_node
from ..algebra.placement import resolve_ambient
from ..algebra.states import DensityOperator, density_expression
from .basis_order import permuted_indices, shape
from .execution import execution
from .operator_action import native_actions
from .sparse_coordinates import number_bytes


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
                entries = r.upload(len(values), 1, number_bytes(values))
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
            case "lift", _:
                action = native_actions(self, dense_below=0)(expr)
                return action.apply(r, self.identity(expr.source.dim))
            case "sum" | "stack_kets" | "stack_bras", (first, second):
                return self.direct_sum(self(first), self(second), op)
        raise AssertionError(f"unknown operator expression: {op}")

    def action(self, expr):
        expr = resolve_ambient(expr)
        rows, cols = shape(expr)
        if rows * cols <= 65536 and not storage_owners(expr):
            return _cached_action(self, expr)
        return native_actions(self)(expr)

    def apply(self, expr, columns, adjoint=False):
        if expr.operation == "identity":
            return columns
        return self.action(expr).apply(self.runtime, columns, adjoint)


@lru_cache(maxsize=24)
def _cached_action(lower, expr):
    return native_actions(lower)(expr)
