"""Resolve typed linear expressions to arrays in one execution environment."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from functools import cache, lru_cache
from threading import RLock
from weakref import WeakKeyDictionary

from ..algebra.expression import Expression, evaluate_scalar
from ..algebra.space_base import UNIT
from ..algebra.linear import Operator, _Linear, from_expression, from_node
from ..algebra.placement import resolve_ambient
from ..algebra.states import DensityOperator, density_expression
from .basis_order import combination_permutations, permuted_indices, shape
from .execution import execution
from .operator_action import native_actions
from .sparse_coordinates import number_bytes


def numeric_value(values, exe, source, target, *, normalized=False, positive=False, single_history=False,
                  support=None):
    from .resident import CoordinateData

    if isinstance(values, CoordinateData):
        if (values.rows, values.cols) != (target.dim, source.dim):
            raise ValueError("numerical storage does not match the mathematical endpoints")
        support = values.support
    # This is a proved upper bound from the operation that produced the value,
    # never a scan of its rounded coordinates or a new physical endpoint.
    args = (exe, values, normalized, single_history or exe.fp32, support)
    if positive:
        return density_expression(Expression("buffer", args, source, target), positive_by_construction=True)
    return from_expression(source, target, "buffer", args, scoped=True)


_storage = WeakKeyDictionary()


def storage_info(expr):
    """Return resident owners and whether coordinates carried FP32 roundoff."""
    if expr.operation == "buffer":
        return frozenset((expr.args[0],)), expr.args[3]
    known = _storage.get(expr)
    if known is not None:
        return known
    seen, owners, pending = set(), set(), [expr]
    single = False
    while pending:
        term = pending.pop()
        if term in seen:
            continue
        seen.add(term)
        if term.operation == "buffer":
            owners.add(term.args[0])
            single = single or term.args[3]
        else:
            pending.extend(arg for arg in term.args if isinstance(arg, Expression))
    info = _storage[expr] = frozenset(owners), single
    return info


def storage_owners(*expressions):
    if len(expressions) == 1:
        return storage_info(expressions[0])[0]
    return frozenset(owner for expr in expressions for owner in storage_info(expr)[0])


def single_history(*expressions):
    return any(storage_info(expr)[1] for expr in expressions)


def changed_precision(expr, exe):
    return any(owner.precision != exe.precision for owner in storage_owners(expr))


def execution_for(*expressions, backend=None, device=None, precision=None):
    return execution(backend, device=device, precision=precision, owners=storage_owners(*expressions))


def transfer(value, *, backend=None, device=None, precision=None):
    """Move numerical leaves, without changing mathematical structure or normalizing.

    Without a target, move to the configured defaults; otherwise inherit
    unspecified attributes from the value's numerical leaves.
    """
    if not isinstance(value, _Linear):
        raise TypeError("transfer requires a ket, bra, operator, or scalar expression")
    expr = value._expression
    exe = (execution() if backend is device is precision is None else
           execution_for(expr, backend=backend, device=device, precision=precision))
    return move_value(value, exe)


def move_value(value, exe):
    @lru_cache(maxsize=None)
    def migrate(expr):
        if expr.operation == "buffer":
            owner, values, normalized, single, *metadata = expr.args
            if exe is owner:
                return expr
            from .resident import imported

            out = imported(values, owner, exe)
            return Expression("buffer", (exe, out, normalized and owner.fp32 == exe.fp32,
                                          single or exe.fp32, metadata[0] if metadata else None),
                              expr.source, expr.target, expr.scoped)
        args = tuple(migrate(a) if isinstance(a, Expression) else a for a in expr.args)
        return expr if args == expr.args else Expression(expr.operation, args, expr.source, expr.target, expr.scoped)

    expr = migrate(value._expression)
    if expr is value._expression:
        return value
    if isinstance(value, Operator):
        expr = replace(expr, _operand=value._expression.operand)
    if isinstance(value, DensityOperator):
        positive = value._positive_by_construction and not changed_precision(value._expression, exe)
        return density_expression(expr, positive_by_construction=positive)
    return from_node(expr)


@cache
def lowerer(exe):
    return DeviceLowerer(exe)


class DeviceLowerer:
    def __init__(self, exe):
        self.exe, self.runtime = exe, exe.runtime
        self._cache = OrderedDict()
        self._bytes = 0
        self._lock = RLock()

    def __call__(self, expr):
        from .resident import dense

        return dense(self.resident(expr), self.exe)

    def resident(self, expr):
        from .resident import _evaluate_resident, imported

        expr = resolve_ambient(expr)
        buffered = expr.operation == "buffer"
        if buffered:
            owner, values, *_ = expr.args
            if self.exe.compatible(owner):
                return values
        with self._lock:
            if expr in self._cache:
                self._cache.move_to_end(expr)
                return self._cache[expr]
        out = imported(values, owner, self.exe) if buffered else _evaluate_resident(expr, self.exe)
        size = self._storage_bytes(out)
        if size <= 2**20 and (buffered or not storage_owners(expr)):
            with self._lock:
                if expr not in self._cache:
                    self._cache[expr] = out
                    self._bytes += size
                    while self._bytes > 16 * 2**20 or len(self._cache) > 512:
                        _, dropped = self._cache.popitem(last=False)
                        self._bytes -= self._storage_bytes(dropped)
        return out

    def _storage_bytes(self, value):
        from .resident import CoordinateData

        return value.size * ((8 if self.exe.fp32 else 16) + (40 if isinstance(value, CoordinateData) else 0))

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
        if expr.operation == "compose":
            from .factor_states import factor_scalar

            value = factor_scalar(expr, self.exe)
            if value is not None:
                return value
        return evaluate_scalar(expr, resolve=lambda node: self.runtime.trace(self(node)))

    def _evaluate(self, expr):
        r = self.runtime
        op = expr.operation
        a = expr.args
        if expr.source is UNIT and expr.target is UNIT and op not in ("array", "csr", "compose"):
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
            case "indices", (rows, cols, positions):
                return self._unit(rows, cols, (i + rows * j for j, i in enumerate(positions)))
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
                return self._canonical_combination(expr, r.kron(self(first), self(second)))
            case "lift", _:
                action = native_actions(self)(expr)
                return action.apply(r, self.identity(expr.source.dim))
            case "sum" | "stack_kets" | "stack_bras", (first, second):
                return self._canonical_combination(expr, self.direct_sum(self(first), self(second), op))
        raise AssertionError(f"unknown operator expression: {op}")

    def _canonical_combination(self, expr, raw):
        rows, columns = combination_permutations(expr)
        if rows is None and columns is None:
            return raw
        rows = range(raw.rows) if rows is None else rows
        columns = range(raw.cols) if columns is None else columns
        indices = self.runtime.indices([i + raw.rows * j for j in columns for i in rows])
        return self.runtime.gather(raw, indices, raw.rows, raw.cols)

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
