"""Lower placed linear maps to their reusable native actions."""

from functools import cache
from math import inf, sqrt

from ..algebra.expression import is_endomorphism
from ..algebra.placement import local_terms
from ..algebra.spaces import factors
from .basis_order import ket_permutation, permuted_indices, shape
from .sparse_coordinates import adjoint, csr_entries, number_bytes, sparse_reader


def sparse_action(exe, rows, cols, entries, *, drift=False):
    from .._core import OperatorAction

    runtime = exe.runtime
    forward = runtime.sparse(rows, cols, *csr_entries(rows, entries))
    reverse = runtime.sparse(cols, rows, *csr_entries(cols, adjoint(entries)))
    if rows == cols and all(i == j for i, j in entries):
        diagonal = (entries.get((i, i), 0) for i in range(rows))
        # Stationary rates enter exp(t G) directly. Rounding them to FP32
        # first can erase a relative phase, even for an exactly known drift.
        rates = (runtime.phase_rates(list(diagonal)) if drift and exe.fp32 else
                 runtime.upload(rows, 1, number_bytes(diagonal)))
        return OperatorAction(forward, reverse, rates)
    bound = inf
    if drift:
        row_sums, col_sums = [0.] * rows, [0.] * cols
        for (i, j), value in entries.items():
            weight = abs(value)
            row_sums[i] += weight
            col_sums[j] += weight
        bound = sqrt(max(row_sums)) * sqrt(max(col_sums)) * (1 + 8 * exe.epsilon)
    return OperatorAction(forward, reverse, norm_bound=bound)


def _csr_pair(exe, expr):
    values, indices, offsets, (rows, cols) = expr.args
    transposed = [[] for _ in range(cols)]
    for row in range(rows):
        for k in range(offsets[row], offsets[row + 1]):
            transposed[indices[k]].append((row, values[k].conjugate()))
    adj_values, adj_indices, adj_offsets = [], [], [0]
    for column in transposed:
        for row, value in column:
            adj_indices.append(row)
            adj_values.append(value)
        adj_offsets.append(len(adj_values))
    r = exe.runtime
    return (r.sparse(rows, cols, offsets, indices, values),
            r.sparse(cols, rows, adj_offsets, adj_indices, adj_values))


def native_actions(lower, *, batched=False):
    from .._core import OperatorAction

    exe = lower.exe
    read = sparse_reader(lower.scalar)
    item_bytes = 8 if exe.fp32 else 16

    def lift(operand, ambient, axes):
        inner = prepare(operand, True)
        count = len(factors(ambient))
        rest = ambient.dim // operand.source.dim
        if axes == tuple(range(count - len(axes), count)):
            return OperatorAction(inner, rest)
        gather, restore, _, _ = ket_permutation(exe, ambient, axes)
        return OperatorAction(inner, rest, gather, restore)

    def coordinate_action(rows, cols, coordinates):
        if not coordinates:
            return OperatorAction.zero(rows, cols)
        dense_bytes = rows * cols * item_bytes
        # One dense array supports both directions. CSR actions retain
        # separate forward/adjoint values, indices and row pointers.
        csr_bytes = 2 * len(coordinates) * (item_bytes + 8) + (rows + cols + 2) * 8
        if dense_bytes <= max(4096, csr_bytes) and not (
                rows == cols and all(i == j for i, j in coordinates)):
            positions = exe.runtime.indices([i + rows*j for i, j in coordinates])
            values = exe.runtime.upload(len(coordinates), 1, number_bytes(coordinates.values()))
            return OperatorAction(exe.runtime.place([values], [positions], rows, cols))
        return sparse_action(exe, rows, cols, coordinates)

    @cache
    def prepare(expr, batch=batched):
        rows, cols = shape(expr)
        if expr.operation == "identity":
            return OperatorAction.identity(rows)
        if expr.operation == "zero":
            return OperatorAction.zero(rows, cols)
        if expr.operation == "csr":
            forward, reverse = _csr_pair(exe, expr)
            values, indices, offsets, _ = expr.args
            if rows == cols and all(indices[k] == i for i in range(rows)
                                    for k in range(offsets[i], offsets[i + 1])):
                diagonal = (values[offsets[i]] if offsets[i] != offsets[i+1] else 0 for i in range(rows))
                rates = exe.runtime.upload(rows, 1, number_bytes(diagonal))
                return OperatorAction(forward, reverse, rates)
            return OperatorAction(forward, reverse)
        if expr.operation in ("array", "buffer"):
            return OperatorAction(lower(expr))
        if expr.operation == "lift":
            inner, axes = expr.args
            return lift(inner, expr.source, axes)
        if is_endomorphism(expr):
            local = local_terms(expr.source, (expr,), ())
            if local is not None:
                axes, _, (inner,), _ = local
                return lift(inner, expr.source, axes)

        # A compact local matrix consumes one batch directly. Resolve placement
        # first so spectator identities never become entries in this candidate.
        # Reuse the small dense storage allowance from coordinate lowering.
        if (batch and expr.operation in ("tensor", "sum", "stack_kets", "stack_bras")
                and rows * cols * item_bytes <= 4096):
            coordinates = read(expr)
            if coordinates is not None:
                return coordinate_action(rows, cols, coordinates)

        match expr.operation, expr.args:
            case "tensor", (a, b):
                return OperatorAction(prepare(a, batch), prepare(b, batch))
            case "sum" | "stack_kets" | "stack_bras", (a, b):
                return OperatorAction.blocks(prepare(a, batch), prepare(b, batch), expr.operation != "stack_bras",
                                             expr.operation != "stack_kets")
            case "dag", (operand,):
                return prepare(operand, batch).dual()
            case "scale", (coefficient, operand):
                return prepare(operand, batch).scaled(lower.scalar(coefficient))

        coordinates = read(expr)
        if coordinates is not None:
            return coordinate_action(rows, cols, coordinates)

        match expr.operation, expr.args:
            case "add", (a, b):
                return OperatorAction.add(prepare(a, batch), prepare(b, batch))
            case "compose", (a, b):
                return OperatorAction.compose(prepare(a, batch), prepare(b, batch))
            case "power", (operand, exponent):
                base, result = prepare(operand, batch), OperatorAction.identity(rows)
                while exponent:
                    if exponent & 1:
                        result = OperatorAction.compose(result, base)
                    exponent >>= 1
                    if exponent:
                        base = OperatorAction.compose(base, base)
                return result
            case "include", (_, _, start):
                return sparse_action(exe, rows, cols, {(start + i, i): 1 for i in range(cols)})
            case "reorder", (dims, order):
                return sparse_action(exe, rows, cols, {(i, j): 1 for i, j in enumerate(permuted_indices(dims, order))})
        # A scalar or an explicitly exported coordinate rectangle has no
        # larger implicit Hilbert matrix to recover.
        if min(rows, cols) == 1:
            return OperatorAction(lower(expr))
        raise AssertionError(f"unhandled linear expression: {expr.operation}")

    return prepare
