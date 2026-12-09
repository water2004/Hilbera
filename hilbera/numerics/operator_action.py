"""Lower placed linear maps to their reusable native actions."""

from functools import cache
from math import inf, sqrt

from ..algebra.expression import is_endomorphism
from .tensor_support import local_terms
from ..algebra.spaces import factors
from .basis_order import combination_permutations, ket_permutation, shape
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


def native_actions(lower, *, columns=1):
    from .._core import OperatorAction

    exe = lower.exe
    read = sparse_reader(lower.scalar)
    item_bytes = 8 if exe.fp32 else 16

    # Limit symbolic temporaries when considering fusion of compact factors.
    compact_bytes = 4096
    compact_read = sparse_reader(lower.scalar, limit=compact_bytes // item_bytes)

    def lift(operand, ambient, axes, batch):
        count = len(factors(ambient))
        rest = ambient.dim // operand.source.dim
        inner = prepare(operand, batch * rest)
        if axes == tuple(range(count - len(axes), count)):
            return OperatorAction(inner, rest)
        gather, restore, _, _ = ket_permutation(exe, ambient, axes)
        return OperatorAction(inner, rest, gather, restore)

    def coordinate_action(rows, cols, coordinates, *, allow_dense=True):
        if not coordinates:
            return OperatorAction.zero(rows, cols)
        dense_bytes = rows * cols * item_bytes
        # One dense array supports both directions. CSR actions retain
        # separate forward/adjoint values, indices and row pointers.
        csr_bytes = 2 * len(coordinates) * (item_bytes + 8) + (rows + cols + 2) * 8
        if allow_dense and dense_bytes <= max(compact_bytes, csr_bytes) and not (
                rows == cols and all(i == j for i, j in coordinates)):
            positions = exe.runtime.indices([i + rows*j for i, j in coordinates])
            values = exe.runtime.upload(len(coordinates), 1, number_bytes(coordinates.values()))
            return OperatorAction(exe.runtime.place([values], [positions], rows, cols))
        return sparse_action(exe, rows, cols, coordinates)

    def canonical_combination(expr, raw):
        rows, columns = combination_permutations(expr)
        if columns is not None:
            n = len(columns)
            inverse = sparse_action(exe, n, n, {(j, i): 1 for i, j in enumerate(columns)})
            raw = OperatorAction.compose(raw, inverse)
        if rows is not None:
            n = len(rows)
            forward = sparse_action(exe, n, n, {(i, j): 1 for i, j in enumerate(rows)})
            raw = OperatorAction.compose(forward, raw)
        return raw

    @cache
    def prepare(expr, batch=columns):
        rows, cols = shape(expr)
        if expr.operation == "identity" or (expr.operation == "power" and expr.args[1] == 0):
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
            return lift(inner, expr.source, axes, batch)
        if is_endomorphism(expr):
            local = local_terms(expr.source, (expr,), ())
            if local is not None:
                axes, _, (inner,), _ = local
                return lift(inner, expr.source, axes, batch)

        # Estimate the local products and reads/writes of intermediate arrays
        # per RHS, after separating spectators. One fused sparse multiply also
        # reads CSR indices; compare that with a dense multiply and one-time
        # coordinate preparation. A large local shape may have only a few
        # entries (a transition between two sectors or a record update).
        # compact_read bounds the nonzeros before either storage is chosen.
        if batch > 1 and expr.operation in ("tensor", "sum", "stack_kets", "stack_bras"):
            coordinates = compact_read(expr)
            if coordinates is not None:
                (left_rows, left_cols), (right_rows, right_cols) = map(shape, expr.args)
                if expr.operation == "tensor":
                    intermediate = left_cols * right_rows
                    structured_work = intermediate * (left_rows + right_cols) + 2 * (intermediate + rows)
                else:
                    structured_work = left_rows * left_cols + right_rows * right_cols + 2 * (rows + cols)
                dense_work = rows * cols
                nnz = len(coordinates)
                sparse_work = nnz + (nnz + rows + 1) * 8 / item_bytes + rows + cols
                fused_work = min(dense_work, sparse_work)
                if batch * (structured_work - fused_work) >= fused_work:
                    return coordinate_action(rows, cols, coordinates, allow_dense=dense_work <= sparse_work)

        match expr.operation, expr.args:
            case "tensor", (a, b):
                raw = OperatorAction(prepare(a, batch * shape(b)[0]), prepare(b, batch * shape(a)[1]))
                return canonical_combination(expr, raw)
            case "sum" | "stack_kets" | "stack_bras", (a, b):
                raw = OperatorAction.blocks(prepare(a, batch), prepare(b, batch),
                                            expr.operation != "stack_bras", expr.operation != "stack_kets")
                return canonical_combination(expr, raw)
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
            case "indices", (_, _, positions):
                return sparse_action(exe, rows, cols, {(i, j): 1 for j, i in enumerate(positions)})
        # A scalar or an explicitly exported coordinate rectangle has no
        # larger implicit Hilbert matrix to recover.
        if min(rows, cols) == 1:
            return OperatorAction(lower(expr))
        raise AssertionError(f"unhandled linear expression: {expr.operation}")

    return prepare
