"""Recover bounded sparse coordinates from bound, constant expressions."""

from array import array
from collections import defaultdict
from math import prod

from ..algebra.spaces import factors
from .basis_order import permuted_indices, shape


SPARSE_LIMIT = 350_000


def number_bytes(values):
    data = array("d")
    for value in values:
        z = complex(value)
        data.extend((z.real, z.imag))
    return data.tobytes()


class _TooManyEntries(Exception):
    pass


def _fits(count, limit):
    if count > limit:
        raise _TooManyEntries


def adjoint(entries):
    return {(j, i): z.conjugate() for (i, j), z in entries.items()}


def accumulate(target, source, weight=1):
    for key, value in source.items():
        value = target.get(key, 0) + weight * value
        if value:
            target[key] = value
        else:
            target.pop(key, None)


def multiply(left, right, limit):
    rows = defaultdict(list)
    for (i, j), value in right.items():
        rows[i].append((j, value))
    result = {}
    work = 0
    for (i, k), a in left.items():
        products = rows.get(k, ())
        work += len(products)
        _fits(work, 4 * limit)
        for j, b in products:
            key = i, j
            value = result.get(key, 0) + a * b
            if value:
                result[key] = value
            else:
                result.pop(key, None)
        _fits(len(result), limit)
    return result


def csr_entries(rows, entries):
    """CSR arrays for already analyzed coordinates, with no full matrix."""
    counts, columns, values = [0] * rows, [], []
    for (i, j), value in sorted(entries.items()):
        counts[i] += 1
        columns.append(j)
        values.append(value)
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return offsets, columns, values


def sparse_reader(scalar, limit=SPARSE_LIMIT):
    """Return a per-preparation reader; None means use an operator action.

    Only incoming host coordinates may be scanned. In particular, a value
    computed on an accelerator is never read back to discover zeros.
    """
    saved = {}
    remaining = min(limit, 32_768)

    def entries(expr):
        nonlocal remaining
        value = saved.get(expr)
        if value is not None:
            return value
        value = visit(expr)
        # Cache small reusable leaves, not ambient intermediate matrices.
        cost = max(1, len(value))
        if cost <= remaining and len(saved) < 1024:
            saved[expr] = value
            remaining -= cost
        return value

    def visit(expr):
        op, args = expr.operation, expr.args
        rows, cols = shape(expr)
        match op, args:
            case "zero", _:
                return {}
            case "identity", _:
                _fits(rows, limit)
                return {(i, i): 1 for i in range(rows)}
            case "basis", (_, i):
                return {(i, 0): 1}
            case "include", (_, _, first):
                _fits(cols, limit)
                return {(first + i, i): 1 for i in range(cols)}
            case "reorder", (dims, order):
                _fits(rows, limit)
                return {(i, j): 1 for i, j in enumerate(permuted_indices(dims, order))}
            case "csr", (values, indices, offsets, _):
                _fits(len(values), limit)
                return {(i, indices[k]): values[k] for i in range(rows)
                        for k in range(offsets[i], offsets[i + 1])}
            case "array", (values,):
                _fits(rows * cols, limit)
                data = array("d")
                data.frombytes(values)
                return {(k % rows, k // rows): complex(re, im)
                        for k, (re, im) in enumerate(zip(data[::2], data[1::2], strict=True)) if re or im}
            case "dag", (a,):
                return adjoint(entries(a))
            case "scale", (c, a):
                weight = scalar(c)
                return {key: scaled for key, z in entries(a).items() if (scaled := weight * z)} if weight else {}
            case "add", (a, b):
                # Accumulate a left-associated sum without copying every prefix.
                terms = [b]
                while a.operation == "add":
                    a, b = a.args
                    terms.append(b)
                result = entries(a).copy()
                for term in reversed(terms):
                    accumulate(result, entries(term))
                    _fits(len(result), limit)
                return result
            case "compose", (a, b):
                return multiply(entries(a), entries(b), limit)
            case "sum" | "stack_kets" | "stack_bras", (a, b):
                p, q = shape(a)
                p = 0 if op == "stack_bras" else p
                q = 0 if op == "stack_kets" else q
                left, right = entries(a), entries(b)
                _fits(len(left) + len(right), limit)
                return left | {(p + i, q + j): z for (i, j), z in right.items()}
            case "tensor", (a, b):
                left, right = entries(a), entries(b)
                _fits(len(left) * len(right), limit)
                p, q = shape(b)
                return {(i*p + k, j*q + l): a*b for (i, j), a in left.items() for (k, l), b in right.items()}
            case "lift", (local, axes):
                local_entries = entries(local)
                rest = rows // local.source.dim
                _fits(rest * len(local_entries), limit)
                dims = tuple(leaf.dim for leaf in factors(expr.source))
                spectators = tuple(i for i in range(len(dims)) if i not in axes)
                indices = permuted_indices(dims, axes + spectators)
                return {(indices[i*rest + k], indices[j*rest + k]): z
                        for (i, j), z in local_entries.items() for k in range(rest)}
            case "power", (a, power):
                if power == 0:
                    _fits(rows, limit)
                    return {(i, i): 1 for i in range(rows)}
                base, result = entries(a), None
                while power:
                    if power & 1:
                        result = base if result is None else multiply(result, base, limit)
                    power >>= 1
                    if power:
                        base = multiply(base, base, limit)
                return result
            case _, _ if expr.source is None and expr.target is None:
                value = scalar(expr)
                return {(0, 0): value} if value else {}
        raise _TooManyEntries

    def read(expr):
        try:
            return entries(expr)
        except _TooManyEntries:
            return None

    return read
