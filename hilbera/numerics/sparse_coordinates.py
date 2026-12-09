"""Recover bounded sparse coordinates from bound, constant expressions."""

from array import array
from collections import defaultdict
from struct import iter_unpack

from ..algebra.spaces import UNIT, factors
from .basis_order import combination_permutations, invert_indices, permuted_indices, shape


# Host-only estimates for symbolic coordinate recovery. Forward tuples,
# integer coordinates, complex values and the dictionary consume substantially
# more than uploaded CSR. Bound temporary work in units of products separately.
HOST_COORDINATE_BYTES = 256
HOST_COORDINATE_CAPACITY = (128 * 2**20) // HOST_COORDINATE_BYTES
_MAX_PRODUCT_WORK = 2**21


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
        _fits(work, _MAX_PRODUCT_WORK)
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
    offsets = [0] * (rows + 1)
    for i, _ in entries:
        offsets[i + 1] += 1
    for i in range(rows):
        offsets[i + 1] += offsets[i]
    cursor = offsets[:-1]
    columns = [0] * len(entries)
    values = [0j] * len(entries)
    # Both Runtime implementations accept unsorted rows. Input dictionaries
    # already have unique coordinates; column-wise assembly yields sorted rows.
    for (i, j), value in entries.items():
        k = cursor[i]
        columns[k], values[k] = j, value
        cursor[i] += 1
    return offsets, columns, values


def sparse_reader(scalar, limit=HOST_COORDINATE_CAPACITY, *, number=None):
    """Return a per-preparation reader; None means use an operator action.

    Only incoming host coordinates may be scanned. In particular, a value
    computed on an accelerator is never read back to discover zeros.
    """
    number = (lambda value: value) if number is None else number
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

    def canonical_combination(expr, raw):
        rows, columns = combination_permutations(expr)
        if rows is None and columns is None:
            return raw
        rows = None if rows is None else invert_indices(rows)
        columns = None if columns is None else invert_indices(columns)
        return {(i if rows is None else rows[i], j if columns is None else columns[j]): z
                for (i, j), z in raw.items()}

    def visit(expr):
        op, args = expr.operation, expr.args
        rows, cols = shape(expr)
        match op, args:
            case "zero", _:
                return {}
            case "identity", _:
                _fits(rows, limit)
                return {(i, i): number(1) for i in range(rows)}
            case "basis", (_, i):
                return {(i, 0): number(1)}
            case "include", (_, _, first):
                _fits(cols, limit)
                return {(first + i, i): number(1) for i in range(cols)}
            case "indices", (_, _, positions):
                _fits(cols, limit)
                return {(i, j): number(1) for j, i in enumerate(positions)}
            case "csr", (values, indices, offsets, _):
                _fits(len(values), limit)
                return {(i, indices[k]): number(values[k]) for i in range(rows)
                        for k in range(offsets[i], offsets[i + 1])}
            case "array", (values,):
                # The immutable source already exists. Limit scan traffic
                # separately and charge dictionary storage for nonzeros only.
                _fits(len(values), 128 * 2**20)
                result = {}
                for k, (re, im) in enumerate(iter_unpack("=dd", values)):
                    if re or im:
                        result[k % rows, k // rows] = number(complex(re, im))
                        _fits(len(result), limit)
                return result
            case "dag", (a,):
                return adjoint(entries(a))
            case "scale", (c, a):
                weight = number(scalar(c))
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
                return canonical_combination(expr, left | {(p + i, q + j): z for (i, j), z in right.items()})
            case "tensor", (a, b):
                left, right = entries(a), entries(b)
                _fits(len(left) * len(right), limit)
                p, q = shape(b)
                return canonical_combination(expr, {(i*p + k, j*q + l): a*b for (i, j), a in left.items() for (k, l), b in right.items()})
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
                    return {(i, i): number(1) for i in range(rows)}
                base, result = entries(a), None
                while power:
                    if power & 1:
                        result = base if result is None else multiply(result, base, limit)
                    power >>= 1
                    if power:
                        base = multiply(base, base, limit)
                return result
            case _, _ if expr.source is UNIT and expr.target is UNIT:
                value = number(scalar(expr))
                return {(0, 0): value} if value else {}
        raise _TooManyEntries

    def read(expr):
        try:
            return entries(expr)
        except _TooManyEntries:
            return None

    return read
