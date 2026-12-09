"""Conservative coordinate support, proved without evaluating resident values.

``None`` denotes the full coordinate rectangle (including unknown support).
An explicit set is an upper bound, not a claim that every entry is nonzero.
Boolean products deliberately keep cancelling and arbitrarily small terms.
The proofs describe one input; invariance under a generator is a separate step.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from struct import iter_unpack
from threading import RLock
from weakref import WeakKeyDictionary

from ..algebra.placement import resolve_ambient
from ..algebra.spaces import UNIT, coordinate_at, coordinate_index, factors, identities, sectors
from .basis_order import shape
from .sparse_coordinates import HOST_COORDINATE_BYTES, HOST_COORDINATE_CAPACITY


_UNKNOWN = object()
_cached = WeakKeyDictionary()
_cache_lock = RLock()
_cache_entries = 0
_CACHE_CAPACITY = 16 * 2**20 // HOST_COORDINATE_BYTES
_EMPTY = frozenset()


def _remember(expr, result):
    global _cache_entries
    cost = max(1, 0 if result is None else len(result))
    if cost > _CACHE_CAPACITY:
        return
    with _cache_lock:
        # Weak keys do not keep resident arrays alive. Dead entries can leave
        # the estimate high, causing an early clear, never unbounded retention.
        if _cache_entries + cost > _CACHE_CAPACITY or len(_cached) >= 512:
            _cached.clear()
            _cache_entries = 0
        _cached[expr] = result
        _cache_entries += cost


def union_support(left, right):
    """Support of a sum, without using numerical cancellation."""
    if left is None or right is None:
        return None
    result = left | right
    return result if len(result) <= HOST_COORDINATE_CAPACITY else None


def _rectangle(rows, columns, limit):
    if len(rows) * len(columns) > limit:
        return None
    return frozenset((i, j) for i in rows for j in columns)


def compose_support(left, right, rows, middle, columns, *, limit=HOST_COORDINATE_CAPACITY):
    """Boolean relational composition for matrices of known endpoint dimensions."""
    if left == _EMPTY or right == _EMPTY:
        return _EMPTY
    if left is None and right is None:
        return None
    if left is None:
        active_columns = {j for _, j in right}
        return None if len(active_columns) == columns else _rectangle(range(rows), active_columns, limit)
    if right is None:
        active_rows = {i for i, _ in left}
        return None if len(active_rows) == rows else _rectangle(active_rows, range(columns), limit)
    by_row = defaultdict(list)
    for k, j in right:
        by_row[k].append(j)
    result, work = set(), 0
    for i, k in left:
        matches = by_row.get(k, ())
        work += len(matches)
        # Use the existing host coordinate budget for both storage and work;
        # a proof that is more expensive than this safely loses precision.
        if work > 4 * limit:
            return None
        result.update((i, j) for j in matches)
        if len(result) == rows * columns or len(result) > limit:
            return None
    return frozenset(result)


def _adjoint(coordinates):
    return None if coordinates is None else frozenset((j, i) for i, j in coordinates)


def _canonical(expr, coordinates):
    """Convert only present indices, without enumerating a large joint basis."""
    if not coordinates:
        return coordinates
    left, right = expr.args
    tensor = expr.operation == "tensor"

    def indexer(first, second, target):
        if target is UNIT:
            return lambda i: i
        parts = factors if tensor else sectors
        if parts(first) + parts(second) == parts(target):
            return lambda i: i

        @cache
        def convert(index):
            if tensor:
                a, b = divmod(index, second.dim)
                labels = coordinate_at(first, a) + coordinate_at(second, b)
            elif index < first.dim:
                labels = coordinate_at(first, index)
            else:
                labels = coordinate_at(second, index - first.dim)
            return coordinate_index(target, labels)

        return convert

    row = indexer(left.target, right.target, expr.target)
    col = indexer(left.source, right.source, expr.source)
    return frozenset((row(i), col(j)) for i, j in coordinates)


def support(expr, *, limit=HOST_COORDINATE_CAPACITY):
    """Prove an upper bound on a linear expression's nonzero coordinates.

    No coefficients are sampled and no backend array is inspected. Literal
    host coordinates may supply exact zeros; products and sums use boolean
    relations, so floating point cancellation or underflow cannot erase a
    possible coupling. Excessive analysis returns the full rectangle.
    """
    expr = resolve_ambient(expr)
    default_budget = limit == HOST_COORDINATE_CAPACITY
    # Most repeated stages see either a resident proof or an already analyzed
    # immutable root. Avoid constructing another recursive reader for a hit.
    if expr.operation == "buffer":
        coordinates = expr.args[4]
        return None if coordinates is None or len(coordinates) > limit else coordinates
    if default_budget:
        with _cache_lock:
            known = _cached.get(expr, _UNKNOWN)
        if known is not _UNKNOWN:
            return known

    @cache
    def read(node):
        if default_budget:
            with _cache_lock:
                known = _cached.get(node, _UNKNOWN)
            if known is not _UNKNOWN:
                return known
        result = visit(node)
        if result is not None:
            rows, columns = shape(node)
            if len(result) == rows * columns or len(result) > limit:
                result = None
        if default_budget:
            _remember(node, result)
        return result

    def full(coordinates, rows, columns):
        return _rectangle(range(rows), range(columns), limit) if coordinates is None else coordinates

    def visit(node):
        rows, columns = shape(node)
        match node.operation, node.args:
            case "buffer", (_, _, _, _, coordinates):
                return coordinates
            case "zero", _:
                return _EMPTY
            case "scalar", (value,):
                return _EMPTY if value == 0 else frozenset(((0, 0),))
            case "basis", (_, index):
                return frozenset(((index, 0),))
            case "identity", _:
                return None if rows > limit else frozenset((i, i) for i in range(rows))
            case "include", (_, _, first):
                return None if columns > limit else frozenset((first + i, i) for i in range(columns))
            case "indices", (_, _, positions):
                return None if columns > limit else frozenset((i, j) for j, i in enumerate(positions))
            case "csr", (values, indices, offsets, _):
                if len(values) > limit:
                    return None
                return frozenset((i, indices[k]) for i in range(rows)
                                 for k in range(offsets[i], offsets[i + 1]) if values[k] != 0)
            case "array", (values,):
                # Scan only immutable declared host data, within the same
                # memory budget as a coordinate proof. Never scan a buffer.
                if len(values) > 16 * limit:
                    return None
                return frozenset((k % rows, k // rows)
                                 for k, (real, imag) in enumerate(iter_unpack("=dd", values)) if real or imag)
            case "dag", (operand,):
                return _adjoint(read(operand))
            case "scale", (coefficient, operand):
                return _EMPTY if read(coefficient) == _EMPTY else read(operand)
            case "add", (left, right):
                # Long Dirac sums are usually left-associated. Accumulate the
                # union once rather than retaining every growing prefix.
                pending, result = [left, right], set()
                while pending:
                    term = pending.pop()
                    if term.operation == "add":
                        pending.extend(term.args)
                        continue
                    coordinates = read(term)
                    if coordinates is None:
                        return None
                    result.update(coordinates)
                    if len(result) > limit:
                        return None
                return frozenset(result)
            case "compose", (left, right):
                return compose_support(read(left), read(right), rows, left.source.dim, columns, limit=limit)
            case "power", (operand, exponent):
                if exponent == 0:
                    return None if rows > limit else frozenset((i, i) for i in range(rows))
                base, result = read(operand), None
                while exponent:
                    if exponent & 1:
                        result = base if result is None else compose_support(result, base, rows, rows, rows, limit=limit)
                        if result is None:
                            return None
                    exponent >>= 1
                    if exponent:
                        base = compose_support(base, base, rows, rows, rows, limit=limit)
                return result
            case "tensor", (left, right):
                a, b = read(left), read(right)
                if a == _EMPTY or b == _EMPTY:
                    return _EMPTY
                count_a = left.target.dim * left.source.dim if a is None else len(a)
                count_b = right.target.dim * right.source.dim if b is None else len(b)
                if count_a * count_b == rows * columns or count_a * count_b > limit:
                    return None
                a, b = full(a, *shape(left)), full(b, *shape(right))
                p, q = shape(right)
                return _canonical(node, frozenset((i * p + k, j * q + l) for i, j in a for k, l in b))
            case ("sum" | "stack_kets" | "stack_bras") as operation, (left, right):
                a, b = read(left), read(right)
                count_a = left.target.dim * left.source.dim if a is None else len(a)
                count_b = right.target.dim * right.source.dim if b is None else len(b)
                if count_a + count_b == rows * columns or count_a + count_b > limit:
                    return None
                a, b = full(a, *shape(left)), full(b, *shape(right))
                p = 0 if operation == "stack_bras" else left.target.dim
                q = 0 if operation == "stack_kets" else left.source.dim
                return _canonical(node, a | frozenset((p + i, q + j) for i, j in b))
            case "lift", (operand, axes):
                local = read(operand)
                if local == _EMPTY:
                    return _EMPTY
                rest = rows // operand.source.dim
                count = operand.source.dim**2 if local is None else len(local)
                if count * rest > limit:
                    return None
                local = full(local, *shape(operand))
                dimensions = tuple(part.dim for part in factors(node.source))
                spectators = tuple(i for i in range(len(dimensions)) if i not in axes)

                @cache
                def index(active, spectator):
                    digits = [0] * len(dimensions)
                    for axis in reversed(axes):
                        active, digits[axis] = divmod(active, dimensions[axis])
                    for axis in reversed(spectators):
                        spectator, digits[axis] = divmod(spectator, dimensions[axis])
                    result = 0
                    for dimension, digit in zip(dimensions, digits):
                        result = result * dimension + digit
                    return result

                return frozenset((index(i, k), index(j, k)) for i, j in local for k in range(rest))
            case ("mul" | "div"), (left, right) if node.source is UNIT and node.target is UNIT:
                return _EMPTY if read(left) == _EMPTY or (node.operation == "mul" and read(right) == _EMPTY) else None
            case ("neg" | "conj"), (operand,) if node.source is UNIT and node.target is UNIT:
                return read(operand)
        # Opaque callbacks, arbitrary scalar programs and unproved resident
        # values can be nonzero everywhere in their declared endpoints.
        return None

    return read(expr)


def projector_support(coordinates, dimension):
    """Support of |psi><psi|, without assuming positivity for other inputs."""
    if coordinates is None:
        return None
    rows = {i for i, _ in coordinates}
    if len(rows) == dimension:
        return None
    return _rectangle(rows, rows, HOST_COORDINATE_CAPACITY)


def ket_support(expr, coordinates):
    """Support after an already placed Hilbert map acts on a ket."""
    return compose_support(support(expr), coordinates, expr.target.dim, expr.source.dim, 1)


def kraus_support(expressions, coordinates):
    """Support of sum K X K†; each K remains one coherent amplitude."""
    result = _EMPTY
    for expr in expressions:
        relation = support(expr)
        rows, columns = shape(expr)
        left = compose_support(relation, coordinates, rows, columns, columns)
        branch = compose_support(left, _adjoint(relation), rows, columns, rows)
        result = union_support(result, branch)
        if result is None or len(result) == rows**2:
            return None
    return result


def traced_support(expr, kept, discarded, *, pure=False):
    """Retain only equal discarded indices, including configuration coherence."""
    coordinates = support(expr)
    if pure:
        coordinates = projector_support(coordinates, expr.target.dim)
    if coordinates is None:
        return None
    kept_ids, discarded_ids = identities(kept), identities(discarded)

    @cache
    def split(index):
        labels = coordinate_at(expr.target, index)
        return (coordinate_index(kept, (pair for pair in labels if pair[0] in kept_ids)),
                coordinate_index(discarded, (pair for pair in labels if pair[0] in discarded_ids)))

    result = set()
    for row, col in coordinates:
        i, s = split(row)
        j, t = split(col)
        if s == t:
            result.add((i, j))
    return frozenset(result)
