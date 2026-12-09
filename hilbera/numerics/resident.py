"""Exact coordinate storage for ordinary numerical linear maps.

The endpoints stay on the Expression.  This small payload only maps stored
Runtime entries to canonical coordinates; absent entries are exactly zero.
Tensor products and sums continue to use the existing expression nodes.
All arithmetic below delegates to the existing Runtime and operator actions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from weakref import ref

from .sparse_coordinates import HOST_COORDINATE_CAPACITY, csr_entries, number_bytes, sparse_reader
from .retention import ByteLRU


_geometry = ByteLRU(16 * 2**20, 256)
_actions = ByteLRU(16 * 2**20, 128)
_NO_ACTION = object()


def _coordinate_plan(function):
    """Share bounded coordinate plans without retaining numerical state arrays."""
    def cached(*args):
        # Resident views reuse the same immutable coordinate tuple. Value
        # hashing that tuple on every normalization/gather made a cache hit
        # O(k), often several times per stage. Retain the arguments in the
        # value so identities cannot be recycled while this entry is live.
        key = function, tuple((tuple, id(arg)) if isinstance(arg, (tuple, frozenset)) else arg for arg in args)
        known = _geometry.get(key)
        if known is not None:
            return known[1]
        result = function(*args)
        # Account conservatively for tuples, integer positions, pair support
        # sets and uploaded indices in one shared pool, rather than several
        # unrelated unbounded proofs of the same zeros.
        entries = sum(len(arg) for arg in args if isinstance(arg, (tuple, frozenset)))
        _geometry.put(key, (args, result), 256 * max(1, entries))
        return result
    return cached


@dataclass(frozen=True, eq=False)
class CoordinateData:
    values: object
    indices: tuple[int, ...]
    rows: int
    cols: int

    def __post_init__(self):
        if (self.values.size != len(self.indices) or self.values.cols != 1 or
                not _valid_indices(self.indices, self.rows, self.cols)):
            raise ValueError("invalid exact coordinate storage")

    @property
    def size(self):
        return self.values.size

    @cached_property
    def support(self):
        return coordinate_support(self.indices, self.rows)

    def view(self, rows, cols):
        if rows * cols != self.rows * self.cols:
            raise ValueError("coordinate view changes the full mathematical shape")
        return self if (rows, cols) == (self.rows, self.cols) else CoordinateData(self.values, self.indices, rows, cols)

    def gather(self, exe, positions, *, rows=None, cols=1):
        positions = tuple(positions)
        if positions == self.indices:
            return self.values.view(len(positions) if rows is None else rows, cols)
        return exe.runtime.gather(self.values, _selection(exe, self.indices, positions),
                                  len(positions) if rows is None else rows, cols)

    def materialize(self, exe):
        return exe.runtime.place([self.values], [_indices(exe, self.indices)], self.rows, self.cols)


@_coordinate_plan
def _indices(exe, positions):
    return exe.runtime.indices(positions)


@_coordinate_plan
def _valid_indices(indices, rows, cols):
    return (not indices or indices[0] >= 0 and indices[-1] < rows * cols) and all(
        a < b for a, b in zip(indices, indices[1:]))


@_coordinate_plan
def coordinate_support(indices, rows):
    return frozenset((i % rows, i // rows) for i in indices)


@_coordinate_plan
def _transpose(indices, rows, cols):
    raw = tuple(i // rows + cols * (i % rows) for i in indices)
    order = tuple(sorted(range(len(raw)), key=raw.__getitem__))
    return tuple(raw[i] for i in order), order


@_coordinate_plan
def _selection(exe, original, requested):
    lookup = {index: i for i, index in enumerate(original)}
    # Runtime's negative gather index already has exact zero semantics.
    return exe.runtime.indices([lookup.get(i, -1) for i in requested])


def dense(data, exe):
    from .factor_states import ProductTerms, materialize_products

    if isinstance(data, ProductTerms):
        return materialize_products(data, exe)
    return data.materialize(exe) if isinstance(data, CoordinateData) else data


def imported(data, owner, exe):
    from .factor_states import ProductTerms, imported_products

    if isinstance(data, ProductTerms):
        return imported_products(data, owner, exe)
    if isinstance(data, CoordinateData):
        if exe.compatible(owner):
            return data
        return CoordinateData(exe.import_array(owner, data.values), data.indices, data.rows, data.cols)
    return exe.import_array(owner, data)


def retained(values, indices, rows, cols, exe):
    """Keep a proved selection, using an ordinary array when it is complete."""
    if indices is None:
        return values.view(rows, cols)
    indices = tuple(indices)
    if len(indices) == rows * cols:
        if indices == tuple(range(rows * cols)):
            return values.view(rows, cols)
        return exe.runtime.place([values], [_indices(exe, indices)], rows, cols)
    if not _valid_indices(indices, rows, cols):
        order = sorted(range(len(indices)), key=indices.__getitem__)
        values = exe.runtime.gather(values, _indices(exe, tuple(order)), len(order), 1)
        indices = tuple(indices[i] for i in order)
    # A coordinate lookup costs one integer per value, even when its proof
    # and Python tuple are shared with a prepared flow. Near-full selections
    # should use the normal array instead of paying more just to omit a zero.
    item_bytes = 8 if exe.fp32 else 16
    if len(indices) * (item_bytes + 8) >= rows * cols * item_bytes:
        return exe.runtime.place([values], [_indices(exe, indices)], rows, cols)
    return CoordinateData(values.view(len(indices), 1), indices, rows, cols)


def scaled(data, coefficient, exe):
    from .factor_states import ProductTerms, scaled_products

    if isinstance(data, ProductTerms):
        return scaled_products(data, coefficient)
    if isinstance(data, CoordinateData):
        return CoordinateData(exe.runtime.linear([data.values], [coefficient]), data.indices, data.rows, data.cols)
    return exe.runtime.linear([data], [coefficient])


def linear(data, coefficients, exe):
    from .factor_states import ProductTerms, linear_products

    if not data:
        raise ValueError("empty linear combination")
    if any(isinstance(a, ProductTerms) for a in data):
        return linear_products(data, coefficients, exe)
    if not any(isinstance(a, CoordinateData) for a in data):
        return exe.runtime.linear(data, coefficients)
    rows, cols = data[0].rows, data[0].cols
    if any((a.rows, a.cols) != (rows, cols) for a in data):
        raise ValueError("incompatible coordinate shapes")
    if not all(isinstance(a, CoordinateData) for a in data):
        return exe.runtime.linear([dense(a, exe) for a in data], coefficients)
    if all(a.indices == data[0].indices for a in data[1:]):
        return CoordinateData(exe.runtime.linear([a.values for a in data], coefficients),
                              data[0].indices, rows, cols)
    positions = tuple(sorted(set().union(*(a.indices for a in data))))
    arrays = [a.gather(exe, positions) for a in data]
    return retained(exe.runtime.linear(arrays, coefficients), positions, rows, cols, exe)


def adjoint(data, exe):
    if not isinstance(data, CoordinateData):
        return exe.runtime.transform(data, True, True)
    positions, order = _transpose(data.indices, data.rows, data.cols)
    values = exe.runtime.gather(data.values, _indices(exe, order), data.size, 1)
    values = exe.runtime.transform(values, False, True)
    return retained(values, positions, data.cols, data.rows, exe)


def inner(left, right, exe):
    if (left.rows, left.cols) != (right.rows, right.cols):
        raise ValueError("inner product requires matching shapes")
    if isinstance(left, CoordinateData):
        other = (right.gather(exe, left.indices) if isinstance(right, CoordinateData) else
                 exe.runtime.gather(right, _indices(exe, left.indices), left.size, 1))
        return exe.runtime.dot(left.values, other)
    if isinstance(right, CoordinateData):
        return inner(right, left, exe).conjugate()
    return exe.runtime.dot(left, right)


def trace_data(data, exe):
    if not isinstance(data, CoordinateData):
        return exe.runtime.trace(data)
    if data.rows != data.cols:
        raise ValueError("trace requires a square matrix")
    indices, ones, count = _trace_plan(exe, data.indices, data.rows)
    if not count:
        return 0j
    values = exe.runtime.gather(data.values, indices, count, 1)
    return exe.runtime.dot(ones, values)


@_coordinate_plan
def _trace_plan(exe, positions, dimension):
    entries = [i for i, position in enumerate(positions) if position % (dimension + 1) == 0]
    return exe.runtime.indices(entries), exe.runtime.full(len(entries), 1, 1), len(entries)


def projector(data, exe):
    if not isinstance(data, CoordinateData):
        return exe.runtime.matmul(data, data, False, True)
    if data.cols != 1:
        raise ValueError("projector requires a column")
    if data.size**2 > HOST_COORDINATE_CAPACITY:
        full = dense(data, exe)
        return exe.runtime.matmul(full, full, False, True)
    positions = tuple(i + data.rows * j for j in data.indices for i in data.indices)
    values = exe.runtime.matmul(data.values, data.values, False, True)
    return retained(values.view(values.size, 1), positions, data.rows, data.rows, exe)


def tensor_data(expr, left, right, exe):
    """Form only present tensor coordinates, with the canonical endpoint order."""
    from ..algebra.spaces import coordinate_at, coordinate_index, factors

    if not isinstance(left, CoordinateData) and not isinstance(right, CoordinateData):
        return None
    size = left.size * right.size
    if size > HOST_COORDINATE_CAPACITY:
        return None
    a, b = expr.args
    left_indices = left.indices if isinstance(left, CoordinateData) else range(left.rows * left.cols)
    right_indices = right.indices if isinstance(right, CoordinateData) else range(right.rows * right.cols)
    left_values = left.values if isinstance(left, CoordinateData) else left.view(left.size, 1)
    right_values = right.values if isinstance(right, CoordinateData) else right.view(right.size, 1)
    row_canonical = factors(a.target) + factors(b.target) == factors(expr.target)
    col_canonical = factors(a.source) + factors(b.source) == factors(expr.source)
    rows, columns = {}, {}

    def index(first, second, target, i, j, canonical, memo):
        key = i, j
        if key not in memo:
            memo[key] = (i * second.dim + j if canonical else
                         coordinate_index(target, coordinate_at(first, i) + coordinate_at(second, j)))
        return memo[key]

    positions = tuple(index(a.target, b.target, expr.target, i % left.rows, j % right.rows, row_canonical, rows)
                      + expr.target.dim * index(a.source, b.source, expr.source, i // left.rows, j // right.rows,
                                                col_canonical, columns)
                      for i in left_indices for j in right_indices)
    values = exe.runtime.kron(left_values, right_values)
    return retained(values, positions, expr.target.dim, expr.source.dim, exe)


def normalized(data, pure, budget, exe):
    if not isinstance(data, CoordinateData):
        return exe.runtime.normalized(data, pure, budget)
    if pure:
        return CoordinateData(exe.runtime.normalized(data.values, True, budget), data.indices, data.rows, data.cols)
    weight = trace_data(data, exe)
    message = "integration lost density normalization or Hermiticity; tighten solver tolerances"
    if not isfinite(weight.real) or not isfinite(weight.imag) or weight.real <= 0 or abs(weight - 1) > budget:
        raise RuntimeError(message)
    positions, order = _transpose(data.indices, data.rows, data.cols)
    if positions == data.indices:
        r = exe.runtime
        dual = r.transform(r.gather(data.values, _indices(exe, order), data.size, 1), False, True)
        if r.max_abs(r.linear([data.values, dual], [1, -1])) > budget:
            raise RuntimeError(message)
        return CoordinateData(r.linear([data.values, dual], [.5 / weight.real, .5 / weight.real]),
                              data.indices, data.rows, data.cols)
    dual = adjoint(data, exe)
    defect = linear((data, dual), (1, -1), exe)
    entries = defect.values if isinstance(defect, CoordinateData) else defect
    if exe.runtime.max_abs(entries) > budget:
        raise RuntimeError(message)
    return linear((data, dual), (0.5 / weight.real, 0.5 / weight.real), exe)


def validate(data, pure, positivity, tolerance, exe):
    if not isinstance(data, CoordinateData):
        exe.runtime.validate(data, pure, positivity, tolerance)
    elif pure:
        exe.runtime.validate(data.values, True, False, tolerance)
    elif positivity:
        # An arbitrary external density still needs the original PSD check.
        # Known positive maps never request this full eigensolve.
        exe.runtime.validate(dense(data, exe), False, True, tolerance)
    else:
        dual = adjoint(data, exe)
        defect = linear((data, dual), (1, -1), exe)
        if exe.runtime.max_abs(defect.values if isinstance(defect, CoordinateData) else defect) > tolerance:
            raise ValueError("density must be Hermitian")
        weight = trace_data(data, exe)
        if not isfinite(abs(weight)) or abs(weight - 1) > tolerance:
            raise ValueError("density must have trace one")


@_coordinate_plan
def _density_blocks(indices, dimension):
    parents = {}

    def root(i):
        parents.setdefault(i, i)
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for position in indices:
        i, j = position % dimension, position // dimension
        parents[root(i)] = root(j)
    groups = defaultdict(list)
    for i in parents:
        groups[root(i)].append(i)
    return tuple(tuple(sorted(block)) for block in groups.values())


def validate_conditioned(data, tolerance, exe, prepared):
    """Reuse conditional PSD checks on exact disconnected Hilbert blocks."""
    if not isinstance(data, CoordinateData):
        prepared.validate_mixed(data, tolerance)
        return
    validate(data, False, False, tolerance, exe)
    for rows in _density_blocks(data.indices, data.rows):
        block = data.gather(exe, tuple(i + data.rows*j for j in rows for i in rows), rows=len(rows), cols=len(rows))
        # A scalar block's diagonal is its only eigenvalue.  Retain the
        # conditional negativity check: even a validated mixed input may
        # contain tolerance-sized defects that a rare branch amplifies.
        if len(rows) == 1:
            minimum = exe.runtime.trace(block).real
        else:
            hermitian = exe.runtime.linear([block, exe.runtime.transform(block, True, True)], [.5, .5])
            minimum = exe.runtime.lowest_eigenvalue(hermitian)
        if not minimum >= -tolerance:
            raise ValueError("conditional density must be positive semidefinite")


def _action_key(kind, data, exe, expressions=(), geometry=()):
    # An action depends on coordinates and immutable mathematical operands,
    # never on the numerical entries of this particular state. Weak model
    # keys release preparation when its expression owners disappear.
    return kind, exe, data.rows, data.cols, id(data.indices), tuple(map(ref, expressions)), geometry


def _known_action(key):
    known = _actions.get(key)
    return None if known is None else known[1]


def _store_action(key, plan, data, exe, expressions=(), entries=0):
    from ..algebra.expression import expression_has_callback

    if any(expression_has_callback(expr) for expr in expressions):
        return plan
    output_size = 0 if plan is _NO_ACTION else len(plan[0])
    # The source/output index tuples and possible validation/support plans
    # have Python overhead; the uploaded CSR adds ordinary Runtime payload.
    cost = 256 * max(1, len(data.indices) + output_size)
    cost += entries * ((8 if exe.fp32 else 16) + 8) + 8 * (output_size + 1)
    _actions.put(key, (data.indices, plan), cost, owners=expressions)
    return plan


def _run_action(data, plan, exe):
    positions, rows, cols, action = plan
    values = (exe.runtime.full(len(positions), 1, 0) if action is None else
              exe.runtime.spmm(action, data.values))
    return retained(values, positions, rows, cols, exe)


def _apply_entries(data, entries, out_rows, out_cols, exe, *, positions=None, key=None, expressions=()):
    """Prepare once, then apply the existing SpMM to each new state payload."""
    output = tuple(sorted({i for i, _ in entries})) if positions is None else positions
    action = None
    if entries:
        lookup = {i: j for j, i in enumerate(output)}
        mapped = {(lookup[i], j): z for (i, j), z in entries.items()}
        action = exe.runtime.sparse(len(output), data.size, *csr_entries(len(output), mapped))
    plan = output, out_rows, out_cols, action
    if key is not None:
        _store_action(key, plan, data, exe, expressions, len(entries))
    return _run_action(data, plan, exe)


def apply_left(expr, data, exe):
    """A complete Hilbert action on compact columns, or a declared fallback."""
    from .lowering import lowerer
    from .support import compose_support, support

    lower = lowerer(exe)
    if not isinstance(data, CoordinateData):
        return lower.apply(expr, data)
    if expr.operation == "identity":
        return data
    expressions = (expr,)
    key = _action_key("left", data, exe, expressions)
    known = _known_action(key)
    if known is not None:
        return lower.apply(expr, dense(data, exe)) if known is _NO_ACTION else _run_action(data, known, exe)
    proved = compose_support(support(expr), data.support, expr.target.dim, expr.source.dim, data.cols)
    if proved is None:
        _store_action(key, _NO_ACTION, data, exe, expressions)
        return lower.apply(expr, dense(data, exe))
    coordinates = sparse_reader(lower.scalar)(expr)
    if coordinates is None:
        _store_action(key, _NO_ACTION, data, exe, expressions)
        return lower.apply(expr, dense(data, exe))
    by_column = defaultdict(list)
    for (i, j), z in coordinates.items():
        by_column[j].append((i, z))
    entries = {}
    for k, position in enumerate(data.indices):
        row, col = position % data.rows, position // data.rows
        for i, z in by_column.get(row, ()):
            entries[i + expr.target.dim * col, k] = z
        if len(entries) > 4 * HOST_COORDINATE_CAPACITY:
            _store_action(key, _NO_ACTION, data, exe, expressions)
            return lower.apply(expr, dense(data, exe))
    positions = tuple(sorted(i + expr.target.dim*j for i, j in proved))
    return _apply_entries(data, entries, expr.target.dim, data.cols, exe, positions=positions,
                          key=key, expressions=expressions)


def kraus_data(expressions, data, exe):
    """Apply full coherent Kraus amplitudes to a compact operator.

    The boolean output support is carried by the coordinate map itself.  No
    cancellation or rounded entry is used to remove a stored coordinate.
    Returns None when bounded preparation should use the ordinary action.
    """
    from .lowering import lowerer
    from .support import kraus_support

    if not isinstance(data, CoordinateData):
        return None
    expressions = tuple(expressions)
    key = _action_key("kraus", data, exe, expressions)
    known = _known_action(key)
    if known is not None:
        return None if known is _NO_ACTION else _run_action(data, known, exe)
    proved = kraus_support(expressions, data.support)
    if proved is None:
        _store_action(key, _NO_ACTION, data, exe, expressions)
        return None
    read = sparse_reader(lowerer(exe).scalar)
    entries = defaultdict(complex)
    target = expressions[0].target.dim
    for expr in expressions:
        coords = read(expr)
        if coords is None:
            _store_action(key, _NO_ACTION, data, exe, expressions)
            return None
        by_column = defaultdict(list)
        for (i, j), z in coords.items():
            by_column[j].append((i, z))
        for k, position in enumerate(data.indices):
            row, col = position % data.rows, position // data.rows
            left, right = by_column.get(row, ()), by_column.get(col, ())
            if len(left) * len(right) + len(entries) > 4 * HOST_COORDINATE_CAPACITY:
                _store_action(key, _NO_ACTION, data, exe, expressions)
                return None
            for i, a in left:
                for j, b in right:
                    entries[i + target * j, k] += a * b.conjugate()
    positions = tuple(sorted(i + target*j for i, j in proved))
    return _apply_entries(data, entries, target, target, exe, positions=positions, key=key, expressions=expressions)


def traced_data(data, space, kept, discarded, exe, *, pure=False):
    from ..algebra.spaces import coordinate_at, coordinate_index

    if not isinstance(data, CoordinateData):
        return None
    if pure:
        data = projector(data, exe)
        if not isinstance(data, CoordinateData):
            return None
    key = _action_key("trace", data, exe, geometry=(space, kept, discarded))
    known = _known_action(key)
    if known is not None:
        return _run_action(data, known, exe)
    cache = {}

    def split(index):
        if index not in cache:
            labels = coordinate_at(space, index)
            from ..algebra.spaces import identities
            keep_ids = identities(kept)
            keep = tuple(label for label in labels if label[0] in keep_ids)
            discard = tuple(label for label in labels if label[0] not in keep_ids)
            cache[index] = coordinate_index(kept, keep), coordinate_index(discarded, discard)
        return cache[index]

    entries = {}
    for k, position in enumerate(data.indices):
        i, a = split(position % data.rows)
        j, b = split(position // data.rows)
        if a == b:
            entries[i + kept.dim * j, k] = 1
    return _apply_entries(data, entries, kept.dim, kept.dim, exe, key=key)


def resident_data(expr, exe):
    """Evaluate familiar expressions while retaining exact coordinate leaves."""
    from .lowering import lowerer

    return lowerer(exe).resident(expr)


def _evaluate_resident(expr, exe):
    from ..algebra.placement import resolve_ambient
    from .basis_order import shape
    from .lowering import lowerer
    from .support import support

    expr = resolve_ambient(expr)
    lower, r = lowerer(exe), exe.runtime
    op, args = expr.operation, expr.args
    if op == "buffer":
        return imported(args[1], args[0], exe)
    if op == "scale":
        return scaled(resident_data(args[1], exe), lower.scalar(args[0]), exe)
    if op == "dag":
        return adjoint(resident_data(args[0], exe), exe)
    if op == "add":
        return linear([resident_data(a, exe) for a in args], [1, 1], exe)
    if op == "compose":
        left, right = args
        if right.operation == "dag" and right.args[0] is left and left.source.dim == 1:
            return projector(resident_data(left, exe), exe)
        if left.source.dim == right.target.dim == 1:
            a, b = resident_data(left, exe), resident_data(right, exe)
            if isinstance(a, CoordinateData) and isinstance(b, CoordinateData) and a.size * b.size <= HOST_COORDINATE_CAPACITY:
                values = r.matmul(a.values, b.values.view(1, b.size))
                positions = tuple(i + a.rows*j for j in b.indices for i in a.indices)
                return retained(values.view(values.size, 1), positions, a.rows, b.cols, exe)
        return apply_left(left, resident_data(right, exe), exe)
    if op == "tensor":
        value = tensor_data(expr, resident_data(args[0], exe), resident_data(args[1], exe), exe)
        if value is not None:
            return value
    rows, cols = shape(expr)
    proved = support(expr)
    if proved is not None and len(proved) < rows * cols:
        entries = sparse_reader(lower.scalar)(expr)
        if entries is not None:
            # Keep the proved coordinates even when their evaluated amplitudes
            # cancel. Rounded zeros never become a new structural certificate.
            positions = tuple(sorted(i + rows * j for i, j in proved))
            values = r.upload(len(positions), 1, number_bytes(entries.get((p % rows, p // rows), 0) for p in positions))
            return retained(values, positions, rows, cols, exe)
    return lower._evaluate(expr)
