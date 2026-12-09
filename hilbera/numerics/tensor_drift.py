"""Certify a constant no-jump generator on independent tensor factors."""

from collections import defaultdict
from functools import cache
from itertools import combinations, product
from math import isfinite, prod

from ..algebra.expression import UnsupportedScalarExpression, expression_timed, scalar_program
from ..algebra.placement import tensor_lift
from ..algebra.spaces import factors, tensor_product
from .exact_coefficients import exact
from .sparse_coordinates import HOST_COORDINATE_CAPACITY, _TooManyEntries, accumulate, adjoint, multiply, sparse_reader
from .tensor_support import local_terms, support_components


class _Unproven(Exception):
    pass


def _coordinates(index, dims):
    digits = []
    for dim in reversed(dims):
        index, digit = divmod(index, dim)
        digits.append(digit)
    return tuple(reversed(digits))


def _disjoint_outputs(left, right, outputs, dims):
    # Outside the common axes, the opposite term acts as identity.
    shared = tuple(axis for axis in left if axis in right)
    if not shared:
        return False

    def projected(axes):
        shape = tuple(dims[axis] for axis in axes)
        indices = tuple(axes.index(axis) for axis in shared)
        rows = (_coordinates(index, shape) for index in outputs[axes])
        return {tuple(row[i] for i in indices) for row in rows}

    return projected(left).isdisjoint(projected(right))


def _diagonal_selector(axes, entries, dims):
    """Prove entries = one unchanged local matrix times a diagonal 0/1 mask."""
    shape = tuple(dims[axis] for axis in axes)
    coords = {i: _coordinates(i, shape) for i in {i for pair in entries for i in pair}}
    for k, axis in enumerate(axes):
        blocks = defaultdict(dict)
        for (i, j), value in entries.items():
            row, col = coords[i], coords[j]
            spectator = row[:k] + row[k + 1:]
            if spectator != col[:k] + col[k + 1:]:
                break
            blocks[spectator][row[k], col[k]] = value
        else:
            block = next(iter(blocks.values()))
            if all(other == block for other in blocks.values()):
                return axis, block, axes[:k] + axes[k + 1:], frozenset(blocks)
    raise _Unproven


def _uniform_count(masks, dims):
    """Count selector coverage on the union of their spectator axes."""
    axes = tuple(sorted({axis for support, _ in masks for axis in support}))
    # Each selector trial is a host membership test; no matrix is allocated.
    if prod(dims[axis] for axis in axes) * len(masks) > 2**20:
        raise _Unproven
    tests = [(tuple(axes.index(axis) for axis in support), mask) for support, mask in masks]
    counts = (sum(tuple(row[i] for i in positions) in mask for positions, mask in tests)
              for row in product(*(range(dims[axis]) for axis in axes)))
    count = next(counts)
    if any(other != count for other in counts):
        raise _Unproven
    return count


def _finite(value):
    return isfinite(value.real) and isfinite(value.imag)


def factorized_drift(space, groups, scalar):
    """Return ordered (axes, sparse local G) pairs for G = -i H - sum(L^dag L)/2.

    Groups are placed (scalar expression, operator expression) pairs, one
    group for H then one per collapse channel. None means not proven.
    Each returned axes tuple is a disjoint factor in canonical axis order.
    Omitted axes are spectators; an empty tuple denotes zero drift.
    """
    leaves = factors(space)
    if len(leaves) < 2 or not groups:
        return None
    all_axes = tuple(range(len(leaves)))
    timed = {}

    @cache
    def constant(expr):
        if expression_timed(expr, memo=timed):
            raise _Unproven
        # Do not resolve coordinate-derived scalars by accessing a runtime.
        scalar_program(expr)
        value = exact.constant(expr)
        if not _finite(value):
            raise _Unproven
        return value

    @cache
    def local(expr):
        if expr.source != space or expr.target != space or expression_timed(expr, memo=timed):
            raise _Unproven
        resolved = local_terms(space, (expr,), ())
        if resolved is None:
            # A full-support collapse can still have a local contribution to L^dagger L.
            return all_axes, expr
        axes, _, (term,), _ = resolved
        return axes, term

    h, *channels = groups
    h_terms = []
    try:
        for coefficient, expr in h:
            weight = constant(coefficient)
            if weight and expr.operation != "zero":
                h_terms.append((weight, *local(expr)))
    except (_Unproven, UnsupportedScalarExpression):
        return None

    # The canonical space may split one interacting subsystem into several
    # tensor axes. Reunite overlapping Hamiltonian supports for this proof;
    # the channel loss checks below still decide whether those factors suffice.
    components = sorted(support_components(
        [(axis,) for axis in all_axes] + [axes for _, axes, _ in h_terms]
    ))
    if len(components) < 2:
        return None
    component_of = {axis: i for i, axes in enumerate(components) for axis in axes}
    dims = tuple(prod(leaves[axis].dim for axis in axes) for axes in components)
    read = sparse_reader(constant, HOST_COORDINATE_CAPACITY // 4, number=exact)

    @cache
    def grouped(axes, term):
        support = tuple(sorted({component_of[axis] for axis in axes}))
        ordered = tuple(axis for group in support for axis in components[group])
        canonical = tuple(sorted(ordered))
        if axes != canonical:
            active = tensor_product(*(leaves[axis] for axis in canonical))
            term = tensor_lift(term, active, tuple(canonical.index(axis) for axis in axes))
        entries = read(term)
        if entries is None or not all(map(_finite, entries.values())):
            raise _Unproven
        if entries and ordered != canonical:
            shape = tuple(leaves[axis].dim for axis in canonical)
            order = tuple(canonical.index(axis) for axis in ordered)
            indices = {}
            for old in {index for ij in entries for index in ij}:
                digits = _coordinates(old, shape)
                new = 0
                for i in order:
                    new = new * shape[i] + digits[i]
                indices[old] = new
            entries = {(indices[i], indices[j]): z for (i, j), z in entries.items()}
        return support, entries

    drifts = defaultdict(dict)
    selectors = defaultdict(list)
    try:
        for weight, axes, term in h_terms:
            support, entries = grouped(axes, term)
            if entries:
                (i,) = support
                accumulate(drifts[i], entries, -1j * weight)

        for channel in channels:
            operators, outputs = defaultdict(dict), defaultdict(set)
            for coefficient, expr in channel:
                weight = constant(coefficient)
                if weight and expr.operation != "zero":
                    axes, entries = grouped(*local(expr))
                    if entries:
                        accumulate(operators[axes], entries, weight)
                        # Keep term-wise supports: cancellation is not a cross-term proof.
                        outputs[axes].update(i for (i, _), value in entries.items() if value)
            if any(not _disjoint_outputs(a, b, outputs, dims) for a, b in combinations(operators, 2)):
                return None
            for axes, entries in operators.items():
                loss = multiply(adjoint(entries), entries, HOST_COORDINATE_CAPACITY)
                if not loss:
                    continue
                if len(axes) == 1:
                    accumulate(drifts[axes[0]], loss, -0.5)
                else:
                    axis, block, spectators, selected = _diagonal_selector(axes, loss, dims)
                    selectors[axis, frozenset(block.items())].append((spectators, selected))

        # Group equal loss blocks across channels; no L amplitudes are merged
        # across channels. Keep only selectors with constant total coverage.
        for (axis, entries), masks in selectors.items():
            accumulate(drifts[axis], dict(entries), -0.5 * _uniform_count(masks, dims))
    except (_Unproven, _TooManyEntries, UnsupportedScalarExpression):
        return None

    if not all(_finite(value) for entries in drifts.values() for value in entries.values()):
        return None
    return tuple((components[i], {key: complex(value) for key, value in entries.items()})
                 for i, entries in sorted(drifts.items()) if entries)


def factorized_modes(space, values, coherent=()):
    """Prove a common tensor partition of every Fourier drift coefficient.

    Each original amplitude retains *all* pairs of modes before combining
    equal difference frequencies. The same sparse/Fourier readers perform
    exact coefficient arithmetic from the declared leaves. This also detects
    cancellation between collective channels without sampling time.

    The proof compares actual declared sparse coefficients, including every
    spectator slice. It never infers separability from reduced states or a
    numerical tolerance. Failure simply retains the general joint flow.
    """
    leaves = factors(space)
    if len(leaves) < 2 or values is None:
        return None
    dims = tuple(leaf.dim for leaf in leaves)
    dimension = space.dim
    capacity = HOST_COORDINATE_CAPACITY // 4
    if not values:
        return ()
    stored = 0
    supports = [(axis,) for axis in range(len(leaves))]
    for expression in coherent:
        local = local_terms(space, (expression,), ())
        if local is not None:
            supports.append(local[0])
    coordinates = {}

    def digits(index):
        if index not in coordinates:
            coordinates[index] = _coordinates(index, dims)
        return coordinates[index]

    for frequency, entries in values.items():
        stored += len(entries)
        if stored + dimension * len(leaves) > capacity:
            return None
        if not entries:
            continue
        for row, col in entries:
            if row != col:
                supports.append(tuple(i for i, (a, b) in enumerate(zip(digits(row), digits(col))) if a != b))
    components = tuple(sorted(support_components(supports)))
    if len(components) < 2:
        return None
    owner = {axis: k for k, axes in enumerate(components) for axis in axes}
    sizes = tuple(prod(dims[axis] for axis in axes) for axes in components)
    strides = tuple(prod(dims[axis+1:]) for axis in range(len(dims)))

    def local_index(row, axes):
        value = 0
        for axis in axes:
            value = value * dims[axis] + row[axis]
        return value

    def ambient(index, axes):
        row = _coordinates(index, tuple(dims[axis] for axis in axes))
        return sum(value * strides[axis] for value, axis in zip(row, axes))

    result = [dict() for _ in components]
    for frequency, entries in values.items():
        local = [dict() for _ in components]
        counts = [defaultdict(int) for _ in components]
        for (row, col), value in entries.items():
            if row == col:
                continue
            a, b = digits(row), digits(col)
            changed = [axis for axis in range(len(dims)) if a[axis] != b[axis]]
            group = owner[changed[0]]
            if any(owner[axis] != group for axis in changed):
                return None
            axes = components[group]
            key = local_index(a, axes), local_index(b, axes)
            if key in local[group] and local[group][key] != value:
                return None
            local[group][key] = value
            counts[group][key] += 1
        if any(count != dimension // sizes[k] for k, group in enumerate(counts) for count in group.values()):
            return None
        base = entries.get((0, 0), 0j)
        diagonals = []
        for k, (axes, size) in enumerate(zip(components, sizes)):
            diagonal = []
            for index in range(size):
                position = ambient(index, axes)
                value = entries.get((position, position), 0j) - base
                if k == 0:
                    value += base
                diagonal.append(value)
                if value:
                    local[k][index, index] = value
            diagonals.append(diagonal)
        for row in range(dimension):
            digit = digits(row)
            total = sum(diagonals[k][local_index(digit, axes)] for k, axes in enumerate(components))
            if total != entries.get((row, row), 0j):
                return None
        for group, entries_local in enumerate(local):
            if entries_local:
                result[group][frequency] = entries_local
    return tuple((axes, {w: {key: complex(value) for key, value in entries.items()}
                         for w, entries in group.items()})
                 for axes, group in zip(components, result) if group)
