"""Certify a constant no-jump generator on independent tensor axes."""

from collections import defaultdict
from functools import cache
from itertools import combinations, product
from math import isfinite, prod

from ..algebra.expression import UnsupportedScalarExpression, expression_timed, scalar_program
from ..algebra.placement import local_terms
from ..algebra.spaces import factors
from .sparse_coordinates import HOST_COORDINATE_CAPACITY, _TooManyEntries, accumulate, adjoint, multiply, sparse_reader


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


def factorized_drift(space, groups, scalar) -> tuple[tuple[int, dict[tuple[int, int], complex]], ...] | None:
    """Return ordered (axis, sparse G_axis) pairs for G = -i H - sum(L^dag L)/2.

    Groups are placed (scalar expression, operator expression) pairs, one
    group for H then one per collapse channel. None means not proven.
    Omitted axes are spectators; an empty tuple denotes zero drift.
    """
    dims = tuple(factor.dim for factor in factors(space))
    if len(dims) < 2 or not groups:
        return None
    all_axes = tuple(range(len(dims)))
    timed = {}

    @cache
    def constant(expr):
        if expression_timed(expr, memo=timed):
            raise _Unproven
        # Do not resolve coordinate-derived scalars by accessing a runtime.
        scalar_program(expr)
        value = complex(scalar(expr))
        if not _finite(value):
            raise _Unproven
        return value

    read = sparse_reader(constant)

    @cache
    def local(expr, *, single_axis=False):
        if expr.source != space or expr.target != space or expression_timed(expr, memo=timed):
            raise _Unproven
        if expr.operation == "zero":
            return (), {}
        resolved = local_terms(space, (expr,), ())
        if resolved is None:
            # A full-support collapse can still have a local contribution to L^dagger L.
            axes, term = all_axes, expr
        else:
            axes, _, (term,), _ = resolved
        if single_axis and len(axes) != 1:
            raise _Unproven
        entries = read(term)
        if entries is None or not all(map(_finite, entries.values())):
            raise _Unproven
        return axes, entries

    drifts = defaultdict(dict)
    selectors = defaultdict(list)
    try:
        h, *channels = groups
        for coefficient, expr in h:
            weight = constant(coefficient)
            if weight:
                axes, entries = local(expr, single_axis=True)
                if entries:
                    accumulate(drifts[axes[0]], entries, -1j * weight)

        for channel in channels:
            operators, outputs = defaultdict(dict), defaultdict(set)
            for coefficient, expr in channel:
                weight = constant(coefficient)
                if weight:
                    axes, entries = local(expr)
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
    return tuple((axis, entries) for axis, entries in sorted(drifts.items()) if entries)
