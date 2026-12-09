"""Coordinate dimensions and permutations of an ordered Hilbert basis."""

from functools import lru_cache
from math import prod

from ..algebra.spaces import UNIT, coordinate_at, coordinate_index, factors, sectors


def shape(expr):
    return expr.target.dim, expr.source.dim


def permuted_indices(dims, order):
    """The source linear index of each row in the permuted product basis."""
    strides = tuple(prod(dims[i + 1:]) for i in range(len(dims)))
    indices = [0]
    for axis in order:
        indices = [offset + i * strides[axis] for offset in indices for i in range(dims[axis])]
    return indices


def invert_indices(indices):
    inverse = [0] * len(indices)
    for row, column in enumerate(indices):
        inverse[column] = row
    return inverse


@lru_cache(maxsize=32)
def column_permutation(exe, indices, count):
    n = len(indices)
    reverse = invert_indices(indices)
    r = exe.runtime
    return (r.indices([c * n + i for c in range(count) for i in indices]),
            r.indices([c * n + i for c in range(count) for i in reverse]))


@lru_cache(maxsize=32)
def tensor_geometry(space, axes):
    dims = tuple(f.dim for f in factors(space))
    spectators = tuple(i for i in range(len(dims)) if i not in axes)
    active = prod(dims[i] for i in axes)
    rest = prod(dims[i] for i in spectators)
    return permuted_indices(dims, axes + spectators), active, rest


@lru_cache(maxsize=16)
def ket_permutation(exe, space, axes):
    basis, active, rest = tensor_geometry(space, axes)
    indices = tuple(basis[i * rest + j] for j in range(rest) for i in range(active))
    return (*column_permutation(exe, indices, 1), active, rest)


@lru_cache(maxsize=512)
def combination_indices(left, right, direct_sum=False):
    """Canonical coordinate -> operand-order coordinate for one product endpoint.

    This is representation metadata, never a physical map. None denotes an
    already canonical representation and avoids any coordinate traffic.
    """
    if left is UNIT and right is UNIT:
        return None
    if direct_sum:
        raw = sectors(left) + sectors(right)
        space = left | right
        canonical = sectors(space)
        if raw == canonical:
            return None
        # Distribution can recover common factors or change the canonical
        # disjoint decomposition. Relate coordinates by physical basis labels,
        # not by matching the old construction's direct-sum children.
        positions = [coordinate_index(space, coordinate_at(part, i))
                     for part in (left, right) for i in range(part.dim)]
        return None if positions == list(range(space.dim)) else tuple(invert_indices(positions))
    raw = factors(left) + factors(right)
    canonical = factors(left & right)
    if raw == canonical:
        return None
    order = tuple(raw.index(part) for part in canonical)
    return tuple(permuted_indices(tuple(part.dim for part in raw), order))


def combination_permutations(expr):
    """Independent canonical row and column order for a binary combination."""
    left, right = expr.args
    direct_sum = expr.operation != "tensor"
    rows = None if expr.target is UNIT else combination_indices(left.target, right.target, direct_sum)
    columns = None if expr.source is UNIT else combination_indices(left.source, right.source, direct_sum)
    return rows, columns
