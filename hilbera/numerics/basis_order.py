"""Coordinate dimensions and permutations of an ordered Hilbert basis."""

from functools import lru_cache
from math import prod

from ..algebra.spaces import factors


def shape(expr):
    return (1 if expr.target is None else expr.target.dim, 1 if expr.source is None else expr.source.dim)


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
