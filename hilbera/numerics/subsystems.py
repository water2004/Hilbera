"""Contractions on explicitly selected tensor factors."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_array

from ..algebra.linear import Ket, SpaceError
from ..algebra.spaces import Space, TensorSpace
from ..algebra.states import DensityOperator
from .coordinates import Lowerer
from .states import State, density_from_array, state_coordinates


def _spaces(space, path=()):
    yield path, space
    if isinstance(space, TensorSpace):
        yield from _spaces(space.left, path + (0,))
        yield from _spaces(space.right, path + (1,))


def _without(space, path):
    if len(path) == 1:
        return space.right if path[0] == 0 else space.left
    if path[0] == 0:
        return _without(space.left, path[1:]) & space.right
    return space.left & _without(space.right, path[1:])


def partial_trace(state: State, *, over: Space | tuple[int, ...]) -> DensityOperator:
    """Discard a tensor subtree, addressed by space or a path of 0/1 child indices."""
    coords = state_coordinates(state, Lowerer())
    space = state.space
    nodes = dict(_spaces(space))
    if isinstance(over, Space):
        matches = [path for path, s in nodes.items() if path and s == over]
        if len(matches) != 1:
            raise SpaceError("discarded space must occur once; use a tensor path to disambiguate")
        path = matches[0]
    elif isinstance(over, tuple) and over and all(type(i) is int and i in (0, 1) for i in over):
        path = over
    else:
        raise SpaceError("select a tensor factor by space or a nonempty tuple of 0/1 indices")
    if path not in nodes:
        raise SpaceError("tensor path does not exist in this space")

    leaves = [(p, s.dim) for p, s in nodes.items() if not isinstance(s, TensorSpace)]
    dims = tuple(d for _, d in leaves)
    discard = {i for i, (p, _) in enumerate(leaves) if p[:len(path)] == path}
    kept, discarded = _without(space, path), nodes[path]
    if isinstance(state, Ket):
        axes = sorted(set(range(len(dims))) - discard) + sorted(discard)
        amplitudes = coords.toarray().reshape(dims).transpose(axes).reshape(kept.dim, discarded.dim)
        reduced = amplitudes @ amplitudes.conj().T
    else:
        # Sum only entries whose discarded row and column indices agree.
        entries = coords.tocoo()
        row, col = np.zeros_like(entries.row), np.zeros_like(entries.col)
        retain = np.ones(entries.nnz, dtype=bool)
        stride = space.dim
        for i, dim in enumerate(dims):
            stride //= dim
            r, c = (entries.row // stride) % dim, (entries.col // stride) % dim
            if i in discard:
                retain &= r == c
            else:
                row, col = dim * row + r, dim * col + c
        reduced = csr_array((entries.data[retain], (row[retain], col[retain])), shape=(kept.dim, kept.dim))
    return density_from_array(reduced, kept)
