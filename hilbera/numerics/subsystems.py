"""Contractions on explicitly selected tensor factors."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_array

from ..algebra.linear import Ket, SpaceError
from ..algebra.placement import _unique_path
from ..algebra.spaces import Space, _replace_tensor_subtree, _tensor_nodes, factors
from ..algebra.states import DensityOperator
from .coordinates import Lowerer
from .states import State, density_from_array, state_coordinates


def partial_trace(state: State, *, over: Space | tuple[int, ...]) -> DensityOperator:
    """Discard a tensor subtree, addressed by space or a path of 0/1 child indices."""
    coords = state_coordinates(state, Lowerer())
    space = state.space
    if isinstance(over, Space):
        try:
            path, offset = _unique_path(over, space)
        except SpaceError as exc:
            raise SpaceError("discarded space must occur once; use a tensor path to disambiguate") from exc
        if not path:
            raise SpaceError("discarded space must occur once; use a tensor path to disambiguate")
        discarded = over
    elif isinstance(over, tuple) and over and all(type(i) is int and i in (0, 1) for i in over):
        path = over
        node = next(((s, offset) for p, s, offset in _tensor_nodes(space) if p == path), None)
        if node is None:
            raise SpaceError("tensor path does not exist in this space")
        discarded, offset = node
    else:
        raise SpaceError("select a tensor factor by space or a nonempty tuple of 0/1 indices")

    dims = tuple(factor.dim for factor in factors(space))
    discard = range(offset, offset + len(factors(discarded)))
    kept = _replace_tensor_subtree(space, path, None)
    if isinstance(state, Ket):
        axes = [i for i in range(len(dims)) if i not in discard] + list(discard)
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
