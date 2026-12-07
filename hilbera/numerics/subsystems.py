"""Contractions on explicitly selected tensor factors."""

from __future__ import annotations

from functools import lru_cache

from ..algebra.linear import Ket, SpaceError
from ..algebra.placement import _unique_path
from ..algebra.spaces import Space, _replace_tensor_subtree, _tensor_nodes, factors
from ..algebra.states import DensityOperator
from .basis_order import permuted_indices
from .lowering import execution_for, numeric_value, single_history
from .states import State, state_data


@lru_cache(maxsize=16)
def _trace_indices(exe, dims, discard, pure):
    keep = tuple(i for i in range(len(dims)) if i not in discard)
    basis = permuted_indices(dims, keep + discard)
    n = len(basis)
    discarded = 1
    for i in discard:
        discarded *= dims[i]
    k = n // discarded
    if pure:
        entries = (basis[row * discarded + s] for s in range(discarded) for row in range(k))
    else:
        entries = (basis[row * discarded + s] + n * basis[col * discarded + s]
                   for col in range(k) for row in range(k) for s in range(discarded))
    return exe.runtime.indices(list(entries))


def partial_trace(state: State, *, over: Space | tuple[int, ...], backend=None, device=None,
                  precision=None) -> DensityOperator:
    """Discard a tensor subtree, addressed by space or a path of 0/1 child indices."""
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator")
    exe = execution_for(state.expression, backend=backend, device=device, precision=precision)
    coords = state_data(state, exe)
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
    discard = tuple(range(offset, offset + len(factors(discarded))))
    kept = _replace_tensor_subtree(space, path, None)
    pure = isinstance(state, Ket)
    ix = _trace_indices(exe, dims, discard, pure)
    r = exe.runtime
    if pure:
        amplitudes = r.gather(coords, ix, kept.dim, discarded.dim)
        reduced = r.matmul(amplitudes, amplitudes, False, True)
    else:
        reduced = r.partial_sum(coords, ix, kept.dim, kept.dim, discarded.dim)
    return numeric_value(reduced, exe, kept, kept, normalized=True, positive=True,
                         single_history=single_history(state.expression))
