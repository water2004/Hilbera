"""Contractions on explicitly selected tensor factors."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, overload

from ..algebra.linear import Ket, Operator, SpaceError
from ..algebra.placement import resolve_ambient
from ..algebra.spaces import Space, _replace_tensor_subtree, _tensor_nodes, factors
from ..algebra.states import DensityOperator, density
from .basis_order import permuted_indices
from .lowering import changed_precision, execution_for, lowerer, numeric_value, single_history
from .states import validated_state_buffer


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


# A runtime overload registry would retain these module globals and their device caches.
if TYPE_CHECKING:
    @overload
    def partial_trace(state: Ket | DensityOperator, *, over: Space | tuple[int, ...], backend=None,
                      device=None, precision=None) -> DensityOperator: ...


    @overload
    def partial_trace(state: Operator, *, over: Space | tuple[int, ...], backend=None,
                      device=None, precision=None) -> Operator: ...


def partial_trace(state, *, over, backend=None, device=None, precision=None):
    """Trace out a tensor subtree of an operator, or of |psi><psi| for a ket.

    A space selects a unique subtree; a tuple of left/right indices selects
    a particular occurrence. The trace and any input branch weight are retained.
    """
    if not isinstance(state, (Ket, Operator)):
        raise TypeError("partial_trace requires a ket or square operator")
    expr = resolve_ambient(state._expression)
    pure = isinstance(state, Ket)
    space = expr.target
    if not pure and expr.source != space:
        raise SpaceError("partial_trace requires a square operator on the joint space")
    if isinstance(over, Space):
        nodes = ((path, offset) for path, subtree, offset in _tensor_nodes(space) if path and subtree == over)
        match = next(nodes, None)
        if match is None or next(nodes, None) is not None:
            raise SpaceError("discarded space must occur once; use a tensor path to disambiguate")
        path, offset = match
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
    exe = execution_for(expr, backend=backend, device=device, precision=precision)
    coords = lowerer(exe)(expr)
    ix = _trace_indices(exe, dims, discard, pure)
    r = exe.runtime
    if pure:
        amplitudes = r.gather(coords, ix, kept.dim, discarded.dim)
        reduced = r.matmul(amplitudes, amplitudes, False, True)
    else:
        reduced = r.partial_sum(coords, ix, kept.dim, kept.dim, discarded.dim)
    # Physical state calls may reuse a previous validation only in its precision.
    trusted = validated_state_buffer(expr, exe)
    positive = pure or (isinstance(state, DensityOperator) and
                        (trusted or (state._positive_by_construction and not changed_precision(expr, exe))))
    result = numeric_value(reduced, exe, kept, kept, normalized=trusted, positive=positive,
                           single_history=single_history(expr))
    return density(result) if isinstance(state, DensityOperator) and not positive else result
