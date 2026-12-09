"""Contractions on explicitly selected tensor factors."""

from __future__ import annotations

from functools import lru_cache, reduce
from operator import and_
from typing import TYPE_CHECKING, overload

from ..algebra.linear import Ket, Operator, Scalar, SpaceError
from ..algebra.placement import resolve_ambient
from ..algebra.space_base import UNIT
from ..algebra.spaces import Space, factors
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
    def partial_trace(state: Ket | DensityOperator, *, over: Space, backend=None,
                      device=None, precision=None) -> DensityOperator | Scalar: ...


    @overload
    def partial_trace(state: Operator, *, over: Space, backend=None,
                      device=None, precision=None) -> Operator | Scalar: ...


def partial_trace(state, *, over, backend=None, device=None, precision=None):
    """Trace out the named tensor factors, retaining all surviving coherences.

    Factor identity determines the contraction, independently of coordinate
    adjacency or product grouping. Tracing every factor returns a Scalar.
    """
    if not isinstance(state, (Ket, Operator, Scalar)):
        raise TypeError("partial_trace requires a ket or square operator")
    expr = resolve_ambient(state._expression)
    pure = isinstance(state, Ket)
    space = expr.target
    if not pure and expr.source != space:
        raise SpaceError("partial_trace requires a square operator on the joint space")
    if not isinstance(over, Space):
        raise SpaceError("select discarded tensor factors by their physical space identity")
    all_factors, discarded_factors = factors(space), factors(over)
    if any(factor not in all_factors for factor in discarded_factors):
        raise SpaceError("discarded space must consist of complete tensor factors of the input")
    dims = tuple(factor.dim for factor in all_factors)
    discard = tuple(i for i, factor in enumerate(all_factors) if factor in discarded_factors)
    kept = reduce(and_, (factor for i, factor in enumerate(all_factors) if i not in discard), UNIT)
    discarded = over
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
    result = numeric_value(reduced, exe, kept, kept, normalized=trusted, positive=positive and kept is not UNIT,
                           single_history=single_history(expr))
    return density(result) if kept is not UNIT and isinstance(state, DensityOperator) and not positive else result
