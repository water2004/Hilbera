"""Contractions on explicitly selected tensor factors."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, overload

from ..algebra.linear import Ket, Operator, Scalar, SpaceError
from ..algebra.placement import resolve_ambient
from ..algebra.space_base import UNIT
from ..algebra.spaces import Space, tensor_quotient
from ..algebra.states import DensityOperator, density
from .basis_order import combination_indices, invert_indices
from .lowering import changed_precision, execution_for, numeric_value, single_history
from .states import validated_state_buffer
from .support import traced_support


@lru_cache(maxsize=16)
def _trace_indices(exe, kept, discarded, pure):
    # The requested factorization need not be the canonical execution layout.
    # Convert its kept-major product coordinates once, on the host, without
    # inspecting any operator entries or losing cross-configuration coherences.
    canonical = combination_indices(kept, discarded)
    n = kept.dim * discarded.dim
    basis = range(n) if canonical is None else invert_indices(canonical)
    k, discarded = kept.dim, discarded.dim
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
    kept = tensor_quotient(space, over)
    if kept is None:
        raise SpaceError("discarded space must be a complete common tensor factor of the input")
    discarded = over
    exe = execution_for(expr, backend=backend, device=device, precision=precision)
    from .factor_states import factor_partial_trace

    factored = factor_partial_trace(state, over, exe)
    if factored is not None:
        return factored
    from .resident import CoordinateData, dense, resident_data, traced_data

    coords = resident_data(expr, exe)
    r = exe.runtime
    reduced = traced_data(coords, space, kept, discarded, exe, pure=pure)
    # A compact contraction may choose a dense result for storage cost. Its
    # coordinates can conservatively cover more than the input expression's
    # proved support, so retain the shared expression proof at that boundary.
    retained_support = (None if isinstance(reduced, CoordinateData) else
                        traced_support(expr, kept, discarded, pure=pure))
    if reduced is None:
        coords = dense(coords, exe)
        ix = _trace_indices(exe, kept, discarded, pure)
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
                           single_history=single_history(expr), support=retained_support)
    return density(result) if kept is not UNIT and isinstance(state, DensityOperator) and not positive else result
