"""Language adaptation for Native partial contractions by physical identity."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.linear import Ket, Operator, Scalar, SpaceError, from_node
from ..algebra.space_base import UNIT
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator, density_expression
from .lowering import execution_for


if TYPE_CHECKING:
    @overload
    def partial_trace(state: Ket | DensityOperator, *, over: Space, backend=None,
                      device=None, precision=None) -> DensityOperator | Scalar: ...

    @overload
    def partial_trace(state: Operator, *, over: Space, backend=None,
                      device=None, precision=None) -> Operator | Scalar: ...


def partial_trace(state, *, over, backend=None, device=None, precision=None):
    """Trace out complete physical factors while retaining surviving coherences.

    Factor identity determines the contraction, independently of coordinate
    adjacency or product grouping. Tracing every factor returns a Scalar.
    """
    if not isinstance(state, (Ket, Operator, Scalar)):
        raise TypeError("partial_trace requires a ket or square operator")
    if not isinstance(over, Space):
        raise SpaceError("select discarded tensor factors by their physical space identity")
    exe = execution_for(state._expression, backend=backend, device=device, precision=precision)
    value = _core.partial_trace_expression(exe._native, state._expression._native, over._native,
                                           isinstance(state, Ket), isinstance(state, DensityOperator),
                                           getattr(state, "_positive_by_construction", False))
    expression = wrap_expression(value.expression)
    if expression._native.linear_kind != 3 and isinstance(state, (Ket, DensityOperator)):
        return density_expression(expression, positive_by_construction=value.positive)
    return from_node(expression)
