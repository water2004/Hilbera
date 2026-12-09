"""Symbolic density operators, without numerical state validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .space_base import UNIT
from .expression import OPEN
from .linear import Ket, Operator, Scalar, SpaceError, dag
from .placement import resolve_ambient

if TYPE_CHECKING:
    from .expression import Expression
    from .spaces import Space


class DensityOperator(Operator):
    """A candidate density on one space; physical state operations check unit trace and positivity."""

    __slots__ = ("_positive_by_construction", "__weakref__")

    def __init__(self):
        raise TypeError("construct a density with density(ket_or_operator)")

    def __setstate__(self, state):
        super().__setstate__(state)
        # Historical density pickles kept the scope in the Python type.
        # Revalidate positivity when that format did not record its proof.
        object.__setattr__(self, "_node", self._expression.with_scope())
        positive = isinstance(state, dict) and state.get("_positive_by_construction", False)
        object.__setattr__(self, "_positive_by_construction", positive)

    @property
    def space(self) -> Space:
        return self.target


def density_expression(expr: Expression, *, positive_by_construction: bool = False) -> DensityOperator | Scalar:
    """Wrap an endomorphism node with its trusted construction-time positivity."""
    if expr.source is OPEN or expr.source != expr.target:
        raise SpaceError("a density requires an endomorphism on one declared space")
    if expr.source is UNIT:
        from .linear import from_node

        return from_node(expr)
    result = object.__new__(DensityOperator)
    object.__setattr__(result, "_node", expr.with_scope())
    object.__setattr__(result, "_positive_by_construction", positive_by_construction)
    return result


def density(state: Ket | Operator | Scalar) -> DensityOperator | Scalar:
    """Declare a density without changing its trace, positivity, or Hilbert space."""
    if isinstance(state, (DensityOperator, Scalar)):
        return state
    if isinstance(state, Ket):
        return density_expression((state @ dag(state))._expression, positive_by_construction=True)
    if not isinstance(state, Operator):
        raise SpaceError("a density requires an endomorphism on one declared space")
    return density_expression(resolve_ambient(state._expression))
