"""Symbolic density operators, without numerical state validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .expression import OPEN
from .linear import Ket, Operator, SpaceError, dag
from .placement import resolve_ambient

if TYPE_CHECKING:
    from .expression import Expression
    from .spaces import Space


class DensityOperator(Operator):
    """A density on one space, with trace-one and positivity required at use."""

    __slots__ = ("_positive_by_construction", "__weakref__")

    def __init__(self):
        raise TypeError("construct a density with density(ket_or_operator)")

    def __setstate__(self, state):
        super().__setstate__(state)
        # Historical density pickles kept the scope in the Python type.
        # Revalidate positivity when that format did not record its proof.
        object.__setattr__(self, "_node", self.expression.with_scope())
        positive = isinstance(state, dict) and state.get("_positive_by_construction", False)
        object.__setattr__(self, "_positive_by_construction", positive)

    @property
    def space(self) -> Space:
        return self.target

    @property
    def positive_by_construction(self) -> bool:
        """Whether positivity follows from construction, independently of trace."""
        return self._positive_by_construction


def density_expression(expr: Expression, *, positive_by_construction: bool = False) -> DensityOperator:
    """Wrap an endomorphism node with its trusted construction-time positivity."""
    if expr.source is None or expr.source is OPEN or expr.source != expr.target:
        raise SpaceError("a density requires an endomorphism on one declared space")
    result = object.__new__(DensityOperator)
    object.__setattr__(result, "_node", expr.with_scope())
    object.__setattr__(result, "_positive_by_construction", positive_by_construction)
    return result


def density(state: Ket | Operator) -> DensityOperator:
    """Declare a density without changing its trace, positivity, or Hilbert space."""
    if isinstance(state, DensityOperator):
        return state
    if isinstance(state, Ket):
        return density_expression((state @ dag(state)).expression, positive_by_construction=True)
    if not isinstance(state, Operator):
        raise SpaceError("a density requires an endomorphism on one declared space")
    return density_expression(resolve_ambient(state.expression))
