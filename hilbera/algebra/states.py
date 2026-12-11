"""Symbolic density operators, without numerical state validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import _core
from .expression import Expression
from .linear import Ket, Operator, Scalar, SpaceError, _Linear, dag, from_native
from .placement import resolve_ambient

if TYPE_CHECKING:
    from .spaces import Space


class DensityOperator(Operator):
    """A positive density candidate on one physical space, with explicit trace weight."""

    __slots__ = ()

    @property
    def _positive_by_construction(self):
        return self._native_expression.positive_established

    def __init__(self):
        raise TypeError("construct a density with density(ket_or_operator)")

    def __setstate__(self, state):
        super().__setstate__(state)
        # Historical density pickles kept the scope in the Python type.
        # Revalidate positivity when that format did not record its proof.
        object.__setattr__(self, "_node", _core.expression_density(self._native_expression))

    @property
    def space(self) -> Space:
        return self.target


def density_expression(expr: Expression | _core.NativeExpression) -> DensityOperator | Scalar:
    """Declare the physical density role on the Native expression."""
    native = expr._native if isinstance(expr, Expression) else expr
    if not native.endomorphism:
        raise SpaceError("a density requires an endomorphism on one declared space")
    if native.linear_kind == 3:
        return from_native(native)
    return from_native(_core.expression_density(native))


def density(state: Ket | Operator | Scalar) -> DensityOperator | Scalar:
    """Declare a density without changing its trace, positivity, or Hilbert space."""
    if isinstance(state, (DensityOperator, Scalar)):
        return state
    if isinstance(state, Ket):
        return density_expression((state @ dag(state))._native_expression)
    if not isinstance(state, Operator):
        raise SpaceError("a density requires an endomorphism on one declared space")
    return density_expression(resolve_ambient(state._expression))


def joint(*states):
    """Form an unnormalized product of independent kets, bras, or densities.

    Correlations inside each input are retained. Mixed input kinds require an
    explicit conversion, such as joint(density(psi), rho).
    """
    if any(not isinstance(state, _Linear) for state in states):
        raise TypeError("joint requires quantum states")
    return from_native(_core.expression_joint(tuple(state._native_expression for state in states)))
