"""A generator represented by coherent terms and an explicit Lindblad decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from math import pi
from operator import add

from ..algebra.expression import OPEN, Expression, is_endomorphism
from ..algebra.linear import Operator, Scalar, SpaceError, from_node, real
from ..algebra.placement import _named_binding, place_amplitude, place_square
from ..algebra.spaces import Space, require_space


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Dynamics:
    """A Hamiltonian and ordered Lindblad amplitudes, built with coherent and dissipator."""

    space: Space | None
    _coherent_terms: tuple[Expression, ...]
    _collapse_terms: tuple[Expression, ...]

    def __init__(self):
        raise TypeError("construct Dynamics with coherent(H), dissipator(L), and addition")

    @classmethod
    def _from_terms(cls, space, coherent, collapse) -> Dynamics:
        if space is not None:
            require_space(space)
            coherent = tuple(place_square(expr, space) for expr in coherent)
            collapse = tuple(place_amplitude(expr, space) for expr in collapse)
        model = object.__new__(cls)
        object.__setattr__(model, "space", space)
        object.__setattr__(model, "_coherent_terms", tuple(coherent))
        object.__setattr__(model, "_collapse_terms", tuple(collapse))
        return model

    @property
    def hamiltonian(self) -> Operator | None:
        """Sum of the coherent contributions, in rad/µs, or None for pure dissipation."""
        if not self._coherent_terms:
            return None
        return reduce(add, map(from_node, self._coherent_terms))

    @property
    def channels(self) -> tuple[Operator, ...]:
        """Collapse amplitudes in declaration order, including repeated declarations."""
        return tuple(map(from_node, self._collapse_terms))

    def __repr__(self):
        return f"Dynamics(coherent_terms={len(self._coherent_terms)}, channels={len(self._collapse_terms)})"

    def __setstate__(self, state):
        space, coherent, collapse, *legacy = state
        if legacy:
            # Previous symbolic pickles stored separate, unbound origins.
            origins, = legacy
            originals = (item._expression if isinstance(item, Operator) else item for item in origins)
            collapse = tuple(term if term is original else _named_binding(original, term)
                             for original, term in zip(originals, collapse, strict=True))
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "_coherent_terms", coherent)
        object.__setattr__(self, "_collapse_terms", collapse)

    def _on(self, space: Space) -> Dynamics:
        if self.space == space:
            return self
        return Dynamics._from_terms(space, self._coherent_terms, self._collapse_terms)

    def __add__(self, other: Dynamics) -> Dynamics:
        if not isinstance(other, Dynamics):
            return NotImplemented
        coherent = self._coherent_terms + other._coherent_terms
        collapse = self._collapse_terms + other._collapse_terms
        space = self.space if self.space == other.space else None
        return Dynamics._from_terms(space, coherent, collapse)


def _operator_term(op: Operator):
    if not isinstance(op, Operator):
        raise SpaceError("an evolution term must be an operator")
    expr = op._expression
    space = expr.source if expr.source is not OPEN and is_endomorphism(expr) else None
    return space, expr


def coherent(H: Operator) -> Dynamics:
    """Add a Hamiltonian contribution, in rad/us."""
    space, expr = _operator_term(H)
    return Dynamics._from_terms(space, (expr,), ())


def dissipator(L: Operator) -> Dynamics:
    """Add D[L]; L includes the square root of the rate in inverse microseconds."""
    space, expr = _operator_term(L)
    return Dynamics._from_terms(space, (), (expr,))


def ns(value: float) -> float:
    """Convert nanoseconds to the evolution time unit, microseconds."""
    return real(value, "nanoseconds") / 1000


def MHz(value):
    """Convert H/h in MHz to H/hbar in radians per microsecond."""
    return (2 * pi) * (value if isinstance(value, (Operator, Scalar)) else real(value, "MHz"))
