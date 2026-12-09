"""A generator represented by coherent terms and an explicit Lindblad decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

from ..algebra.expression import OPEN, Expression, is_endomorphism
from ..algebra.linear import Operator, SpaceError, real
from ..algebra.placement import _named_binding, place_amplitude, place_square
from ..algebra.spaces import Space, require_space


@dataclass(frozen=True, slots=True)
class Dynamics:
    """Coherent contributions and separate collapse channels, possibly awaiting a space."""

    space: Space | None
    coherent_terms: tuple[Expression, ...]
    collapse_terms: tuple[Expression, ...]

    def __post_init__(self) -> None:
        if self.space is not None:
            require_space(self.space)
        for name in ("coherent_terms", "collapse_terms"):
            terms = tuple(getattr(self, name))
            if any(not isinstance(expr, Expression) or expr.source is None or expr.target is None
                   for expr in terms):
                raise SpaceError("every evolution term must be an operator")
            if self.space is not None:
                bind = place_amplitude if name == "collapse_terms" else place_square
                terms = tuple(bind(expr, self.space) for expr in terms)
            object.__setattr__(self, name, terms)
        if not (self.coherent_terms or self.collapse_terms):
            raise TypeError("dynamics needs at least one term")

    def __setstate__(self, state):
        space, coherent, collapse, *legacy = state
        if legacy:
            # Previous symbolic pickles stored separate, unbound origins.
            origins, = legacy
            originals = (item._expression if isinstance(item, Operator) else item for item in origins)
            collapse = tuple(term if term is original else _named_binding(original, term)
                             for original, term in zip(originals, collapse, strict=True))
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "coherent_terms", coherent)
        object.__setattr__(self, "collapse_terms", collapse)

    def _on(self, space: Space) -> Dynamics:
        if self.space == space:
            return self
        return Dynamics(space, self.coherent_terms, self.collapse_terms)

    def __add__(self, other: Dynamics) -> Dynamics:
        if not isinstance(other, Dynamics):
            return NotImplemented
        coherent = self.coherent_terms + other.coherent_terms
        collapse = self.collapse_terms + other.collapse_terms
        space = self.space if self.space == other.space else None
        return Dynamics(space, coherent, collapse)


def _operator_term(op: Operator):
    if not isinstance(op, Operator):
        raise SpaceError("an evolution term must be an operator")
    expr = op._expression
    space = expr.source if expr.source is not OPEN and is_endomorphism(expr) else None
    return space, expr


def coherent(H: Operator) -> Dynamics:
    """Add a Hamiltonian contribution, in rad/us."""
    space, expr = _operator_term(H)
    return Dynamics(space, (expr,), ())


def dissipator(L: Operator) -> Dynamics:
    """Add D[L]; L includes the square root of the rate in inverse microseconds."""
    space, expr = _operator_term(L)
    return Dynamics(space, (), (expr,))


def ns(value) -> float:
    return real(value, "nanoseconds") / 1000


def MHz(value):
    """Convert H/h in MHz to H/hbar in radians per microsecond."""
    return (2 * pi) * (value if isinstance(value, Operator) else real(value, "MHz"))
