"""A generator represented by coherent terms and an explicit Lindblad decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

from ..algebra.expression import Expression
from ..algebra.linear import Operator, SpaceError, real
from ..algebra.spaces import Space


@dataclass(frozen=True, slots=True)
class Dynamics:
    space: Space
    coherent_terms: tuple[Expression, ...]
    collapse_terms: tuple[Expression, ...]

    def __post_init__(self) -> None:
        for name in ("coherent_terms", "collapse_terms"):
            terms = tuple(getattr(self, name))
            for expr in terms:
                if not isinstance(expr, Expression) or expr.source != self.space or expr.target != self.space:
                    raise SpaceError("every term must be an endomorphism on the declared space")
            object.__setattr__(self, name, terms)
        if not isinstance(self.space, Space) or not (self.coherent_terms or self.collapse_terms):
            raise TypeError("dynamics needs a space and at least one term")

    def __add__(self, other: Dynamics) -> Dynamics:
        if not isinstance(other, Dynamics):
            return NotImplemented
        if self.space != other.space:
            raise SpaceError("cannot combine dynamics on different spaces; lift operators explicitly")
        return Dynamics(self.space, self.coherent_terms + other.coherent_terms,
                        self.collapse_terms + other.collapse_terms)

    def __and__(self, spectator: Operator) -> Dynamics:
        return self._tensor_identity(spectator, left=False)

    def __rand__(self, spectator: Operator) -> Dynamics:
        return self._tensor_identity(spectator, left=True)

    def _tensor_identity(self, spectator, *, left):
        if not isinstance(spectator, Operator):
            return NotImplemented
        identity = spectator.expression
        if identity.operation != "identity":
            raise SpaceError("tensor a generator with an explicit spectator identity")
        space = spectator.source & self.space if left else self.space & spectator.source

        def lift(expr):
            factors = (identity, expr) if left else (expr, identity)
            return Expression("tensor", factors, space, space)

        return Dynamics(space, tuple(map(lift, self.coherent_terms)), tuple(map(lift, self.collapse_terms)))


def _endomorphism(op: Operator) -> Expression:
    if not isinstance(op, Operator) or op.source != op.target:
        raise SpaceError("an evolution term must be an endomorphism on one declared space")
    return op.expression


def coherent(H: Operator) -> Dynamics:
    """Add a Hamiltonian contribution, in rad/us."""
    expr = _endomorphism(H)
    return Dynamics(expr.source, (expr,), ())


def dissipator(L: Operator) -> Dynamics:
    """Add D[L]; L includes the square root of the rate in inverse microseconds."""
    expr = _endomorphism(L)
    return Dynamics(expr.source, (), (expr,))


def ns(value) -> float:
    return real(value, "nanoseconds") / 1000


def MHz(value):
    """Convert H/h in MHz to H/hbar in radians per microsecond."""
    return (2 * pi) * (value if isinstance(value, Operator) else real(value, "MHz"))
