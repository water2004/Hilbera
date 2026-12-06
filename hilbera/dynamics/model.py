"""A generator represented by coherent terms and an explicit Lindblad decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

from ..algebra.expression import OPEN, Expression, is_endomorphism
from ..algebra.linear import Operator, SpaceError, from_node, real
from ..algebra.placement import common_space, place_square
from ..algebra.spaces import Space, require_space


@dataclass(frozen=True, slots=True)
class Dynamics:
    """Coherent contributions and separate collapse channels, possibly awaiting a space."""

    space: Space | None
    coherent_terms: tuple[Expression, ...]
    collapse_terms: tuple[Expression, ...]
    _collapse_origins: tuple[Expression, ...] = field(default=(), repr=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.space is not None:
            require_space(self.space)
        for name in ("coherent_terms", "collapse_terms"):
            terms = tuple(getattr(self, name))
            if any(not isinstance(expr, Expression) or expr.source is None or expr.target is None
                   for expr in terms):
                raise SpaceError("every evolution term must be an operator")
            if name == "collapse_terms" and not self._collapse_origins:
                object.__setattr__(self, "_collapse_origins", terms)
            if self.space is not None:
                terms = tuple(place_square(expr, self.space) for expr in terms)
            object.__setattr__(self, name, terms)
        if not (self.coherent_terms or self.collapse_terms):
            raise TypeError("dynamics needs at least one term")

    def _on(self, space: Space) -> Dynamics:
        if self.space == space:
            return self
        return Dynamics(space, self.coherent_terms, self.collapse_terms,
                        _collapse_origins=self._collapse_origins)

    def __add__(self, other: Dynamics) -> Dynamics:
        if not isinstance(other, Dynamics):
            return NotImplemented
        coherent = self.coherent_terms + other.coherent_terms
        collapse = self.collapse_terms + other.collapse_terms
        space = self.space if self.space == other.space else None
        return Dynamics(space, coherent, collapse,
                        _collapse_origins=self._collapse_origins + other._collapse_origins)

    def __and__(self, spectator: Operator) -> Dynamics:
        return self._tensor_identity(spectator, left=False)

    def __rand__(self, spectator: Operator) -> Dynamics:
        return self._tensor_identity(spectator, left=True)

    def _tensor_identity(self, spectator, *, left):
        if not isinstance(spectator, Operator):
            return NotImplemented
        if spectator.expression.operation != "identity":
            raise SpaceError("tensor a generator with an explicit spectator identity")
        local = self.space or common_space(self.coherent_terms + self.collapse_terms)
        if local is None:
            raise SpaceError("tensoring a generator requires a known space for its terms")
        model = self._on(local)
        space = spectator.source & local if left else local & spectator.source

        def lift(expr):
            op = from_node(expr)
            return (spectator & op if left else op & spectator).expression

        return Dynamics(space, tuple(map(lift, model.coherent_terms)), tuple(map(lift, model.collapse_terms)),
                        _collapse_origins=self._collapse_origins)


def _operator_term(op: Operator):
    if not isinstance(op, Operator):
        raise SpaceError("an evolution term must be an operator")
    expr = op.expression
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
