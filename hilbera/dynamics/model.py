"""A generator represented by coherent terms and an explicit Lindblad decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

from ..algebra.expression import OPEN, Expression, is_endomorphism
from ..algebra.linear import Operator, SpaceError, from_node, real
from ..algebra.placement import common_space, place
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
            if any(not isinstance(expr, Expression) or not is_endomorphism(expr)
                   or not (expr.source is OPEN or isinstance(expr.source, Space)) for expr in terms):
                raise SpaceError("every evolution term must be an endomorphism")
            if name == "collapse_terms" and not self._collapse_origins:
                object.__setattr__(self, "_collapse_origins", terms)
            if self.space is not None:
                terms = tuple(place(expr, self.space) for expr in terms)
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
        return Dynamics(common_space(coherent + collapse), coherent, collapse,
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
        if self.space is None:
            raise SpaceError("tensoring a generator requires a known space for its terms")
        space = spectator.source & self.space if left else self.space & spectator.source

        def lift(expr):
            op = from_node(expr)
            return (spectator & op if left else op & spectator).expression

        return Dynamics(space, tuple(map(lift, self.coherent_terms)), tuple(map(lift, self.collapse_terms)),
                        _collapse_origins=self._collapse_origins)


def _endomorphism(op: Operator) -> Expression:
    if not isinstance(op, Operator) or not is_endomorphism(op.expression):
        raise SpaceError("an evolution term must be an endomorphism")
    return op.expression


def coherent(H: Operator) -> Dynamics:
    """Add a Hamiltonian contribution, in rad/us."""
    expr = _endomorphism(H)
    return Dynamics(None if expr.source is OPEN else expr.source, (expr,), ())


def dissipator(L: Operator) -> Dynamics:
    """Add D[L]; L includes the square root of the rate in inverse microseconds."""
    expr = _endomorphism(L)
    return Dynamics(None if expr.source is OPEN else expr.source, (), (expr,))


def ns(value) -> float:
    return real(value, "nanoseconds") / 1000


def MHz(value):
    """Convert H/h in MHz to H/hbar in radians per microsecond."""
    return (2 * pi) * (value if isinstance(value, Operator) else real(value, "MHz"))
