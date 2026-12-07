"""Numerical contracts for a prepared, space-bound generator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import nextafter
from typing import TYPE_CHECKING, Protocol

from .model import Dynamics

if TYPE_CHECKING:
    from .._core import Array
    from ..numerics.execution import Execution
    from ..numerics.operator_space import OperatorSpace


class DensityFlow(Protocol):
    """Linear action on one or more columns of operator coordinates.

    Neither action nor materialization normalizes the input or output.
    Times are in microseconds, with an absolute start and a relative duration.
    """

    def apply(self, coordinates: Array, start: float, duration: float, *,
              rtol: float | None, atol: float | None, max_step: float | None) -> Array: ...
    def matrix(self, start: float, duration: float, *,
               rtol: float | None, atol: float | None, max_step: float | None) -> Array: ...


class Prepared(Protocol):
    def coherent(self, ket: Array, start: float, duration: float, *,
                 rtol: float, atol: float, max_step: float | None) -> Array: ...
    def once(self, state: Array, start: float, duration: float, *, rng, mixed: bool,
             rtol: float, atol: float, max_step: float | None) -> Array: ...
    def operator_flow(self, layout: OperatorSpace, silent: tuple[int, ...]) -> DensityFlow:
        """Prepare density propagation, omitting recycling for selected channel indices.

        Full layouts are required. An adapter may reject blocked layouts.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Backend:
    """A named adapter factory selected independently of model construction."""

    name: str
    prepare: Callable[[Dynamics], Prepared] = field(repr=False)


@dataclass(frozen=True, slots=True, eq=False)
class CompiledDynamics:
    """One generator prepared for one backend and optionally a density layout."""

    model: Dynamics
    backend: Backend
    execution: Execution
    _prepared: Prepared = field(repr=False)
    layout: OperatorSpace | None = None
    _flows: dict[tuple[OperatorSpace, tuple[int, ...]], DensityFlow] = field(default_factory=dict, repr=False)


def interior_bounds(start, stop):
    """Evaluate a discontinuous coefficient from within the current interval."""
    left, right = nextafter(start, stop), nextafter(stop, start)
    if not start < left <= right < stop:
        raise ValueError("no representable interior time for time-dependent evolution")
    return left, right
