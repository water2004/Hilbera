"""Numerical contracts for a prepared, space-bound generator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import nextafter
from typing import TYPE_CHECKING, Protocol

from .model import Dynamics

if TYPE_CHECKING:
    from .._core import Array
    from ..numerics.density_coordinates import DensityCoordinates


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
    def operator_flow(self, layout: DensityCoordinates, silent: tuple[int, ...]) -> DensityFlow:
        """Prepare density propagation, omitting recycling for selected channel indices.

        Custom adapters receive full coordinates. Native adapters may also
        consume proved effective selections, without changing model.space.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Backend:
    """An adapter factory called with the bound model and `execution=`."""

    name: str
    prepare: Callable[..., Prepared] = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a backend adapter needs a nonempty name")
        if not callable(self.prepare):
            raise TypeError("a backend adapter needs a callable prepare(model, *, execution)")


def interior_bounds(start, stop):
    """Evaluate a discontinuous coefficient from within the current interval."""
    left, right = nextafter(start, stop), nextafter(stop, start)
    if not start < left <= right < stop:
        raise ValueError("no representable interior time for time-dependent evolution")
    return left, right
