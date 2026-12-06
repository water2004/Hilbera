"""The numerical endpoint contract for a prepared generator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from .model import Dynamics

if TYPE_CHECKING:
    from numpy.random import Generator
    from numpy.typing import NDArray


class Prepared(Protocol):
    def deterministic(self, state: NDArray, start: float, stop: float, *,
                      rtol: float, atol: float, max_step: float | None) -> NDArray: ...

    def once(self, state: NDArray, start: float, stop: float, *, rng: Generator,
             rtol: float, atol: float, max_step: float | None) -> NDArray: ...


@dataclass(frozen=True, slots=True, eq=False)
class Backend:
    """A named adapter factory selected independently of model construction."""

    name: str
    prepare: Callable[[Dynamics], Prepared] = field(repr=False)
