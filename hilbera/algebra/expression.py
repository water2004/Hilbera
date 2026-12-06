"""Immutable typed expression nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spaces import Space


@dataclass(frozen=True, slots=True, eq=False)
class Expression:
    """A typed expression node. None is a scalar endpoint, not a Hilbert space."""

    operation: str
    args: tuple
    source: Space | None
    target: Space | None
