"""Immutable typed expression nodes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spaces import Space


class _Ambient(Enum):
    REQUIRED = "tensor context required"


OPEN = _Ambient.REQUIRED


@dataclass(frozen=True, slots=True, eq=False)
class Expression:
    """None is a scalar endpoint; OPEN on both ends is a contextual endomorphism."""

    operation: str
    args: tuple
    source: Space | None | _Ambient
    target: Space | None | _Ambient


def is_endomorphism(expr: Expression) -> bool:
    return expr.source is not None and expr.source == expr.target
