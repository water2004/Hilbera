"""Typed Kraus groupings for quantum instruments."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

from ..algebra.expression import OPEN
from ..algebra.linear import Bra, Operator, SpaceError
from ..algebra.placement import on
from ..algebra.spaces import Space


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Instrument:
    """An immutable Kraus grouping. Completeness is checked on numerical application."""

    source: Space | None
    target: Space | None
    outcomes: Mapping[Hashable, tuple[Operator | Bra, ...]]

    def __init__(self, outcomes: Mapping[Hashable, Iterable[Operator | Bra]]):
        ops = {key: tuple(value) for key, value in outcomes.items()}
        if not ops or any(not group for group in ops.values()):
            raise ValueError("each instrument outcome must have at least one Kraus operator")
        kraus = tuple(k for group in ops.values() for k in group)
        if any(not isinstance(k, (Operator, Bra)) for k in kraus):
            raise TypeError("Kraus operators must be operators or destructive bras")
        endpoints = {(k.expression.source, k.expression.target) for k in kraus}
        source, target = kraus[0].expression.source, kraus[0].expression.target
        if len(endpoints) != 1 or source is OPEN:
            if any(isinstance(k, Bra) for k in kraus):
                raise SpaceError("destructive bras must share source and target spaces")
            source = target = None
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "outcomes", MappingProxyType(ops))

    def refine(self) -> Instrument:
        """Resolve each Kraus term as its own outcome, labeled (label, zero-based index)."""
        return Instrument({
            (label, index): (k,)
            for label, group in self.outcomes.items()
            for index, k in enumerate(group)
        })


@lru_cache(maxsize=128)
def place_instrument(instrument: Instrument, space: Space) -> Instrument:
    if instrument.source == space:
        return instrument
    bound = Instrument({outcome: tuple(on(k, space) for k in group)
                        for outcome, group in instrument.outcomes.items()})
    if bound.source != space:
        raise SpaceError("Kraus operators must share source and target spaces after placement")
    return bound
