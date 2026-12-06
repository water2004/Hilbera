"""Typed Kraus groupings for quantum instruments."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..algebra.linear import Operator, SpaceError
from ..algebra.spaces import Space


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Instrument:
    """An immutable Kraus grouping. Completeness is checked on numerical application."""

    source: Space
    target: Space
    outcomes: Mapping[Hashable, tuple[Operator, ...]]

    def __init__(self, outcomes: Mapping[Hashable, Iterable[Operator]]):
        ops = {key: tuple(value) for key, value in outcomes.items()}
        if not ops or any(not group for group in ops.values()):
            raise ValueError("each instrument outcome must have at least one Kraus operator")
        first = next(iter(ops.values()))[0]
        if not isinstance(first, Operator):
            raise TypeError("Kraus operators must be Operator objects")
        source, target = first.source, first.target
        for group in ops.values():
            for k in group:
                if not isinstance(k, Operator):
                    raise TypeError("Kraus operators must be Operator objects")
                if k.source != source or k.target != target:
                    raise SpaceError("Kraus operators must share a source and target space")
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
