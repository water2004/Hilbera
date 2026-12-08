"""Typed Kraus groupings for quantum instruments."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from types import MappingProxyType

from ..algebra.expression import OPEN
from ..algebra.linear import Bra, Operator, SpaceError
from ..algebra.placement import common_space, on, tensor_map_geometry
from ..algebra.spaces import Space


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Instrument:
    """Each outcome accepts one Kraus operator or an iterable of operators.

    Completeness is checked on numerical application.
    """

    source: Space | None
    target: Space | None
    outcomes: Mapping[Hashable, tuple[Operator | Bra, ...]]

    def __init__(self, outcomes: Mapping[Hashable, Operator | Bra | Iterable[Operator | Bra]]):
        ops = {
            key: (value,) if isinstance(value, (Operator, Bra)) else tuple(value)
            for key, value in outcomes.items()
        }
        if not ops or any(not group for group in ops.values()):
            raise ValueError("each instrument outcome must have at least one Kraus operator")
        kraus = tuple(k for group in ops.values() for k in group)
        validate_kraus(kraus)
        endpoints = kraus_endpoints(kraus)
        source, target = (None, None) if endpoints is None else endpoints
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "outcomes", MappingProxyType(ops))

    def refine(self) -> Instrument:
        """Resolve each Kraus term as its own outcome, labeled (label, zero-based index)."""
        return Instrument({
            (label, index): k
            for label, group in self.outcomes.items()
            for index, k in enumerate(group)
        })


def validate_kraus(operators):
    if not operators:
        raise ValueError("a Kraus group needs at least one operator")
    if any(not isinstance(k, (Operator, Bra)) for k in operators):
        raise TypeError("Kraus operators must be operators or destructive bras")


def kraus_endpoints(operators):
    expressions = tuple(k.expression for k in operators)
    endpoints = expressions[0].source, expressions[0].target
    if endpoints[0] is not OPEN and all((k.source, k.target) == endpoints for k in expressions):
        return endpoints
    return None


def kraus_source(operators):
    endpoints = kraus_endpoints(operators)
    if endpoints is not None:
        return endpoints[0]
    if not any(isinstance(k, Bra) for k in operators):
        return common_space(tuple(k.expression for k in operators))
    return None


def place_kraus(operators, space, target=None):
    # An explicit output layout can distinguish sector action from a change
    # of tensor factors. Without one, the linear-map binder infers the output.
    bound = tuple(on(k, space) if target is None else on(k, space, target=target) for k in operators)
    endpoints = kraus_endpoints(bound)
    if endpoints is None or endpoints[0] != space:
        raise SpaceError("Kraus operators must share source and target spaces after placement")
    return bound, endpoints[1]


def kraus_tensor_factors(source, target, joint, output):
    """Find the input and output factors of an exact tensor-local Kraus action."""
    if source is None or source == joint:
        return None
    try:
        inputs, outputs, surviving = tensor_map_geometry(source, target, joint)
    except SpaceError:
        return None
    return (inputs, outputs) if surviving == output else None


@lru_cache(maxsize=128)
def place_instrument(instrument: Instrument, space: Space, target: Space | None = None) -> Instrument:
    if instrument.source == space and (target is None or target == instrument.target):
        return instrument
    operators = tuple(k for group in instrument.outcomes.values() for k in group)
    bound, _ = place_kraus(operators, space, target)
    ordered = iter(bound)
    return Instrument({outcome: tuple(islice(ordered, len(group))) for outcome, group in instrument.outcomes.items()})
