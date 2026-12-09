"""Typed Kraus groupings for quantum instruments."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from types import MappingProxyType

from ..algebra.expression import OPEN
from ..algebra.linear import Bra, Operator, SpaceError, from_node
from ..algebra.occurrences import section_layout
from ..algebra.placement import common_space, map_occurrence, place_group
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
        if not isinstance(outcomes, Mapping):
            raise TypeError("Instrument requires a mapping from outcome labels to Kraus operators")
        if not outcomes:
            raise ValueError("an instrument needs at least one outcome")
        ops = {key: kraus_group(value) for key, value in outcomes.items()}
        kraus = tuple(k for group in ops.values() for k in group)
        endpoints = kraus_endpoints(kraus)
        source, target = (None, None) if endpoints is None else endpoints
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "outcomes", MappingProxyType(ops))

    def __reduce__(self):
        # The mathematical record is the ordered Kraus grouping. Recreate
        # the read-only view and derive its endpoints when loading a model.
        return Instrument, (dict(self.outcomes),)

    def refine(self) -> Instrument:
        """Resolve each Kraus term as its own outcome, labeled (label, zero-based index)."""
        return Instrument({
            (label, index): k
            for label, group in self.outcomes.items()
            for index, k in enumerate(group)
        })


def kraus_group(value: Operator | Bra | Iterable[Operator | Bra]) -> tuple[Operator | Bra, ...]:
    if isinstance(value, (Operator, Bra)):
        return (value,)
    try:
        operators = tuple(value)
    except TypeError as error:
        raise TypeError("expected one Kraus operator or an iterable of Kraus operators") from error
    if not operators:
        raise ValueError("a Kraus group needs at least one operator")
    if any(not isinstance(k, (Operator, Bra)) for k in operators):
        raise TypeError("Kraus operators must be operators or destructive bras")
    return operators


def kraus_endpoints(operators):
    expressions = tuple(k._expression for k in operators)
    endpoints = expressions[0].source, expressions[0].target
    if endpoints[0] is not OPEN and all((k.source, k.target) == endpoints for k in expressions):
        return endpoints
    return None


def kraus_source(operators):
    endpoints = kraus_endpoints(operators)
    if endpoints is not None:
        return endpoints[0]
    if not any(isinstance(k, Bra) for k in operators):
        return common_space(tuple(k._expression for k in operators))
    return None


def place_kraus(operators, space, target=None, axes=None):
    options = {} if target is None else {"target": target}
    expressions = place_group(tuple(k._expression for k in operators), space, axes=axes, **options)
    return tuple(from_node(expr) for expr in expressions), expressions[0].target


@lru_cache(maxsize=128)
def kraus_tensor_factors(source, target, joint, output, axes=None):
    """Use a tensor-local kernel only when the proved placement needs no sector restriction."""
    if source is None or source == joint:
        return None
    try:
        _, src, dst = map_occurrence(source, target, joint, output, axes)
    except SpaceError:
        return None
    natural_in, inputs, _ = section_layout(joint, src)
    natural_out, outputs, _ = section_layout(output, dst)
    return (inputs, outputs) if natural_in == joint and natural_out == output else None


@lru_cache(maxsize=128)
def place_instrument(instrument: Instrument, space: Space, target: Space | None = None, axes=None) -> Instrument:
    if axes is None and instrument.source == space and (target is None or target == instrument.target):
        return instrument
    operators = tuple(k for group in instrument.outcomes.values() for k in group)
    bound, _ = place_kraus(operators, space, target, axes)
    ordered = iter(bound)
    return Instrument({outcome: tuple(islice(ordered, len(group))) for outcome, group in instrument.outcomes.items()})
