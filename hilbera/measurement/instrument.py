"""Typed Kraus groupings for quantum instruments."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from numbers import Number
from types import MappingProxyType

from ..algebra.expression import OPEN
from ..algebra.linear import SpaceError, _Linear, _scalar, from_node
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
    outcomes: Mapping[Hashable, tuple[_Linear, ...]]

    def __init__(self, outcomes: Mapping[Hashable, _Linear | Number | Iterable[_Linear | Number]]):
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


def kraus_group(value: _Linear | Number | Iterable[_Linear | Number]) -> tuple[_Linear, ...]:
    if isinstance(value, _Linear):
        return (value,)
    if isinstance(value, Number):
        scalar = _scalar(value)
        if scalar is NotImplemented:
            raise TypeError("a Kraus scalar must be a finite number, not a boolean")
        return (scalar,)
    try:
        operators = tuple(value)
    except TypeError as error:
        raise TypeError("expected one Kraus operator or an iterable of Kraus operators") from error
    if not operators:
        raise ValueError("a Kraus group needs at least one operator")
    operators = tuple(k if isinstance(k, _Linear) else _scalar(k) if isinstance(k, Number) else k
                      for k in operators)
    if any(not isinstance(k, _Linear) for k in operators):
        raise TypeError("Kraus terms must be linear maps: kets, bras, operators or scalars")
    return operators


def kraus_endpoints(operators):
    expressions = tuple(k._expression for k in operators)
    endpoints = expressions[0].source, expressions[0].target
    if endpoints[0] is not OPEN and endpoints[1] is not OPEN and all(
            (k.source, k.target) == endpoints for k in expressions):
        return endpoints
    return None


def kraus_source(operators):
    endpoints = kraus_endpoints(operators)
    if endpoints is not None:
        return endpoints[0]
    return common_space(tuple(k._expression for k in operators))


def place_kraus(operators, space, target=None):
    options = {} if target is None else {"target": target}
    expressions = place_group(tuple(k._expression for k in operators), space, **options)
    return tuple(from_node(expr) for expr in expressions), expressions[0].target


@lru_cache(maxsize=128)
def kraus_tensor_factors(source, target, joint, output):
    """Use one batched local action when its support exhausts both endpoints.

    The common spectator may itself be a family of exclusive configurations;
    the batch includes every pair of its coordinates, preserving coherences.
    """
    if source is None or source == joint:
        return None
    try:
        _, src, dst = map_occurrence(source, target, joint, output)
    except SpaceError:
        return None
    support_in, inputs, _ = section_layout(joint, src)
    support_out, outputs, _ = section_layout(output, dst)
    return (inputs, outputs) if support_in == joint and support_out == output else None


@lru_cache(maxsize=128)
def place_instrument(instrument: Instrument, space: Space, target: Space | None = None) -> Instrument:
    if instrument.source == space and (target is None or target == instrument.target):
        return instrument
    operators = tuple(k for group in instrument.outcomes.values() for k in group)
    bound, _ = place_kraus(operators, space, target)
    ordered = iter(bound)
    return Instrument({outcome: tuple(islice(ordered, len(group))) for outcome, group in instrument.outcomes.items()})
