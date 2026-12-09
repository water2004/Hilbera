"""Native ordered Kraus instruments with arbitrary Python outcome labels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from numbers import Number
from types import MappingProxyType
from weakref import WeakValueDictionary

from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.linear import SpaceError, _Linear, _scalar, from_node
from ..algebra.occurrences import section_layout
from ..algebra.placement import map_occurrence, place_group
from ..algebra.spaces import wrap_space

_views = WeakValueDictionary()


class Instrument:
    __slots__ = ("_native", "_labels", "_lookup", "__weakref__")

    def __init__(self, outcomes):
        if not isinstance(outcomes, Mapping):
            raise TypeError("Instrument requires a mapping from outcome labels to Kraus operators")
        if not outcomes:
            raise ValueError("an instrument needs at least one outcome")
        labels = tuple(outcomes)
        groups = tuple(tuple(k._expression._native for k in kraus_group(outcomes[label])) for label in labels)
        object.__setattr__(self, "_native", _core.make_instrument(groups))
        object.__setattr__(self, "_labels", labels)
        object.__setattr__(self, "_lookup", {label: index for index, label in enumerate(labels)})
        _views[self._native.id] = self

    def __setattr__(self, name, value):
        raise AttributeError("Instruments are immutable")

    @property
    def source(self):
        return wrap_space(self._native.source)

    @property
    def target(self):
        return wrap_space(self._native.target)

    @property
    def outcomes(self):
        return MappingProxyType({label: tuple(from_node(wrap_expression(term)) for term in group)
                                 for label, group in zip(self._labels, self._native.groups, strict=True)})

    def __reduce__(self):
        return Instrument, (dict(self.outcomes),)

    def refine(self):
        return Instrument({(label, index): k for label, group in self.outcomes.items()
                           for index, k in enumerate(group)})


def wrap_instrument(native, labels=None):
    known = _views.get(native.id)
    if known is not None and (labels is None or known._labels == tuple(labels)):
        return known
    value = object.__new__(Instrument)
    labels = tuple(range(len(native.groups))) if labels is None else tuple(labels)
    object.__setattr__(value, "_native", native)
    object.__setattr__(value, "_labels", labels)
    object.__setattr__(value, "_lookup", {label: index for index, label in enumerate(labels)})
    _views[native.id] = value
    return value


def kraus_group(value):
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
    source, target = _core.kraus_endpoints(tuple(k._expression._native for k in operators))
    return None if source.is_empty() else (wrap_space(source), wrap_space(target))


def kraus_source(operators):
    return wrap_space(_core.kraus_source(tuple(k._expression._native for k in operators)))


def place_kraus(operators, space, target=None):
    options = {} if target is None else {"target": target}
    expressions = place_group(tuple(k._expression for k in operators), space, **options)
    return tuple(from_node(expr) for expr in expressions), expressions[0].target


@lru_cache(maxsize=128)
def kraus_tensor_factors(source, target, joint, output):
    # Compatibility view for external Python backends; native execution reads
    # the exact spectator directly from its mathematical map preparation.
    if source is None or source == joint:
        return None
    try:
        _, src, dst = map_occurrence(source, target, joint, output)
    except SpaceError:
        return None
    support_in, inputs, _ = section_layout(joint, src)
    support_out, outputs, _ = section_layout(output, dst)
    return (inputs, outputs) if support_in == joint and support_out == output else None


def place_instrument(instrument, space, target=None):
    native = instrument._native.on(space._native, _core.MathSpace() if target is None else target._native)
    return wrap_instrument(native, instrument._labels)
