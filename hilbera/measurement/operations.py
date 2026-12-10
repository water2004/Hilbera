"""Public labels and RNG callbacks around Native instrument execution."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.linear import Ket, Scalar, from_node
from ..algebra.space_base import UNIT
from ..algebra.states import DensityOperator, density_expression
from ..numerics.execution import execution, uniform
from ..numerics.lowering import storage_owners
from ..numerics.states import State
from .instrument import Instrument


@dataclass(frozen=True, slots=True)
class MeasurementOutcome:
    """An instrument label, Born probability, and normalized surviving state.

    Zero probability leaves no state. A complete contraction returns the unit scalar.
    """
    outcome: Hashable
    probability: float
    state: State | Scalar | None


def _execution_for(state, instrument, backend, device, precision):
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    if not isinstance(state, (Ket, DensityOperator, Scalar)):
        raise TypeError("expected a Ket, DensityOperator or unit scalar state")
    owners = storage_owners(state._expression)
    if instrument._native.has_resident:
        owners = owners | frozenset(_core.instrument_storage_info(instrument._native)[0])
    return execution(backend, device=device, precision=precision,
                     owners=owners)


def _value(value):
    if value.expression is None:
        return None
    expression = wrap_expression(value.expression)
    if value.positive and expression._native.linear_kind != 3:
        return density_expression(expression, positive_by_construction=True)
    return from_node(expression)


def measurement_outcomes(state: State | Scalar, instrument: Instrument, *, backend=None, device=None,
                         precision=None) -> tuple[MeasurementOutcome, ...]:
    """Return probabilities and conditioned states; impossible outcomes have no state."""
    exe = _execution_for(state, instrument, backend, device, precision)
    outcomes = _core.measurement_outcomes_native(
        exe._native, state._expression._native, instrument._native, isinstance(state, Ket),
        getattr(state, "_positive_by_construction", False))
    return tuple(MeasurementOutcome(label, outcome.probability, _value(outcome.value))
                 for label, outcome in zip(instrument._labels, outcomes, strict=True))


def measure(state: State | Scalar, instrument: Instrument, *, rng=None, backend=None, device=None,
            precision=None) -> tuple[Hashable, State | Scalar | None]:
    """Sample one ordered outcome from the continuing random stream."""
    if rng is not None and not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide random()")
    exe = _execution_for(state, instrument, backend, device, precision)
    index, result = _core.measure_native(
        exe._native, state._expression._native, instrument._native, isinstance(state, Ket),
        getattr(state, "_positive_by_construction", False),
        None if rng is None else lambda: uniform(rng))
    return instrument._labels[index], _value(result)
