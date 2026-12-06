"""Compute Kraus probabilities and conditional states on the selected device."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from functools import lru_cache

from ..algebra.linear import Ket
from ..numerics.execution import execution, uniform
from ..numerics.lowering import lowerer, numeric_value
from ..numerics.states import State, state_data
from .instrument import Instrument, place_instrument


@dataclass(frozen=True, slots=True)
class MeasurementOutcome:
    outcome: Hashable
    probability: float
    state: State | None


@lru_cache(maxsize=32)
def _compile(instrument, exe):
    from .._core import Measurement

    lower = lowerer(exe)
    groups = [[lower(k.expression) for k in group] for group in instrument.outcomes.values()]
    return Measurement(exe.runtime, groups, exe.state_tolerance(instrument.source.dim))


def _prepared(state, instrument):
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    exe = execution()
    coords = state_data(state, exe)
    instrument = place_instrument(instrument, state.space)
    return coords, instrument, exe, _compile(instrument, exe)


def _conditional(values, pure, target, exe):
    if target is None:
        return None
    return numeric_value(values, exe, None if pure else target, target, normalized=True, positive=not pure)


def measurement_outcomes(state: State, instrument: Instrument) -> tuple[MeasurementOutcome, ...]:
    """Return probabilities and conditioned states; impossible outcomes have no state."""
    coords, instrument, exe, prepared = _prepared(state, instrument)
    numerical = prepared.outcomes(coords, isinstance(state, Ket))
    return tuple(MeasurementOutcome(key, p, _conditional(a, pure, instrument.target, exe) if p else None)
                 for key, (p, a, pure) in zip(instrument.outcomes, numerical, strict=True))


def measure(state: State, instrument: Instrument, *, rng=None) -> tuple[Hashable, State | None]:
    """Sample an outcome from the continuing stream; do not refine it implicitly."""
    if rng is not None and not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide random()")
    coords, instrument, exe, prepared = _prepared(state, instrument)
    draw = -1 if rng is None else uniform(rng)
    index, value, pure = prepared.sample(coords, isinstance(state, Ket), draw)
    return tuple(instrument.outcomes)[index], _conditional(value, pure, instrument.target, exe)
