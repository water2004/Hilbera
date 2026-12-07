"""Compute Kraus probabilities and conditional states on the selected device."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from functools import lru_cache

from ..algebra.linear import Ket
from ..numerics.basis_order import ket_permutation
from ..numerics.execution import execution, uniform
from ..numerics.lowering import lowerer, numeric_value
from ..numerics.operator_action import DENSE_DIM, native_actions
from ..numerics.operator_space import grouped_density, grouped_projector_index, ungrouped_density
from ..numerics.states import State, state_data
from .channels import trace_preserving
from .instrument import Instrument, kraus_tensor_factors, place_instrument


@dataclass(frozen=True, slots=True)
class MeasurementOutcome:
    outcome: Hashable
    probability: float
    state: State | None


@lru_cache(maxsize=32)
def _compile(instrument, exe, spectators=1):
    from .._core import Measurement

    lower = lowerer(exe)
    dim = instrument.source.dim
    tolerance = exe.state_tolerance(dim)
    valid = (trace_preserving((k for g in instrument.outcomes.values() for k in g), lower, dim,
                              tolerance if exe.fp32 else 1e-10) if dim > DENSE_DIM else None)
    if valid is False:
        raise ValueError("incomplete instrument: the sum of K^dagger K must equal identity")
    prepare = native_actions(lower)
    groups = [[prepare(k.expression) for k in group] for group in instrument.outcomes.values()]
    return Measurement(exe.runtime, groups, tolerance, spectators, valid is True)


def _prepared(state, instrument):
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    exe = execution()
    coords = state_data(state, exe)
    placed = place_instrument(instrument, state.space)
    geometry = kraus_tensor_factors(instrument.source, instrument.target, state.space)
    spectators = state.space.dim // instrument.source.dim if geometry is not None else 1
    if spectators == 1:
        return coords, placed, exe, _compile(placed, exe), None
    axes, output_axes = geometry
    if isinstance(state, Ket):
        gather, _, active, rest = ket_permutation(exe, state.space, axes)
        coords = exe.runtime.gather(coords, gather, active, rest)
    else:
        coords = grouped_density(exe, coords.view(state.space.dim**2, 1), state.space, axes)
    return coords, placed, exe, _compile(instrument, exe, spectators), output_axes


def _conditional(values, pure, target, exe, axes, input_pure, prepared):
    if target is None:
        return None
    if axes is not None:
        r, d = exe.runtime, target.dim
        if not axes:
            values = values.view(d, 1) if pure else values.view(d, d)
        elif pure:
            _, restore, _, _ = ket_permutation(exe, target, axes)
            values = r.gather(values, restore, d, 1)
        elif input_pure:
            values = r.gather(values, grouped_projector_index(exe, target, axes), d, d)
        else:
            values = ungrouped_density(exe, values, target, axes, 1).view(d, d)
    # A ket's coarse result is a Gram matrix. A mixed input is only
    # numerically positive, and conditioning can amplify its small defects.
    if not input_pure:
        prepared.validate_mixed(values, exe.state_tolerance(target.dim))
    return numeric_value(values, exe, None if pure else target, target, normalized=True, positive=not pure)


def measurement_outcomes(state: State, instrument: Instrument) -> tuple[MeasurementOutcome, ...]:
    """Return probabilities and conditioned states; impossible outcomes have no state."""
    coords, instrument, exe, prepared, axes = _prepared(state, instrument)
    input_pure = isinstance(state, Ket)
    numerical = prepared.outcomes(coords, input_pure)
    return tuple(
        MeasurementOutcome(key, p, _conditional(a, pure, instrument.target, exe, axes, input_pure, prepared) if p else None)
        for key, (p, a, pure) in zip(instrument.outcomes, numerical, strict=True)
    )


def measure(state: State, instrument: Instrument, *, rng=None) -> tuple[Hashable, State | None]:
    """Sample an outcome from the continuing stream; do not refine it implicitly."""
    if rng is not None and not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide random()")
    coords, instrument, exe, prepared, axes = _prepared(state, instrument)
    draw = -1 if rng is None else uniform(rng)
    input_pure = isinstance(state, Ket)
    index, value, pure = prepared.sample(coords, input_pure, draw)
    return tuple(instrument.outcomes)[index], _conditional(value, pure, instrument.target, exe, axes, input_pure, prepared)
