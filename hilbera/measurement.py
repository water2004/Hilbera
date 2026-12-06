"""Quantum instruments with no assumptions about how their outcomes are used."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_array, eye_array

from .algebra import Operator, Space, SpaceError, ket
from .lowering import Lowerer
from .states import STATE_TOL, State, density_from_array, norm2, state_array


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Instrument:
    source: Space
    target: Space
    outcomes: Mapping[Hashable, tuple[Operator, ...]]
    _matrices: tuple[tuple[Hashable, tuple[csr_array, ...]], ...] = field(repr=False)

    def __init__(self, outcomes: Mapping[Hashable, Iterable[Operator]]):
        ops = {key: tuple(value) for key, value in outcomes.items()}
        if not ops or any(not group for group in ops.values()):
            raise ValueError("each instrument outcome must have at least one Kraus operator")
        first = next(iter(ops.values()))[0]
        if not isinstance(first, Operator):
            raise TypeError("Kraus operators must be Operator objects")
        source, target = first.source, first.target
        lower = Lowerer()
        effect = csr_array((source.dim, source.dim), dtype=complex)
        matrices = []
        for key, group in ops.items():
            terms = []
            for k in group:
                if not isinstance(k, Operator) or k.source != source or k.target != target:
                    raise SpaceError("Kraus operators must share a source and target space")
                a = lower(k.expression)
                terms.append(a)
                effect += a.conj().T @ a
            matrices.append((key, tuple(terms)))
        delta = effect - eye_array(source.dim, dtype=complex)
        if np.max(np.abs(delta.data), initial=0) > 1e-10:
            raise ValueError("incomplete instrument: the sum of K^dagger K must equal identity")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "outcomes", MappingProxyType(ops))
        object.__setattr__(self, "_matrices", tuple(matrices))


@dataclass(frozen=True, slots=True)
class MeasurementOutcome:
    outcome: Hashable
    probability: float
    state: State | None


def _measurement_input(state: State, instrument: Instrument):
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    coords = state_array(state, Lowerer())
    if state.space != instrument.source:
        raise SpaceError("instrument does not act on the state space")
    return coords


def _weights(coords, instrument):
    # For a ket, keep K psi vectors until a conditional density is requested.
    entries = []
    for key, ops in instrument._matrices:
        if coords.ndim == 1:
            values = tuple(k @ coords for k in ops)
            p = sum(norm2(v) for v in values)
        else:
            rho = np.zeros((instrument.target.dim, instrument.target.dim), complex)
            for k in ops:
                k_rho = k @ coords
                rho += (k.conj() @ k_rho.T).T
            value = np.trace(rho)
            if abs(value.imag) > STATE_TOL:
                raise ValueError("invalid measurement probability")
            p, values = float(value.real), rho
        if not np.isfinite(p) or p < -STATE_TOL:
            raise ValueError("invalid measurement probability")
        entries.append((key, max(0.0, p), values))
    if abs(sum(p for _, p, _ in entries) - 1) > STATE_TOL:
        raise ValueError("measurement probabilities do not sum to one")
    return entries


def _conditioned(values, probability, space):
    if probability == 0:
        return None
    if isinstance(values, tuple):
        if len(values) == 1:
            return ket(space, values[0] / np.sqrt(probability))
        vectors = np.column_stack(values)
        values = vectors @ vectors.conj().T
    return density_from_array(values / probability, space)


def measurement_outcomes(state: State, instrument: Instrument) -> tuple[MeasurementOutcome, ...]:
    """Get every probability and conditional state; impossible outcomes have state=None."""
    coords = _measurement_input(state, instrument)
    return tuple(MeasurementOutcome(key, p, _conditioned(values, p, instrument.target))
                 for key, p, values in _weights(coords, instrument))


def measure(state: State, instrument: Instrument, *, rng: np.random.Generator) -> tuple[Hashable, State]:
    """Draw one result and return its conditional state, with no subsequent operation."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("measure requires a NumPy Generator")
    entries = _weights(_measurement_input(state, instrument), instrument)
    p = np.array([p for _, p, _ in entries])
    key, weight, values = entries[rng.choice(len(entries), p=p / p.sum())]
    return key, _conditioned(values, weight, instrument.target)
