"""Numerical application and sampling of quantum instruments."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice

import numpy as np
from scipy.sparse import csr_array, eye_array, hstack

from ..algebra.expression import Expression
from ..algebra.linear import Ket, SpaceError
from ..algebra.placement import tensor_axes
from ..numerics.coordinates import Lowerer, ket
from ..numerics.states import STATE_TOL, State, density_from_array, norm2, state_coordinates
from .instrument import Instrument, place_instrument


@lru_cache(maxsize=128)
def _compile_kraus(expressions: tuple[Expression, ...]) -> tuple[csr_array, ...]:
    lower = Lowerer()
    matrices = tuple(lower(expr).copy() for expr in expressions)
    dim = matrices[0].shape[1]
    effect = csr_array((dim, dim), dtype=complex)
    for a in matrices:
        for buffer in (a.data, a.indices, a.indptr):
            buffer.flags.writeable = False
        effect += a.conj().T @ a
    delta = effect - eye_array(dim, dtype=complex, format="csr")
    if not np.max(np.abs(delta.data), initial=0) <= 1e-10:
        raise ValueError("incomplete instrument: the sum of K^dagger K must equal identity")
    return matrices


@dataclass(frozen=True, slots=True)
class MeasurementOutcome:
    outcome: Hashable
    probability: float
    state: State | None


def _measurement_input(state: State, instrument: Instrument):
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    lower = Lowerer()
    coords = state_coordinates(state, lower)
    bound = place_instrument(instrument, state.space)
    return coords, bound, lower


def _weights(coords, instrument, local, lower, *, is_ket):
    # The flat order is unchanged by refinement, so it shares the compiled Kraus terms.
    expressions = tuple(k.expression for group in instrument.outcomes.values() for k in group)
    if is_ket:
        check = expressions
        if local.source is not None and local is not instrument:
            try:
                tensor_axes(local.source, instrument.source, exact=local.source != local.target)
            except SpaceError:
                pass
            else:
                # Tensor identities preserve completeness; a zero lift into
                # a larger direct sum does not.
                check = tuple(k.expression for group in local.outcomes.values() for k in group)
        _compile_kraus(check)
        matrices = iter(expressions)
    else:
        matrices = iter(_compile_kraus(expressions))
    # For a ket, keep K psi vectors until a conditional density is requested.
    entries = []
    for key, group in instrument.outcomes.items():
        ops = islice(matrices, len(group))
        if is_ket:
            values = tuple(csr_array(lower.apply(k, coords)) for k in ops)
            p = sum(norm2(v) for v in values)
        else:
            dim = 1 if instrument.target is None else instrument.target.dim
            rho = csr_array((dim, dim), dtype=complex)
            for k in ops:
                rho += k @ coords @ k.conj().T
            value = rho.diagonal().sum()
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
    if probability == 0 or space is None:
        return None
    if isinstance(values, tuple):
        if len(values) == 1:
            return ket(space, values[0].toarray()[:, 0] / np.sqrt(probability))
        vectors = hstack(values, format="csr")
        values = vectors @ vectors.conj().T
    return density_from_array(values / probability, space)


def measurement_outcomes(state: State, instrument: Instrument) -> tuple[MeasurementOutcome, ...]:
    """Get probabilities and conditional states (None if impossible or fully destructive).

    Kraus terms within an outcome are summed incoherently. Use instrument.refine()
    to get separate results for individual terms.
    """
    coords, bound, lower = _measurement_input(state, instrument)
    return tuple(MeasurementOutcome(key, p, _conditioned(values, p, bound.target))
                 for key, p, values in _weights(coords, bound, instrument, lower, is_ket=isinstance(state, Ket)))


def measure(state: State, instrument: Instrument, *, rng: np.random.Generator) -> tuple[Hashable, State | None]:
    """Draw an outcome and return its conditional state without sampling within it."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("measure requires a NumPy Generator")
    coords, bound, lower = _measurement_input(state, instrument)
    entries = _weights(coords, bound, instrument, lower, is_ket=isinstance(state, Ket))
    p = np.array([p for _, p, _ in entries])
    key, weight, values = entries[rng.choice(len(entries), p=p / p.sum())]
    return key, _conditioned(values, weight, bound.target)
