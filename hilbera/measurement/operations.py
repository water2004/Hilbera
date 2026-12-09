"""Compute Kraus probabilities and conditional states on the selected device."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, isfinite, sqrt

from ..algebra.linear import Ket, Scalar, _scalar
from ..algebra.space_base import UNIT
from ..algebra.spaces import factors
from ..algebra.states import DensityOperator, density, density_expression
from ..numerics.basis_order import ket_permutation
from ..numerics.execution import execution, uniform
from ..numerics.lowering import lowerer, numeric_value, single_history, storage_owners
from ..numerics.operator_action import native_actions
from ..numerics.density_coordinates import grouped_density, grouped_projector_index, ungrouped_density
from ..numerics.states import State, state_data
from ..numerics.support import ket_support, kraus_support, projector_support, support
from .channels import trace_preserving
from .instrument import Instrument, kraus_tensor_factors, place_instrument


@dataclass(frozen=True, slots=True)
class MeasurementOutcome:
    """An instrument label, Born probability, and normalized surviving state.

    Zero probability leaves no state. A complete contraction returns the unit scalar.
    """
    outcome: Hashable
    probability: float
    state: State | Scalar | None


@lru_cache(maxsize=32)
def _compile(instrument, exe, spectators=1):
    from .._core import Measurement

    lower = lowerer(exe)
    dim = instrument.source.dim
    single = _instrument_storage(instrument)[1]
    tolerance = exe.state_tolerance(dim, single_history=single)
    operators = tuple(k for group in instrument.outcomes.values() for k in group)
    # Native completeness verification already multiplies dense input slices.
    # Seek a sparse Gram proof for structured operands before applying K†K.
    valid = None
    if all(k._expression.operation not in ("array", "buffer") for k in operators):
        valid = trace_preserving(operators, lower, dim, tolerance if exe.fp32 or single else 1e-10)
    if valid is False:
        raise ValueError("incomplete instrument: the sum of K^dagger K must equal identity")
    prepare = native_actions(lower, columns=spectators)
    groups = [[prepare(k._expression) for k in group] for group in instrument.outcomes.values()]
    return Measurement(exe.runtime, groups, tolerance, spectators, valid is True)


@lru_cache(maxsize=64)
def _instrument_storage(instrument):
    terms = tuple(k._expression for group in instrument.outcomes.values() for k in group)
    return storage_owners(*terms), single_history(*terms)


def _prepared(state, instrument, backend, device, precision):
    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    if not isinstance(state, (Ket, DensityOperator, Scalar)):
        raise TypeError("expected a Ket, DensityOperator or unit scalar state")
    input_support = support(state._expression)
    owners, single = _instrument_storage(instrument)
    exe = execution(backend, device=device, precision=precision, owners=owners | storage_owners(state._expression))
    if isinstance(state, Scalar):
        coords = lowerer(exe)(state._expression)
        exe.runtime.validate(coords, False, True, exe.state_tolerance(1))
    else:
        coords = state_data(state, exe)
    single = single or single_history(state._expression)
    space = UNIT if isinstance(state, Scalar) else state.space
    placed = place_instrument(instrument, space)
    geometry = kraus_tensor_factors(instrument.source, instrument.target, space, placed.target)
    spectators = space.dim // instrument.source.dim if geometry is not None else 1
    if spectators == 1:
        return coords, placed, exe, _compile(placed, exe), None, single, input_support
    axes, output_axes = geometry
    if isinstance(state, Ket):
        if _trailing_axes(space, axes):
            coords = coords.view(instrument.source.dim, spectators)
        else:
            gather, _, active, rest = ket_permutation(exe, space, axes)
            coords = exe.runtime.gather(coords, gather, active, rest)
    else:
        coords = grouped_density(exe, coords.view(space.dim**2, 1), space, axes)
    return coords, placed, exe, _compile(instrument, exe, spectators), output_axes, single, input_support


def _trailing_axes(space, axes):
    count = len(factors(space))
    return axes == tuple(range(count - len(axes), count))


def _conditional(values, pure, target, exe, axes, input_pure, prepared, single, group, input_support):
    if target is UNIT:
        return _scalar(1)
    if axes is not None:
        r, d = exe.runtime, target.dim
        if not axes:
            values = values.view(d, 1) if pure else values.view(d, d)
        elif pure and _trailing_axes(target, axes):
            values = values.view(d, 1)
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
        prepared.validate_mixed(values, exe.state_tolerance(target.dim, single_history=single))
    expressions = tuple(operator._expression for operator in group)
    if pure:
        output_support = ket_support(expressions[0], input_support) if input_pure and len(group) == 1 else None
    else:
        density_support = projector_support(input_support, expressions[0].source.dim) if input_pure else input_support
        output_support = kraus_support(expressions, density_support)
    return numeric_value(values, exe, UNIT if pure else target, target, normalized=True, positive=not pure,
                         single_history=single, support=output_support)


def _exact_branches(state, instrument, backend, device, precision):
    """Use the same instrument on exact resident coordinates or product terms.

    Only amplitude application and contraction differ from the array path.
    Completeness and outcome sampling remain the existing native operations.
    """
    from ..numerics.factor_states import (factor_action, factor_inner, factor_kraus,
                                         factor_trace, product_terms, validate_products)
    from ..numerics.resident import (CoordinateData, apply_left, inner, kraus_data,
                                    resident_data, trace_data)

    if not isinstance(instrument, Instrument):
        raise TypeError("expected an Instrument")
    if not isinstance(state, (Ket, DensityOperator)):
        return None
    owners, single = _instrument_storage(instrument)
    exe = execution(backend, device=device, precision=precision, owners=owners | storage_owners(state._expression))
    expr, pure = state._expression, isinstance(state, Ket)
    view = product_terms(expr)
    factored = view is not None and view.profitable(gram=pure)
    if factored:
        if not validate_products(view, state, exe):
            return None
        values = None
    else:
        values = state_data(state, exe, preserve=True)
        if not isinstance(values, CoordinateData):
            return None
    placed = place_instrument(instrument, state.space)
    geometry = kraus_tensor_factors(instrument.source, instrument.target, state.space, placed.target)
    prepared = _compile(instrument if geometry is not None else placed, exe)
    single = single or single_history(expr)
    tolerance = exe.state_tolerance(state.space.dim, single_history=single)
    branches = []
    for group in placed.outcomes.values():
        expressions = tuple(operator._expression for operator in group)
        outputs = []
        if pure:
            for amplitude in expressions:
                if factored:
                    output = factor_action(amplitude, expr, exe)
                    if output is None:
                        return None
                    weight = factor_inner(output._expression, output._expression, exe)
                    if weight is None:
                        payload = resident_data(output._expression, exe)
                        weight = inner(payload, payload, exe)
                else:
                    payload = apply_left(amplitude, values, exe)
                    weight = inner(payload, payload, exe)
                    output = numeric_value(payload, exe, UNIT, placed.target, single_history=single)
                if not isfinite(abs(weight)) or weight.real < 0 or abs(weight.imag) > tolerance:
                    raise ValueError("invalid measurement probability")
                outputs.append((output, weight.real))
            probability = fsum(weight for _, weight in outputs)
        else:
            if factored:
                output = factor_kraus(expr, expressions, exe)
                if output is None:
                    return None
                weight = factor_trace(output._expression, exe)
                if weight is None:
                    weight = trace_data(resident_data(output._expression, exe), exe)
            else:
                payload = kraus_data(expressions, values, exe)
                if payload is None:
                    return None
                weight = trace_data(payload, exe)
                output = numeric_value(payload, exe, placed.target, placed.target, single_history=single)
            if not isfinite(abs(weight)) or abs(weight.imag) > tolerance or weight.real < -tolerance:
                raise ValueError("invalid measurement probability")
            probability = max(weight.real, 0.)
            outputs.append((output, probability))
        branches.append((probability, outputs))
    if abs(fsum(p for p, _ in branches) - 1) > tolerance:
        raise ValueError("measurement probabilities do not sum to one")
    return branches, placed, exe, prepared, pure, factored, single, tolerance


def _exact_condition(branch, target, exe, prepared, input_pure, factored, single):
    from ..numerics.factor_states import factor_normalized, product_terms, validate_products
    from ..numerics.resident import (CoordinateData, dense, linear, projector, resident_data,
                                    scaled, validate_conditioned)

    probability, outputs = branch
    if not probability:
        return None
    if target is UNIT:
        return _scalar(1)
    scale = 1 / (sqrt(probability) if input_pure else probability)
    normalized_outputs = []
    for output, _ in outputs:
        if factored:
            result = factor_normalized(output, probability, exe, positive=not input_pure)
        else:
            values = resident_data(output._expression, exe)
            # Match native rare-branch conditioning: amplitudes are scaled
            # before a coarse density is formed, and no fp32 coefficient overflows.
            if exe.fp32 and scale > 3.4028234663852886e38:
                values = scaled(scaled(values, sqrt(scale), exe), sqrt(scale), exe)
            else:
                values = scaled(values, scale, exe)
            result = numeric_value(values, exe, UNIT if input_pure else target, target,
                                   normalized=not input_pure or len(outputs) == 1,
                                   positive=not input_pure, single_history=single)
        normalized_outputs.append(result)
    if input_pure and len(outputs) == 1:
        return normalized_outputs[0]
    if input_pure:
        if factored:
            result = density(normalized_outputs[0])
            for output in normalized_outputs[1:]:
                result = result + density(output)
            return density_expression(result._expression, positive_by_construction=True)
        values = [projector(resident_data(output._expression, exe), exe) for output in normalized_outputs]
        return numeric_value(linear(values, [1] * len(values), exe), exe, target, target,
                             normalized=True, positive=True, single_history=single)
    result = normalized_outputs[0]
    tolerance = exe.state_tolerance(target.dim, single_history=single)
    if factored:
        untrusted = density_expression(result._expression)
        view = product_terms(result._expression)
        if view is not None and validate_products(view, untrusted, exe):
            return result
    validate_conditioned(resident_data(result._expression, exe), tolerance, exe, prepared)
    return result


def measurement_outcomes(state: State | Scalar, instrument: Instrument, *, backend=None, device=None,
                         precision=None) -> tuple[MeasurementOutcome, ...]:
    """Return probabilities and conditioned states; impossible outcomes have no state."""
    exact = _exact_branches(state, instrument, backend, device, precision)
    if exact is not None:
        branches, placed, exe, prepared, pure, factored, single, _ = exact
        return tuple(MeasurementOutcome(label, branch[0],
            _exact_condition(branch, placed.target, exe, prepared, pure, factored, single))
            for label, branch in zip(placed.outcomes, branches, strict=True))
    coords, instrument, exe, prepared, axes, single, input_support = _prepared(state, instrument, backend, device, precision)
    input_pure = isinstance(state, Ket)
    numerical = prepared.outcomes(coords, input_pure, exe.state_tolerance(1 if isinstance(state, Scalar) else state.space.dim, single_history=single))
    return tuple(
        MeasurementOutcome(key, p, _conditional(a, pure, instrument.target, exe, axes, input_pure, prepared,
                                                single, instrument.outcomes[key], input_support) if p else None)
        for key, (p, a, pure) in zip(instrument.outcomes, numerical, strict=True)
    )


def measure(state: State | Scalar, instrument: Instrument, *, rng=None, backend=None, device=None,
            precision=None) -> tuple[Hashable, State | Scalar | None]:
    """Sample an outcome from the continuing stream; do not refine it implicitly."""
    if rng is not None and not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide random()")
    exact = _exact_branches(state, instrument, backend, device, precision)
    if exact is not None:
        from .._core import sample_outcome

        branches, placed, exe, prepared, pure, factored, single, tolerance = exact
        draw = -1 if rng is None else uniform(rng)
        index = sample_outcome(exe.runtime, [p for p, _ in branches], draw, tolerance)
        return tuple(placed.outcomes)[index], _exact_condition(branches[index], placed.target, exe,
                                                              prepared, pure, factored, single)
    coords, instrument, exe, prepared, axes, single, input_support = _prepared(state, instrument, backend, device, precision)
    draw = -1 if rng is None else uniform(rng)
    input_pure = isinstance(state, Ket)
    index, value, pure = prepared.sample(coords, input_pure, draw,
                                         exe.state_tolerance(1 if isinstance(state, Scalar) else state.space.dim, single_history=single))
    outcome = tuple(instrument.outcomes)[index]
    return outcome, _conditional(value, pure, instrument.target, exe, axes, input_pure, prepared, single,
                                 instrument.outcomes[outcome], input_support)
