"""Validate external states and inspect numerical state properties."""

from __future__ import annotations

from weakref import WeakKeyDictionary

from ..algebra.linear import Ket, Operator, Scalar, SpaceError
from ..algebra.placement import place_square, resolve_ambient
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator
from .lowering import changed_precision, execution_for, lowerer, single_history

State = Ket | DensityOperator
_validated = WeakKeyDictionary()


def validated_state_buffer(expr, exe):
    return expr.operation == "buffer" and expr.args[2] and expr.args[0].precision == exe.precision


def state_data(state, exe, *, preserve=False):
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    from .resident import resident_data, validate

    value = resident_data(state._expression, exe) if preserve else lowerer(exe)(state._expression)
    expr = state._expression
    if validated_state_buffer(expr, exe):
        return value
    pure = isinstance(state, Ket)
    if pure or exe not in _validated.get(state, ()):
        positivity = not pure and (not state._positive_by_construction or changed_precision(expr, exe))
        validate(value, pure, positivity,
                 exe.state_tolerance(state.space.dim, single_history=single_history(expr)), exe)
        if not pure:
            _validated.setdefault(state, set()).add(exe)
    return value


def density_diagnostics(state: DensityOperator, *, backend=None, device=None,
                        precision=None) -> dict[str, complex | float]:
    """Inspect a density including the minimum eigenvalue of its Hermitian part."""
    if not isinstance(state, DensityOperator):
        raise TypeError("density_diagnostics requires a DensityOperator")
    exe = execution_for(state._expression, backend=backend, device=device, precision=precision)
    r = exe.runtime
    value = lowerer(exe)(state._expression)
    dual = r.transform(value, True, True)
    return {
        "trace": r.trace(value),
        "hermiticity_error": r.max_abs(r.linear([value, dual], [1, -1])),
        "minimum_eigenvalue": r.lowest_eigenvalue(r.linear([value, dual], [0.5, 0.5])),
    }


def trace(op: Operator | Scalar, *, space: Space | None = None, backend=None, device=None, precision=None) -> complex:
    if not isinstance(op, (Operator, Scalar)):
        raise SpaceError("trace requires an endomorphism")
    expr = resolve_ambient(op._expression) if space is None else place_square(op._expression, space)
    if expr.source != expr.target:
        raise SpaceError("trace requires an endomorphism")
    exe = execution_for(expr, backend=backend, device=device, precision=precision)
    from .factor_states import factor_trace
    from .resident import resident_data, trace_data

    factored = factor_trace(expr, exe)
    if factored is not None:
        return factored
    return trace_data(resident_data(expr, exe), exe)


def expectation(state: State, op: Operator | Scalar, *, backend=None, device=None, precision=None) -> complex:
    if not isinstance(op, (Operator, Scalar)):
        raise SpaceError("observable must be an endomorphism")
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator")
    expr = place_square(op._expression, state.space)
    exe = execution_for(state._expression, expr, backend=backend, device=device, precision=precision)
    from .factor_states import factor_action, factor_inner, factor_trace, product_terms, validate_products

    view = product_terms(state._expression)
    if view is not None and view.profitable() and validate_products(view, state, exe):
        acted = factor_action(expr, state._expression, exe)
        if acted is not None:
            value = (factor_inner(state._expression, acted._expression, exe) if isinstance(state, Ket) else
                     factor_trace(acted._expression, exe))
            if value is not None:
                return value
    lower = lowerer(exe)
    from .resident import apply_left, inner, trace_data

    value = state_data(state, exe, preserve=True)
    if isinstance(state, Ket):
        return inner(value, apply_left(expr, value, exe), exe)
    return trace_data(apply_left(expr, value, exe), exe)
