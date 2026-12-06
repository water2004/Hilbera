"""Validate external states and inspect numerical state properties."""

from __future__ import annotations

from weakref import WeakKeyDictionary

from ..algebra.linear import Ket, Operator, SpaceError
from ..algebra.placement import place_square, resolve_ambient
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator
from .execution import execution
from .lowering import lowerer

State = Ket | DensityOperator
_validated = WeakKeyDictionary()


def state_data(state, exe):
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    value = lowerer(exe)(state.expression)
    if state.expression.operation == "buffer" and state.expression.args[2]:
        return value
    pure = isinstance(state, Ket)
    if pure or exe not in _validated.get(state, ()):
        exe.runtime.validate(value, pure, not pure and not state.positive_by_construction,
                             exe.state_tolerance(state.space.dim))
        if not pure:
            _validated.setdefault(state, set()).add(exe)
    return value


def density_diagnostics(state: DensityOperator) -> dict[str, complex | float]:
    """Inspect a density including the minimum eigenvalue of its Hermitian part."""
    if not isinstance(state, DensityOperator):
        raise TypeError("density_diagnostics requires a DensityOperator")
    exe = execution()
    r = exe.runtime
    value = lowerer(exe)(state.expression)
    dual = r.transform(value, True, True)
    return {
        "trace": r.trace(value),
        "hermiticity_error": r.max_abs(r.linear([value, dual], [1, -1])),
        "minimum_eigenvalue": r.lowest_eigenvalue(r.linear([value, dual], [0.5, 0.5])),
    }


def trace(op: Operator, *, space: Space | None = None) -> complex:
    if not isinstance(op, Operator):
        raise SpaceError("trace requires an endomorphism")
    expr = resolve_ambient(op.expression) if space is None else place_square(op.expression, space)
    if expr.source != expr.target:
        raise SpaceError("trace requires an endomorphism")
    exe = execution()
    return exe.runtime.trace(lowerer(exe)(expr))


def expectation(state: State, op: Operator) -> complex:
    if not isinstance(op, Operator):
        raise SpaceError("observable must be an endomorphism")
    exe = execution()
    lower = lowerer(exe)
    value = state_data(state, exe)
    expr = place_square(op.expression, state.space)
    if isinstance(state, Ket):
        return exe.runtime.dot(value, lower.apply(expr, value))
    return exe.runtime.dot(exe.runtime.transform(value, True, True), lower(expr))
