"""Public state checks and scalar observations delegated to the Native core."""

from __future__ import annotations

from .. import _core
from ..algebra.linear import Bra, Ket, Operator, Scalar, SpaceError, from_native
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator
from .lowering import execution_for

State = Ket | DensityOperator


def norm(state: Ket | Bra, *, backend=None, device=None, precision=None) -> float:
    """The Hilbert norm of a ket or bra; no operator norm is inferred."""
    if not isinstance(state, (Ket, Bra)):
        raise TypeError("norm requires a Ket or Bra")
    native = state._native_expression
    exe = execution_for(native, backend=backend, device=device, precision=precision)
    return _core.norm_expression(exe._native, native)


def normalize(state: Ket | Bra | DensityOperator, *, backend=None, device=None, precision=None):
    """Explicitly divide a vector by its norm or a density by its positive trace.

    Zero and nonfinite inputs are rejected. Density positivity is checked at
    the selected numerical precision unless established by its construction.
    """
    if not isinstance(state, (Ket, Bra, DensityOperator)):
        raise TypeError("normalize requires a Ket, Bra, or DensityOperator")
    native = state._native_expression
    exe = execution_for(native, backend=backend, device=device, precision=precision)
    return from_native(_core.normalize_expression(exe._native, native))


def validated_state_buffer(expr, exe):
    return _core.validated_buffer(exe._native, expr._native)


def state_data(state, exe, *, preserve=False):
    """Adapt validated Native storage for an external backend or array consumer."""
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    from .resident import _plain

    values = _core.state_resident(exe._native, state._native_expression, isinstance(state, Ket),
                                  getattr(state, "_positive_by_construction", False))
    return _plain(values) if preserve else values.materialize(exe)


def density_diagnostics(state: DensityOperator, *, backend=None, device=None,
                        precision=None) -> dict[str, complex | float]:
    """Inspect a density including the minimum eigenvalue of its Hermitian part."""
    if not isinstance(state, DensityOperator):
        raise TypeError("density_diagnostics requires a DensityOperator")
    native = state._native_expression
    exe = execution_for(native, backend=backend, device=device, precision=precision)
    return _core.density_diagnostics(exe._native, native)


def trace(op: Operator | Scalar, *, space: Space | None = None, backend=None, device=None,
          precision=None) -> complex:
    if not isinstance(op, (Operator, Scalar)):
        raise SpaceError("trace requires an endomorphism")
    if space is not None and not isinstance(space, Space):
        raise SpaceError("trace space must be a declared physical space")
    native = op._native_expression
    exe = execution_for(native, backend=backend, device=device, precision=precision)
    return _core.trace_expression(exe._native, native,
                                  _core.MathSpace() if space is None else space._native)


def expectation(state: State, op: Operator | Scalar, *, backend=None, device=None,
                precision=None) -> complex:
    if not isinstance(op, (Operator, Scalar)):
        raise SpaceError("observable must be an endomorphism")
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator")
    state_native, op_native = state._native_expression, op._native_expression
    exe = execution_for(state_native, op_native, backend=backend, device=device,
                        precision=precision)
    return _core.expectation_expression(exe._native, state_native,
                                        op_native, isinstance(state, Ket),
                                        getattr(state, "_positive_by_construction", False))
