"""Native eigendecompositions preserving physical endpoints and exact factors."""

from __future__ import annotations

from .. import _core
from ..algebra.linear import Operator, SpaceError, from_native
from ..algebra.spaces import Space
from .lowering import execution_for


def _eigenpairs(op, space, backend, device, precision, hermitian):
    if not isinstance(op, Operator):
        raise TypeError("eigendecomposition requires an Operator")
    if space is not None and not isinstance(space, Space):
        raise SpaceError("eigendecomposition space must be a declared physical space")
    native = op._native_expression
    exe = execution_for(native, backend=backend, device=device, precision=precision)
    result = _core.eigendecomposition(exe._native, native,
                                     _core.MathSpace() if space is None else space._native,
                                     hermitian)
    values = tuple(value.real if hermitian else value for value in result.values)
    return values, tuple(from_native(state) for state in result.states)


def eigh(op: Operator, *, space: Space | None = None, backend=None, device=None, precision=None):
    """Return ascending real eigenvalues and normalized physical Kets.

    Hermiticity is numerically validated in the selected precision. Accepted
    rounding-sized defects use the Hermitian part and residuals are checked
    against the original operator. Exact independent factors and reducing blocks
    are retained; no numerical near-degeneracy is used to alter their structure.
    Eigenvector phases and the basis within a degenerate eigenspace are not unique.
    Freeze a time-dependent expression with ``at_time`` before this operation.
    """
    return _eigenpairs(op, space, backend, device, precision, True)


def eig(op: Operator, *, space: Space | None = None, backend=None, device=None, precision=None):
    """Return complex eigenvalues and normalized right eigenvectors as Kets.

    Values are ordered lexicographically by real and imaginary parts. The Kets
    need not be orthogonal or linearly independent: a defective operator has no
    complete eigenbasis. Small backward residuals do not certify small forward
    errors for a nonnormal operator. No pseudoinverse or orthogonalization is
    applied. Runtime support for a general numerical eigensolver is required.
    """
    return _eigenpairs(op, space, backend, device, precision, False)
