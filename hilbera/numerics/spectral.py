"""Native eigendecompositions preserving physical endpoints and exact factors."""

from __future__ import annotations

import operator as _operator

from .. import _core
from ..algebra.linear import Operator, SpaceError, from_native
from ..algebra.spaces import Space
from .lowering import execution_for


def _eigenpairs(op, space, backend, device, precision, hermitian, k=None, which="lowest", rtol=None, atol=0.):
    if not isinstance(op, Operator):
        raise TypeError("eigendecomposition requires an Operator")
    if space is not None and not isinstance(space, Space):
        raise SpaceError("eigendecomposition space must be a declared physical space")
    if which not in ("lowest", "highest"):
        raise ValueError("which must be 'lowest' or 'highest'")
    count = 0
    if k is not None:
        if isinstance(k, bool):
            raise TypeError("k must be an integer eigenpair count")
        count = _operator.index(k)
        if count <= 0:
            raise ValueError("k must be a positive eigenpair count")
    elif which != "lowest":
        raise ValueError("which requires a partial eigenpair count k")
    elif rtol is not None or atol != 0.:
        raise ValueError("rtol and atol apply only to a partial eigenpair request with k")
    native = op._native_expression
    exe = execution_for(native, backend=backend, device=device, precision=precision)
    result = _core.eigendecomposition(exe._native, native,
                                     _core.MathSpace() if space is None else space._native,
                                     hermitian, count, which == "highest",
                                     -1. if rtol is None else float(rtol), float(atol))
    values = tuple(value.real if hermitian else value for value in result.values)
    return values, tuple(from_native(state) for state in result.states)


def eigh(op: Operator, *, k: int | None = None, which: str = "lowest",
         rtol: float | None = None, atol: float = 0., space: Space | None = None,
         backend=None, device=None, precision=None):
    """Return ascending real eigenvalues and normalized physical Kets.

    Hermiticity is numerically validated in the selected precision. Accepted
    rounding-sized defects use the Hermitian part and residuals are checked
    against the original operator. Exact independent factors and reducing blocks
    are retained; no numerical near-degeneracy is used to alter their structure.
    Eigenvector phases and the basis within a degenerate eigenspace are not unique.
    Freeze a time-dependent expression with ``at_time`` before this operation.

    ``k`` requests exactly that many eigenpairs at the ``lowest`` or ``highest``
    end of the spectrum; returned values remain ascending. A degenerate boundary
    permits any orthonormal subset of the corresponding eigenspace. Exact tensor
    sums combine only the needed local eigenstates. Sparse partial problems use
    restarted Hermitian subspaces, original-action residuals and a full-domain
    eigenvalue-count check; an unverified or unconverged subset raises rather than
    being returned as global extrema. General matrix-free extrema without the
    required count evidence, interior targets, and partial non-Hermitian spectra
    are not currently supported.

    Partial residual acceptance uses ``||Av-lambda*v|| <= atol + rtol*||A||_1``
    for normalized vectors. Defaults follow the selected storage precision.
    Numerical count validation is not an exact symbolic eigenvalue certificate.
    Omitting ``k`` preserves the complete-spectrum operation.
    """
    return _eigenpairs(op, space, backend, device, precision, True, k, which, rtol, atol)


def eig(op: Operator, *, space: Space | None = None, backend=None, device=None, precision=None):
    """Return complex eigenvalues and normalized right eigenvectors as Kets.

    Values are ordered lexicographically by real and imaginary parts. The Kets
    need not be orthogonal or linearly independent: a defective operator has no
    complete eigenbasis. Small backward residuals do not certify small forward
    errors for a nonnormal operator. No pseudoinverse or orthogonalization is
    applied. Runtime support for a general numerical eigensolver is required.
    """
    return _eigenpairs(op, space, backend, device, precision, False)
