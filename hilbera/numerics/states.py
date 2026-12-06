"""Validate, materialize, and inspect numerical state coordinates."""

from __future__ import annotations

from weakref import WeakSet

import numpy as np
from scipy.sparse import csr_array, issparse

from ..algebra.expression import Expression
from ..algebra.linear import Ket, Operator, SpaceError
from ..algebra.placement import place_square, resolve_ambient
from ..algebra.spaces import Space
from ..algebra.states import DensityOperator, density_expression
from .coordinates import Lowerer, operator

State = Ket | DensityOperator
STATE_TOL = 1e-8
_VERIFIED_PSD: WeakSet[DensityOperator] = WeakSet()


def norm2(vector) -> float:
    if issparse(vector):
        vector = vector.data
    return float(np.vdot(vector, vector).real)


def _hermiticity_error(coords) -> float:
    return float(np.max(np.abs((coords - coords.conj().T).data), initial=0.0))


def _minimum_eigenvalue(coords) -> float:
    dense = coords.toarray()
    return float(np.linalg.eigvalsh((dense + dense.conj().T) / 2).min())


def state_coordinates(state: State, lower: Lowerer) -> csr_array:
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    coords = lower(state.expression)
    if isinstance(state, Ket):
        if abs(norm2(coords) - 1) > STATE_TOL:
            raise ValueError("state ket must have unit norm")
        return coords
    if _hermiticity_error(coords) > STATE_TOL:
        raise ValueError("density must be Hermitian")
    if abs(coords.diagonal().sum() - 1) > STATE_TOL:
        raise ValueError("density must have trace one")
    if not state.positive_by_construction and state not in _VERIFIED_PSD:
        if _minimum_eigenvalue(coords) < -STATE_TOL:
            raise ValueError("density must be positive semidefinite")
        _VERIFIED_PSD.add(state)
    return coords


def state_array(state: State, lower: Lowerer):
    array = state_coordinates(state, lower).toarray()
    return array[:, 0] if isinstance(state, Ket) else array


def density_diagnostics(state: DensityOperator) -> dict[str, complex | float]:
    """Inspect a density including the minimum eigenvalue of its Hermitian part."""
    if not isinstance(state, DensityOperator):
        raise TypeError("density_diagnostics requires a DensityOperator")
    coords = Lowerer()(state.expression)
    return {
        "trace": complex(coords.diagonal().sum()),
        "hermiticity_error": _hermiticity_error(coords),
        "minimum_eigenvalue": _minimum_eigenvalue(coords),
    }


def _frozen_copy(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype)


def density_from_array(coords, space: Space) -> DensityOperator:
    """Wrap the result of a known state operation, retaining sparse coordinates."""
    if issparse(coords):
        sparse = csr_array(coords, copy=True)
        sparse.sum_duplicates()
        sparse.eliminate_zeros()
        args = tuple(_frozen_copy(x) for x in (sparse.data, sparse.indices, sparse.indptr)) + (sparse.shape,)
        expr = Expression("csr", args, space, space)
    else:
        expr = operator(coords, source=space, target=space).expression
    return density_expression(expr, positive_by_construction=True)


def trace(op: Operator, *, space: Space | None = None) -> complex:
    if not isinstance(op, Operator):
        raise SpaceError("trace requires an endomorphism")
    expr = resolve_ambient(op.expression) if space is None else place_square(op.expression, space)
    if expr.source != expr.target:
        raise SpaceError("trace requires an endomorphism")
    return complex(Lowerer()(expr).diagonal().sum())


def expectation(state: State, op: Operator) -> complex:
    lower = Lowerer()
    value = state_coordinates(state, lower)
    if not isinstance(op, Operator):
        raise SpaceError("observable must be an endomorphism")
    expr = place_square(op.expression, state.space)
    if isinstance(state, Ket):
        return complex(value.conj().multiply(lower.apply(expr, value)).sum())
    return complex(value.multiply(lower(expr).T).sum())
