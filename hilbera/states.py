"""Numerical operations on states and explicitly selected tensor factors."""

from __future__ import annotations

import numpy as np

from .algebra import DensityOperator, Ket, Operator, Space, SpaceError, TensorSpace, density, operator
from .lowering import Lowerer

State = Ket | DensityOperator
STATE_TOL = 1e-8


def norm2(vector) -> float:
    return float(np.vdot(vector, vector).real)


def state_array(state: State, lower: Lowerer):
    if not isinstance(state, (Ket, DensityOperator)):
        raise TypeError("expected a Ket or DensityOperator; use density(...) for a density")
    coords = lower(state.expression).toarray()
    if isinstance(state, Ket):
        if abs(norm2(coords) - 1) > STATE_TOL:
            raise ValueError("state ket must have unit norm")
        return coords[:, 0]
    if not np.allclose(coords, coords.conj().T, rtol=0, atol=STATE_TOL):
        raise ValueError("density must be Hermitian")
    if abs(np.trace(coords) - 1) > STATE_TOL or np.linalg.eigvalsh(coords).min() < -STATE_TOL:
        raise ValueError("density must have trace one and be positive semidefinite")
    return coords


def density_from_array(coords, space: Space) -> DensityOperator:
    return density(operator(coords, source=space, target=space))


def trace(op: Operator) -> complex:
    if not isinstance(op, Operator) or op.source != op.target:
        raise SpaceError("trace requires an endomorphism")
    return complex(Lowerer()(op.expression).diagonal().sum())


def expectation(state: State, op: Operator) -> complex:
    lower = Lowerer()
    value = state_array(state, lower)
    if not isinstance(op, Operator) or op.source != state.space or op.target != state.space:
        raise SpaceError("observable must act on the full state space")
    applied = lower(op.expression) @ value
    return complex(np.vdot(value, applied) if value.ndim == 1 else np.trace(applied))


def _spaces(space, path=()):
    yield path, space
    if isinstance(space, TensorSpace):
        yield from _spaces(space.left, path + (0,))
        yield from _spaces(space.right, path + (1,))


def _without(space, path):
    if len(path) == 1:
        return space.right if path[0] == 0 else space.left
    if path[0] == 0:
        return _without(space.left, path[1:]) & space.right
    return space.left & _without(space.right, path[1:])


def partial_trace(state: State, *, over: Space | tuple[int, ...]) -> DensityOperator:
    """Discard a tensor subtree, addressed by space or a path of 0/1 child indices."""
    coords = state_array(state, Lowerer())
    space = state.space
    nodes = dict(_spaces(space))
    if isinstance(over, Space):
        matches = [path for path, s in nodes.items() if path and s == over]
        if len(matches) != 1:
            raise SpaceError("discarded space must occur once; use a tensor path to disambiguate")
        path = matches[0]
    elif isinstance(over, tuple) and over and all(type(i) is int and i in (0, 1) for i in over):
        path = over
    else:
        raise SpaceError("select a tensor factor by space or a nonempty tuple of 0/1 indices")
    if path not in nodes:
        raise SpaceError("tensor path does not exist in this space")

    leaves = [(p, s.dim) for p, s in nodes.items() if not isinstance(s, TensorSpace)]
    dims = tuple(d for _, d in leaves)
    discard = [i for i, (p, _) in enumerate(leaves) if p[:len(path)] == path]
    keep = [i for i in range(len(dims)) if i not in discard]
    axes = keep + discard
    kept, discarded = _without(space, path), nodes[path]
    if coords.ndim == 1:
        amplitudes = coords.reshape(dims).transpose(axes).reshape(kept.dim, discarded.dim)
        reduced = amplitudes @ amplitudes.conj().T
    else:
        both = axes + [i + len(dims) for i in axes]
        reshaped = coords.reshape(dims + dims).transpose(both)
        reduced = np.trace(reshaped.reshape(kept.dim, discarded.dim, kept.dim, discarded.dim), axis1=1, axis2=3)
    return density_from_array(reduced, kept)
