"""Public generator views; Native Dynamics owns ordered mathematical amplitudes."""

from __future__ import annotations

from math import pi
from weakref import WeakValueDictionary

from .. import _core
from ..algebra.expression import OPEN, wrap_expression
from ..algebra.linear import Operator, Scalar, SpaceError, from_node, real
from ..algebra.spaces import require_space, wrap_space

_views = WeakValueDictionary()


class Dynamics:
    __slots__ = ("_native", "__weakref__")

    def __init__(self):
        raise TypeError("construct Dynamics with coherent(H), dissipator(L), and addition")

    def __setattr__(self, name, value):
        raise AttributeError("Dynamics objects are immutable")

    @classmethod
    def _from_terms(cls, space, coherent, collapse):
        if space is not None:
            require_space(space)
        native = _core.make_dynamics(_core.MathSpace() if space is None else space._native,
                                     tuple(term._native for term in coherent),
                                     tuple(term._native for term in collapse))
        return wrap_dynamics(native)

    @property
    def space(self):
        return wrap_space(self._native.space)

    @property
    def _coherent_terms(self):
        return tuple(wrap_expression(term) for term in self._native.coherent)

    @property
    def _collapse_terms(self):
        return tuple(wrap_expression(term) for term in self._native.collapse)

    @property
    def hamiltonian(self):
        native = self._native.hamiltonian()
        return None if native is None else from_node(wrap_expression(native))

    @property
    def channels(self):
        return tuple(from_node(wrap_expression(term)) for term in self._native.collapse)

    def _on(self, space):
        require_space(space)
        return wrap_dynamics(self._native.on(space._native))

    def __add__(self, other):
        if not isinstance(other, Dynamics):
            return NotImplemented
        return wrap_dynamics(self._native.add(other._native))

    def __eq__(self, other):
        return self is other or isinstance(other, Dynamics) and self._native == other._native

    def __hash__(self):
        return hash(self._native)

    def __repr__(self):
        return f"Dynamics(hamiltonian={bool(self._native.coherent)}, channels={len(self._native.collapse)})"

    def __reduce__(self):
        return _restore_dynamics, (1, self.space, self._coherent_terms, self._collapse_terms)

    def __setstate__(self, state):
        raise ValueError("unsupported serialized Dynamics schema; recreate the model with this version")


def wrap_dynamics(native):
    known = _views.get(native.id)
    if known is not None:
        return known
    result = object.__new__(Dynamics)
    object.__setattr__(result, "_native", native)
    _views[native.id] = result
    return result


def _restore_dynamics(version, space, coherent, collapse):
    if version != 1:
        raise ValueError("unsupported serialized Dynamics schema; recreate the model with this version")
    return Dynamics._from_terms(space, coherent, collapse)


def _operator_term(op):
    if not isinstance(op, Operator):
        raise SpaceError("an evolution term must be an operator")
    expr = op._expression
    space = expr.source if expr.source is not OPEN and expr.source == expr.target else None
    return space, expr


def coherent(H):
    """Add a Hamiltonian contribution, in rad/us."""
    space, expr = _operator_term(H)
    return Dynamics._from_terms(space, (expr,), ())


def dissipator(L):
    """Add D[L]; L includes the square root of the rate in inverse microseconds."""
    space, expr = _operator_term(L)
    return Dynamics._from_terms(space, (), (expr,))


def ns(value):
    return real(value, "nanoseconds") / 1000


def MHz(value):
    return (2 * pi) * (value if isinstance(value, (Operator, Scalar)) else real(value, "MHz"))
