"""Language views of immutable native linear-map and scalar expression nodes.

Native nodes own endpoints, children, literal coordinates and scalar programs.
The properties below expose those objects for Python backends and inspection;
ordinary native execution consumes the existing handle directly.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from math import isfinite
from numbers import Number, Real
from weakref import WeakValueDictionary

from .. import _core
from .space_base import UNIT


class _Ambient(Enum):
    REQUIRED = "tensor context required"


OPEN = _Ambient.REQUIRED
_views = WeakValueDictionary()
_SCHEMA = "hilbera.native-expression"
_SCHEMA_VERSION = 2


class Expression:
    __slots__ = ("_native", "_id", "__weakref__")

    def __init__(self, operation, args, source, target, scoped=False, *, _operand=None):
        node = _core.make_expression(operation, args, _endpoint(source), _endpoint(target), scoped)
        if _operand is not None:
            node = node.with_operand(_operand)
        object.__setattr__(self, "_native", node)
        object.__setattr__(self, "_id", node.id)
        _views[self._id] = self

    def __setattr__(self, name, value):
        raise AttributeError("mathematical expressions are immutable")

    @property
    def operation(self):
        return self._native.operation

    @property
    def args(self):
        return tuple(wrap_expression(value) if isinstance(value, _core.NativeExpression) else value
                     for value in self._native.args)

    @property
    def source(self):
        from .spaces import wrap_space
        native = self._native.source
        return OPEN if native.is_empty() else wrap_space(native)

    @property
    def target(self):
        from .spaces import wrap_space
        native = self._native.target
        return OPEN if native.is_empty() else wrap_space(native)

    @property
    def scoped(self):
        return self._native.scoped

    @property
    def operand(self):
        return self._native.operand

    def with_scope(self):
        return self if self._native.scoped else wrap_expression(self._native.with_scope())

    def with_operand(self, operand):
        return wrap_expression(self._native.with_operand(operand))

    def __hash__(self):
        return self._id

    def __eq__(self, other):
        return self is other or isinstance(other, Expression) and self._native == other._native

    def __reduce__(self):
        from .spaces import wrap_space
        return (_restore_expression, (_SCHEMA, _SCHEMA_VERSION, self.operation, self.args,
                self.source, self.target, self.scoped, self.operand.symbol,
                tuple(wrap_space(space) for space in self.operand.occurrence),
                tuple(_core.expression_facts(self._native))))

    def __setstate__(self, state):
        raise ValueError("unsupported serialized expression schema; recreate the model with this version")


def _endpoint(space):
    return _core.MathSpace() if space is OPEN else space._native


def wrap_expression(native):
    identity = native.id
    known = _views.get(identity)
    if known is not None:
        return known
    value = object.__new__(Expression)
    object.__setattr__(value, "_native", native)
    object.__setattr__(value, "_id", identity)
    _views[identity] = value
    return value


def _restore_expression(schema, version, operation, args, source, target, scoped, symbol, occurrence, facts=None):
    if schema != _SCHEMA or version not in (1, _SCHEMA_VERSION):
        raise ValueError("unsupported serialized expression schema; recreate the model with this version")
    result = Expression(operation, args, source, target, scoped)
    native = _core.restore_expression_operand(result._native, symbol, tuple(space._native for space in occurrence))
    return wrap_expression(native if facts is None else _core.restore_expression_facts(native, facts))


def is_endomorphism(expr):
    return expr._native.endomorphism


def expression_timed(expr, *, memo=None):
    return expr._native.timed


def expression_has_callback(expr):
    return expr._native.has_callback


def number(value):
    if type(value) not in (int, float, complex) and (not isinstance(value, Number) or isinstance(value, bool)):
        raise TypeError("a scalar coefficient must be numeric")
    value = complex(value)
    if not (isfinite(value.real) and isfinite(value.imag)):
        raise ValueError("scalar coefficient must be finite")
    return value


ScalarCallback = Callable[[float], Number]
ScalarInstruction = tuple[str, tuple[int, ...], complex | ScalarCallback]
ScalarModes = dict
UnsupportedScalarExpression = _core.UnsupportedScalarExpression


def _resolver(resolve):
    return None if resolve is None else lambda native: resolve(wrap_expression(native))


def scalar_programs(expressions, *, resolve=None):
    return _core.expression_programs(tuple(expr._native for expr in expressions), _resolver(resolve))


def scalar_program(expr):
    instructions, _ = scalar_programs((expr,))
    return instructions


def evaluate_scalar(expr, time=None, *, resolve=None):
    if time is not None:
        if not isinstance(time, Real) or isinstance(time, bool):
            raise TypeError("time must be real")
        time = float(time)
        if not isfinite(time):
            raise ValueError("time must be finite")
    return _core.expression_evaluate(expr._native, time, _resolver(resolve))


def scalar_is_real(expr):
    return _core.expression_is_real(expr._native)


def freeze_expression(expr, time, *, resolve=None):
    if not expr._native.timed:
        return expr
    if time is None:
        raise ValueError("supply time to evaluate a time-dependent expression")
    return wrap_expression(_core.expression_freeze(expr._native, time, _resolver(resolve)))


def scalar_modes(expr, *, resolve=None, arithmetic=None):
    return _core.expression_modes(expr._native, _resolver(resolve), arithmetic is not None)
