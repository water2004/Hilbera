"""Python adaptation of the native mathematical endpoint resolver."""

from .. import _core
from .expression import wrap_expression
from .spaces import wrap_space
from .occurrences import _section

_INFER = object()
_Absent = _core.AbsentPlacement
ContextRequired = _core.ContextRequired


def _target(space):
    return _core.MathSpace() if space is _INFER else space._native


def resolve_ambient(expr):
    return wrap_expression(_core.expression_resolve(expr._native))


def common_space(terms):
    return wrap_space(_core.expression_common_space(tuple(term._native for term in terms)))


def place(expr, space, *, target=_INFER):
    return wrap_expression(_core.expression_place(expr._native, space._native, _target(target)))


def place_square(expr, space):
    return wrap_expression(_core.expression_place_square(expr._native, space._native))


def place_group(expressions, source, *, target=_INFER):
    return tuple(wrap_expression(node) for node in _core.expression_place_group(
        tuple(expr._native for expr in expressions), source._native, _target(target)))


def tensor_lift(expr, space, axes):
    return wrap_expression(_core.expression_tensor_lift(expr._native, space._native, axes))


def _bound_binary(operation, left, right):
    return wrap_expression(_core.expression_bound_binary(operation, left._native, right._native))


def contextual_binary(operation, left, right):
    return wrap_expression(_core.expression_contextual_binary(operation, left._native, right._native))


def _square_only(expr):
    return _core.expression_square_only(expr._native)


def _adjoint(expr):
    return wrap_expression(_core.expression_adjoint(expr._native))


def map_occurrence(local_source, local_target, space, target=_INFER):
    output, source, destination = _core.map_occurrence(
        local_source._native, local_target._native, space._native, _target(target))
    return wrap_space(output), _section(source), _section(destination)


def _named_binding(original, bound):
    return wrap_expression(_core.expression_named_binding(original._native, bound._native))


def place_amplitude(expr, space):
    return wrap_expression(_core.expression_place_amplitude(expr._native, space._native))
