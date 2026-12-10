"""Language boundary to native mathematical and numerical execution handles."""

from functools import cache

from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.linear import _Linear, from_node
from ..algebra.states import DensityOperator, density_expression
from .execution import execution
from .resident import _native, _plain

_EMPTY_OWNERS = frozenset()


def numeric_value(values, exe, source, target, *, normalized=False, positive=False, single_history=False,
                  support=None):
    native = exe._native.buffer(_native(values), source._native, target._native, normalized,
                                positive, single_history or exe.fp32, _core.as_relation(support))
    expr = wrap_expression(native)
    return (density_expression(expr, positive_by_construction=True) if positive else from_node(expr))


def storage_info(expr):
    if not expr._native.has_resident:
        return _EMPTY_OWNERS, False
    owners, single = _core.storage_info(expr._native)
    return frozenset(owners), single


def storage_owners(*expressions):
    if len(expressions) == 1:
        return storage_info(expressions[0])[0]
    return frozenset(owner for expr in expressions for owner in storage_info(expr)[0])


def single_history(*expressions):
    return any(storage_info(expr)[1] for expr in expressions)


def changed_precision(expr, exe):
    return any(owner.precision != exe.precision for owner in storage_owners(expr))


def execution_for(*expressions, backend=None, device=None, precision=None):
    return execution(backend, device=device, precision=precision, owners=storage_owners(*expressions))


def transfer(value, *, backend=None, device=None, precision=None):
    if not isinstance(value, _Linear):
        raise TypeError("transfer requires a ket, bra, operator, or scalar expression")
    exe = (execution() if backend is device is precision is None else
           execution_for(value._expression, backend=backend, device=device, precision=precision))
    return move_value(value, exe)


def move_value(value, exe):
    old = value._expression
    node = exe._native.transfer(old._native)
    if node == old._native:
        return value
    expr = wrap_expression(node)
    if isinstance(value, DensityOperator):
        return density_expression(expr, positive_by_construction=(
            value._positive_by_construction and not changed_precision(old, exe)))
    return from_node(expr)


@cache
def lowerer(exe):
    return DeviceLowerer(exe)


class DeviceLowerer:
    """A language adapter; preparation and caching belong to ExecutionContext."""
    __slots__ = ("exe", "runtime")

    def __init__(self, exe):
        self.exe, self.runtime = exe, exe.runtime

    def __call__(self, expr):
        return self.exe._native.dense(expr._native)

    def resident(self, expr):
        return _plain(self.exe._native.resident(expr._native))

    def scalar(self, expr):
        return self.exe._native.scalar(expr._native)

    def action(self, expr):
        return self.exe._native.action(expr._native)

    def apply(self, expr, columns, adjoint=False):
        return self.exe._native.action(expr._native, columns.cols).apply(self.runtime, columns, adjoint)

    def zeros(self, rows, cols):
        return self.runtime.full(rows, cols, 0)

    def identity(self, dimension):
        return _core.runtime_identity(self.runtime, dimension)
