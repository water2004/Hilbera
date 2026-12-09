"""Language adapters for native conservative coordinate relations."""
from .. import _core
from .sparse_coordinates import HOST_COORDINATE_CAPACITY


def support(expr, *, limit=HOST_COORDINATE_CAPACITY):
    return _core.expression_support(expr._native, limit)


def union_support(left, right):
    return _core.union_support(left, right)


def compose_support(left, right, rows, middle, columns, *, limit=HOST_COORDINATE_CAPACITY):
    return _core.compose_support(left, right, rows, middle, columns, limit)


def projector_support(coordinates, dimension):
    return _core.projector_support(coordinates, dimension)


def ket_support(expr, coordinates):
    return compose_support(support(expr), coordinates, expr.target.dim, expr.source.dim, 1)


def kraus_support(expressions, coordinates):
    return _core.kraus_support(tuple(expr._native for expr in expressions), coordinates)


def traced_support(expr, kept, discarded, *, pure=False):
    return _core.traced_support(expr._native, kept._native, discarded._native, pure)
