"""Native sparse mathematical coordinates and explicit host export adapters."""
from .. import _core
from ..algebra.expression import wrap_expression

HOST_COORDINATE_BYTES = 256
HOST_COORDINATE_CAPACITY = (128 * 2**20) // HOST_COORDINATE_BYTES
_TooManyEntries = _core.UnprovedStructure


def number_bytes(values):
    return _core.coordinate_bytes(tuple(map(complex, values)))


def adjoint(entries):
    return _core.sparse_adjoint(entries)


def accumulate(target, source, weight=1):
    _core.sparse_accumulate(target, source, weight)


def multiply(left, right, limit):
    return _core.sparse_multiply(left, right, limit)


def csr_entries(rows, entries):
    return _core.sparse_csr(rows, entries)


def sparse_reader(scalar, limit=HOST_COORDINATE_CAPACITY, *, number=None):
    # A Python backend may supply a coordinate-derived scalar. Native execution
    # calls the same C++ reader directly and keeps all prepared coordinates.
    resolver = None if scalar is None else lambda node: scalar(wrap_expression(node))
    exact = number is not None

    def read(expr):
        return _core.sparse_coordinates(expr._native, resolver, limit, exact)

    return read
