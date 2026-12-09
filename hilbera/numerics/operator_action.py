"""Python backend adapters for native linear-action preparation."""
from .. import _core


def sparse_action(exe, rows, cols, entries, *, drift=False):
    coordinates = entries if isinstance(entries, _core.SparseCoordinates) else _core.SparseCoordinates(entries)
    return _core.prepare_sparse_action(exe._native, rows, cols, coordinates, drift)


def native_actions(lower, *, columns=1):
    return lambda expression: lower.exe._native.action(expression._native, columns)
