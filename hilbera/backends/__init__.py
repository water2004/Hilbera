"""Built-in endpoint adapters. Load a solver library only when selected."""

from ..dynamics.backend import Backend


def _prepare_qutip(model):
    from .qutip import prepare

    return prepare(model)


def _prepare_native(model):
    from .native import prepare

    return prepare(model)


QUTIP = Backend("qutip", _prepare_qutip)
NATIVE = Backend("native", _prepare_native)
