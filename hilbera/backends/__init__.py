"""Built-in endpoint adapters. Load a solver library only when selected."""

from ..dynamics.backend import Backend


def _prepare_qutip(model, *, execution=None):
    from .qutip import prepare

    return prepare(model, execution=execution)


def _prepare_native(model, *, execution=None):
    from .native import prepare

    return prepare(model, execution=execution)


def _prepare_cuda(model, *, execution=None):
    from .native import prepare
    from ..numerics.execution import execution as select

    return prepare(model, execution=execution or select("cuda"))


QUTIP = Backend("qutip", _prepare_qutip)
NATIVE = Backend("native", _prepare_native)
CUDA = Backend("cuda", _prepare_cuda)
BUILTINS = {backend.name: backend for backend in (NATIVE, CUDA, QUTIP)}
