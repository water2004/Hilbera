"""Language adapters for external Backend implementations and inspection."""

import atexit
from functools import cache, lru_cache
from .. import _core
from ..algebra.spaces import require_space
from ..backends import BUILTINS
from .backend import Backend, Prepared
from .model import Dynamics

_EMPTY_OWNERS = frozenset()


def dynamics_space(model):
    from ..algebra.spaces import wrap_space
    return wrap_space(model._native.inferred_space())


def target_space(space):
    if space is not None:
        require_space(space)
    return space


def require_dynamics(model):
    if not isinstance(model, Dynamics):
        raise TypeError("expected a Dynamics model")


def dynamics_owners(model):
    if not model._native.has_resident:
        return _EMPTY_OWNERS
    return frozenset(_core.model_storage_info(model._native)[0])


def adapter_and_backend(backend):
    if isinstance(backend, Backend):
        builtin = BUILTINS.get(backend.name)
        if builtin is not None and backend.prepare is builtin.prepare:
            return None, backend.name
        return backend, None
    return None, backend


class _PreparedDynamics:
    __slots__ = ("generator", "flow")

    def __init__(self, generator: Prepared):
        self.generator = generator
        # Cache bookkeeping is synchronized while the adapter may reenter Python
        # or release the GIL during preparation. Keep the cache local to this model.
        self.flow = lru_cache(maxsize=8)(lambda layout, silent: generator.operator_flow(layout, silent))


@cache
def _preparer(exe):
    @lru_cache(maxsize=32)
    def prepare(model, space, adapter):
        return _PreparedDynamics(adapter.prepare(model._on(space), execution=exe))

    return prepare


# Release native generators while their Python coefficient callbacks can still be destroyed.
atexit.register(_preparer.cache_clear)


def prepare_dynamics(model, space, exe, adapter=None):
    if adapter is None and exe.backend in ("native", "cuda"):
        # Native plans already own their bounded cache. This compatibility
        # view is used by Backend protocol clients and internal diagnostics.
        return _PreparedDynamics(BUILTINS[exe.backend].prepare(model._on(space), execution=exe))
    return _preparer(exe)(model, space, adapter or BUILTINS[exe.backend])


def operator_flow(prepared, layout, silent):
    return prepared.flow(layout, silent)


