"""Bind dynamics and reuse numerical preparations across endpoint operations."""

import atexit
from functools import cache, lru_cache
from numbers import Integral

from ..algebra.linear import Operator, SpaceError
from ..algebra.placement import common_space, place_amplitude
from ..algebra.spaces import require_space
from ..backends import BUILTINS
from ..numerics.lowering import storage_owners
from ..numerics.operator_space import OperatorSpace
from .backend import Backend, Prepared
from .model import Dynamics


def dynamics_space(model):
    return model.space or common_space(model._coherent_terms + model._collapse_terms)


def target_space(space, layout):
    if space is not None:
        require_space(space)
    if layout is not None:
        if not isinstance(layout, OperatorSpace) or (space is not None and space != layout.space):
            raise SpaceError("the operator space must describe the full dynamical system")
        return layout.space
    return space


def require_dynamics(model):
    if not isinstance(model, Dynamics):
        raise TypeError("expected a Dynamics model")


@lru_cache(maxsize=128)
def dynamics_owners(model):
    return storage_owners(*model._coherent_terms, *model._collapse_terms)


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
    return _preparer(exe)(model, space, adapter or BUILTINS[exe.backend])


def operator_flow(prepared, layout, silent):
    return prepared.flow(layout, silent)


def silent_channels(model, no_jump):
    selected = []
    for collapse in no_jump:
        matches = []
        if isinstance(collapse, Integral) and not isinstance(collapse, bool):
            if 0 <= collapse < len(model._collapse_terms):
                matches = [int(collapse)]
        elif isinstance(collapse, Operator):
            try:
                operand = place_amplitude(collapse._expression, model.space).operand
            except SpaceError:
                pass
            else:
                matches = [i for i, term in enumerate(model._collapse_terms) if term.operand == operand]
        if not matches:
            raise ValueError("select a distinct collapse channel with a declared amplitude or its zero-based index")
        if len(matches) > 1:
            raise ValueError(f"amplitude occurs in channels {matches}; select a distinct collapse channel by index")
        if matches[0] in selected:
            raise ValueError(f"channel {matches[0]} was selected twice; no_jump requires distinct collapse channels")
        selected.append(matches[0])
    return tuple(sorted(selected))
