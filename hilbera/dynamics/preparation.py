"""Bind dynamics and reuse numerical preparations across endpoint operations."""

import atexit
from functools import cache, lru_cache
from numbers import Integral

from ..algebra.expression import Expression
from ..algebra.linear import Operator, SpaceError
from ..algebra.placement import common_space, place_square
from ..algebra.spaces import require_space
from ..backends import BUILTINS
from ..numerics.lowering import storage_owners
from ..numerics.operator_space import OperatorSpace
from .backend import Backend, Prepared
from .model import Dynamics


def dynamics_space(model):
    return model.space or common_space(model.coherent_terms + model.collapse_terms)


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
    return storage_owners(*model.coherent_terms, *model.collapse_terms)


def adapter_and_backend(backend):
    if isinstance(backend, Backend) and backend not in BUILTINS.values():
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


def _channel_lineage(op):
    """The declaration followed by explicit scopes, from local to ambient."""
    if isinstance(op, Expression):
        # A serialized model from before scoped selectors kept the original node.
        return op, ()
    scopes = []
    while (binding := getattr(op, "_placed_from", None)) is not None:
        parent, axes = binding
        e = op.expression
        scopes.append(((e.source, e.target, axes), e))
        op = parent
    return op.expression, tuple(reversed(scopes))


def _same_channel(selector, declared, space):
    base, placements = _channel_lineage(selector)
    original, scopes = _channel_lineage(declared)
    if base is not original:
        return False
    shared = base
    for (key, term), (other, _) in zip(placements, scopes):
        if key != other:
            break
        shared = term
    else:
        if len(placements) == len(scopes):
            return True

    # Qualifying an otherwise unique occurrence preserves its channel identity.
    # When the common ancestor has several occurrences only equal, explicitly
    # scoped declarations distinguish which channel should lose its recycling.
    try:
        place_square(shared, space)
        place_square(selector.expression, space)
    except SpaceError:
        return False
    return True


def silent_channels(model, no_jump):
    selected = []
    for collapse in no_jump:
        matches = []
        if isinstance(collapse, Integral) and not isinstance(collapse, bool):
            if 0 <= collapse < len(model.collapse_terms):
                matches = [int(collapse)]
        elif isinstance(collapse, Operator):
            matches = [i for i, declared in enumerate(model._collapse_origins)
                       if _same_channel(collapse, declared, model.space)]
        if len(matches) != 1 or matches[0] in selected:
            raise ValueError("each no-jump selector must identify one distinct collapse term in the model")
        selected.append(matches[0])
    return tuple(sorted(selected))
