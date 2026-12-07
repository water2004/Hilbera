"""Bind dynamics and reuse numerical preparations across endpoint operations."""

import atexit
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cache, lru_cache

from ..algebra.linear import Operator, SpaceError
from ..algebra.placement import common_space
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


@dataclass(eq=False, slots=True)
class _PreparedDynamics:
    generator: Prepared
    flows: OrderedDict = field(default_factory=OrderedDict)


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
    key = layout, silent
    flow = prepared.flows.get(key)
    if flow is not None:
        prepared.flows.move_to_end(key)
        return flow
    flow = prepared.generator.operator_flow(layout, silent)
    prepared.flows[key] = flow
    if len(prepared.flows) > 8:
        prepared.flows.popitem(last=False)
    return flow


def silent_channels(model, no_jump):
    channels = model.collapse_terms
    selected = []
    for collapse in no_jump:
        matches = []
        if isinstance(collapse, Operator):
            expr = collapse.expression
            matches = [i for i, (term, origin) in enumerate(zip(channels, model._collapse_origins, strict=True))
                       if expr is term or expr is origin]
        if len(matches) != 1 or channels.count(channels[matches[0]]) != 1 or matches[0] in selected:
            raise ValueError("each no-jump operator must identify one distinct collapse term in the model")
        selected.append(matches[0])
    return tuple(sorted(selected))
