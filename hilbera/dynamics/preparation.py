"""Bind dynamics and reuse numerical preparations across endpoint operations."""

from dataclasses import replace
from functools import lru_cache

from ..algebra.linear import Operator, SpaceError
from ..algebra.placement import common_space
from ..algebra.spaces import require_space
from ..backends import BUILTINS
from ..numerics.execution import execution
from ..numerics.operator_space import OperatorSpace
from .backend import Backend, CompiledDynamics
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


@lru_cache(maxsize=32)
def _prepare(model, space, backend, exe):
    bound = model._on(space)
    if backend in BUILTINS.values():
        prepared = backend.prepare(bound, execution=exe)
    else:
        prepared = backend.prepare(bound)
    return CompiledDynamics(bound, backend, exe, prepared)


def dynamics_context(model, backend, space, layout):
    """Validate space, layout and backend constraints without preparing anything."""
    if backend is not None and not isinstance(backend, Backend):
        raise TypeError("expected a Backend")
    space = target_space(space, layout)
    if isinstance(model, CompiledDynamics):
        if backend is not None and backend is not model.backend:
            raise ValueError("dynamics were compiled for a different backend")
        if space is not None and space != model.model.space:
            raise SpaceError("compiled dynamics must act on the requested full space")
        if layout is not None and model.layout is not None and layout != model.layout:
            raise SpaceError("dynamics were compiled for a different operator layout")
        return model.model.space, model.layout or layout
    if not isinstance(model, Dynamics):
        raise TypeError("expected a Dynamics model")
    return space, layout


def prepare_dynamics(model, backend=None, space=None, layout=None, *, exe=None):
    space, layout = dynamics_context(model, backend, space, layout)
    if isinstance(model, CompiledDynamics):
        if exe is not None and model.execution is not exe:
            raise ValueError("compiled dynamics belongs to a different execution environment")
        return model
    space = space or dynamics_space(model)
    if space is None:
        raise SpaceError("dynamics needs a space context; pass space= or layout=")
    if exe is None:
        name = backend.name if backend in BUILTINS.values() else None
        exe = execution(name)
    if backend in BUILTINS.values() and backend.name != exe.backend:
        raise ValueError("dynamics backend does not match the execution environment")
    backend = backend or BUILTINS[exe.backend]
    compiled = _prepare(model, space, backend, exe)
    return compiled if layout is None else replace(compiled, layout=layout)


def operator_flow(compiled, layout, silent):
    key = layout, silent
    flow = compiled._flows.get(key)
    if flow is None:
        flow = compiled._prepared.operator_flow(layout, silent)
        if len(compiled._flows) >= 8:
            compiled._flows.pop(next(iter(compiled._flows)))
        compiled._flows[key] = flow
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
