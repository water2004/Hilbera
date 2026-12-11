"""Language environment and external solver adapters for native map execution."""

from .. import _core
from .execution import execution, execution_defaults, validate_selection


def _external(interval, space, silent, context, columns, materialize):
    from ..algebra.spaces import wrap_space
    from ..maps import wrap_interval
    from ..dynamics.preparation import prepare_dynamics, operator_flow
    from .density_coordinates import DensityCoordinates

    interval = wrap_interval(interval)
    exe = _core.context_execution(context)
    space = wrap_space(space)
    prepared = prepare_dynamics(interval.model, space, exe, interval.adapter)
    flow = operator_flow(prepared, DensityCoordinates(space), tuple(silent))
    stages = interval.segments or ((interval.start, interval.duration),)
    if materialize:
        start, duration = stages[0]
        columns = flow.matrix(start, duration, **interval.options)
        stages = stages[1:]
    for start, duration in stages:
        columns = flow.apply(columns, start, duration, **interval.options)
    return columns


def _language_selection(backend, device, precision):
    defaults = execution_defaults()
    if backend is not None or device is not None or precision is not None:
        backend = validate_selection(backend, device, precision)

    def choose(contexts, stage):
        selected_backend, selected_device, selected_precision = backend, device, precision
        stage_backend, stage_device, stage_precision = stage or (None, None, None)
        if stage_backend is not None:
            selected_backend = stage_backend
            selected_device = None if stage_backend != "cuda" else (device if stage_device is None else stage_device)
        selected_precision = stage_precision or selected_precision
        if selected_backend is selected_device is selected_precision is None and len(contexts) == 1:
            # The unchanged resident Runtime is already the complete choice.
            # Rewrapping it as a Python Execution and resolving it again cannot
            # add information, while heterogeneous/explicit stages still use
            # the ordinary resolver below.
            return contexts[0]
        return execution(selected_backend, device=selected_device, precision=selected_precision,
            owners=tuple(_core.context_execution(context) for context in contexts), defaults=defaults)._native

    return choose


def execute_map(mapping, expression, backend, device, precision, *, solve=False, space=None, rtol=None, atol=None):
    choose = _language_selection(backend, device, precision)
    selected = backend is not None or device is not None or precision is not None
    if solve:
        return _core.solve_operator_map(mapping, expression, space or _core.MathSpace(), choose, _external, selected, rtol, atol)
    return _core.apply_operator_map(mapping, expression, choose, _external, selected)


def select_plan(bound, owners, backend, device, precision):
    defaults = execution_defaults()
    choose = _language_selection(backend, device, precision)
    plan = _core.prepare_map_plan(bound._native, tuple(owner._native for owner in owners), choose, _external)
    if backend is not None or device is not None or precision is not None:
        output = execution(backend, device=device, precision=precision, owners=(plan.output,), defaults=defaults)
        plan = _core.export_map_plan(plan, output._native)
    return plan


def coordinates(plan):
    return plan.matrix()
