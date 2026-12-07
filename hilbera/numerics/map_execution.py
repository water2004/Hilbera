"""Execute a layout-bound operator map without collapsing its stage settings."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache, cached_property, lru_cache
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakValueDictionary

from ..algebra.expression import expression_has_callback
from ..dynamics.preparation import dynamics_owners, operator_flow, prepare_dynamics
from ..measurement.channels import prepare_kraus
from .execution import execution, execution_defaults, validate_selection
from .lowering import lowerer, single_history, storage_owners
from .operator_space import basis_batches, expand_layout, grouped_density, pack_columns, ungrouped_density, unpack

if TYPE_CHECKING:
    from ..maps import _BoundMap
    from .execution import Execution


_MAX_MATRIX_BYTES = 16 * 2**20
_MAX_FACTOR_BYTES = 64 * 2**20
_materialized = WeakKeyDictionary()


def _resident(values, owner):
    @cache
    def read(exe):
        return exe.import_array(owner, values)

    return read


@dataclass(frozen=True)
class _MapExecution:
    bound: _BoundMap
    output: Execution
    children: tuple[_MapExecution, ...] = ()
    export: bool = False

    @cached_property
    def _hash(self):
        # Cache matrices/factors by actual stage environments, not by unused defaults.
        return hash((self.bound, self.output, self.children, self.export))

    def __hash__(self):
        return self._hash

    @cached_property
    def first(self):
        if self.export or self.bound.kind == "local":
            return self.children[0].first
        if self.bound.kind == "compose":
            return self.children[1].first
        return self.output

    @cached_property
    def homogeneous(self):
        return not self.export and all(child.homogeneous and child.output is self.output for child in self.children)

    @cached_property
    def single(self):
        return (self.output.fp32 or any(child.single for child in self.children) or
                (self.bound.kind == "kraus" and _kraus_storage(self.bound)[1]))

    @cached_property
    def has_callback(self):
        if self.children:
            return any(child.has_callback for child in self.children)
        if self.bound.kind != "evolution":
            return False
        interval = self.bound.terms[0]
        return bool(interval.duration) and any(
            expression_has_callback(term) for term in interval.model.coherent_terms + interval.model.collapse_terms
        )

    @property
    def coordinate_bytes(self):
        return self.bound.source.dim * self.bound.target.dim * (8 if self.output.fp32 else 16)

    def apply(self, read):
        part, exe = self.bound, self.output
        kind, terms = part.kind, part.terms
        r = exe.runtime
        if self.homogeneous and (matrix := _reusable_matrix(part, exe)) is not None:
            return r.matmul(matrix, read(exe))
        if self.export:
            (child,) = self.children
            return exe.import_array(child.output, child.apply(read))
        if kind == "compose":
            left, right = self.children
            middle = right.apply(read)
            return left.apply((lambda _: middle) if self.homogeneous else _resident(middle, right.output))
        if kind in ("add", "subtract"):
            left, right = self.children
            a = exe.import_array(left.output, left.apply(read))
            b = a if right is left and not self.has_callback else exe.import_array(right.output, right.apply(read))
            return r.linear([a, b], [1, 1 if kind == "add" else -1])
        if kind == "local":
            (inner,) = self.children
            _, axes, output_axes = terms

            @cache
            def grouped(lane):
                return grouped_density(lane, read(lane), part.source.space, axes)

            acted = inner.apply(grouped)
            batches = acted.cols // (part.target.space.dim // inner.bound.target.space.dim)**2
            return ungrouped_density(exe, acted, part.target.space, output_axes, batches)

        values = read(exe)
        if kind == "identity":
            return values
        if kind == "layout":
            return expand_layout(part.source, part.target, values, exe)
        if kind == "coordinates":
            return r.matmul(_numerical(part, exe), values)
        if kind == "evolution":
            interval = terms[0]
            flow = _numerical(part, exe)
            return values if flow is None else flow.apply(values, interval.start, interval.duration, **interval.options)

        assert kind == "kraus"
        operators = _numerical(part, exe)
        _, placement = terms
        if placement is not None:
            axes, output_axes = placement
            columns = grouped_density(exe, values, part.source.space, axes)
            acted = r.kraus_columns(operators, columns)
            return ungrouped_density(exe, acted, part.target.space, output_axes, values.cols)
        if not part.source.blocks and not part.target.blocks:
            return r.kraus_columns(operators, values)
        columns = unpack(part.source, values, exe).view(part.source.space.dim**2, values.cols)
        return pack_columns(part.target, r.kraus_columns(operators, columns), exe)


@lru_cache(maxsize=64)
def _kraus_storage(bound):
    terms = tuple(k.expression for k in bound.terms[0])
    return storage_owners(*terms), single_history(*terms)


def select_plan(bound, owners, backend, device, precision):
    defaults = execution_defaults()
    if backend is device is precision is None:
        return _plan(bound, frozenset(owners), defaults, None, None, None)
    backend = validate_selection(backend, device, precision)
    plan = _plan(bound, frozenset(owners), defaults, backend, device, precision)
    output = execution(backend, device=device, precision=precision, owners=(plan.output,), defaults=defaults)
    return plan if output is plan.output else _export_plan(plan, output)


@lru_cache(maxsize=32)
def _export_plan(plan, output):
    return _MapExecution(plan.bound, output, (plan,), export=True)


@lru_cache(maxsize=128)
def _plan(bound, owners, defaults, backend, device, precision):
    kind, terms = bound.kind, bound.terms
    options = defaults, backend, device, precision
    if kind == "compose":
        left, right = terms
        if right.kind == "layout":
            # A coordinate inclusion need not run on a different device from its consumer.
            left = _plan(left, owners, *options)
            right = _MapExecution(right, left.first)
        else:
            right = _plan(right, owners, *options)
            left = _plan(left, frozenset((right.output,)), *options)
        return _MapExecution(bound, left.output, (left, right))
    if kind in ("add", "subtract"):
        left, right = (_plan(term, owners, *options) for term in terms)
        output = execution(backend, device=device, precision=precision,
                           owners=(left.output, right.output), defaults=defaults)
        return _MapExecution(bound, output, (left, right))
    if kind == "local":
        inner = _plan(terms[0], owners, *options)
        return _MapExecution(bound, inner.output, (inner,))
    if kind == "evolution":
        interval = terms[0]
        if interval.duration:
            owners = owners | dynamics_owners(interval.model)
    elif kind == "kraus":
        owners = owners | _kraus_storage(bound)[0]
    elif kind == "layout" and len(owners) == 1:
        return _MapExecution(bound, next(iter(owners)))
    stage_backend, stage_device, stage_precision = bound.selection
    if stage_backend is not None or stage_device is not None:
        backend = stage_backend or "cuda"
        device = None if backend != "cuda" else (device if stage_device is None else stage_device)
    precision = stage_precision or precision
    return _MapExecution(bound, execution(backend, device=device, precision=precision, owners=owners, defaults=defaults))


def _numerical(bound, exe):
    size = bound.source.dim * bound.target.dim * (8 if exe.fp32 else 16)
    if bound.kind == "coordinates" and size > _MAX_MATRIX_BYTES:
        return _prepare_numerical(bound, exe)
    return _cached_numerical(bound, exe)


@lru_cache(maxsize=32)
def _cached_numerical(bound, exe):
    return _prepare_numerical(bound, exe)


def _prepare_numerical(bound, exe):
    kind, terms = bound.kind, bound.terms
    if kind == "coordinates":
        return exe.runtime.upload(bound.target.dim, bound.source.dim, terms[0])
    if kind == "evolution":
        interval, silent = terms
        if not interval.duration:
            return None
        model = prepare_dynamics(interval.model, bound.source.space, exe, interval.adapter)
        return operator_flow(model, bound.source, silent)
    assert kind == "kraus"
    return prepare_kraus(lowerer(exe), terms[0], source=bound.source, target=bound.target)


def _reusable_matrix(bound, exe):
    per_execution = _materialized.get(bound)
    return None if per_execution is None else per_execution.get(exe)


def coordinates(plan):
    if not plan.export and plan.bound.kind == "coordinates":
        return _numerical(plan.bound, plan.output)
    if plan.has_callback or plan.coordinate_bytes > _MAX_MATRIX_BYTES:
        return _materialize_coordinates(plan)
    if plan.homogeneous and (matrix := _reusable_matrix(plan.bound, plan.output)) is not None:
        return matrix
    return _cached_coordinates(plan)


@lru_cache(maxsize=12)
def _cached_coordinates(plan):
    value = _materialize_coordinates(plan)
    # A heterogeneous matrix can be used for a solve, but multiplying by it
    # would bypass the precision changes and stage-wise rounding of application.
    if plan.homogeneous:
        _materialized.setdefault(plan.bound, WeakValueDictionary())[plan.output] = value
    return value


def _materialize_coordinates(plan):
    # Reuse shared operands even when too large for the persistent matrix cache.
    references = Counter()
    if plan.homogeneous and not plan.has_callback and plan.coordinate_bytes > _MAX_MATRIX_BYTES:
        pending = [plan]
        while pending:
            for child in pending.pop().children:
                key = child.bound, child.output
                references[key] += 1
                if references[key] == 1:
                    pending.append(child)
    reused = {part: count for part, count in references.items() if count > 1}
    values = {}

    def operand(part):
        key = part.bound, part.output
        count = reused.get(key, 0)
        value = values.get(key)
        if value is None:
            if references and part.bound.kind != "coordinates" and part.coordinate_bytes > _MAX_MATRIX_BYTES:
                value = materialize(part)
            else:
                value = coordinates(part)
        if count > 1:
            values[key] = value
            reused[key] -= 1
        elif count:
            values.pop(key, None)
            del reused[key]
        return value

    def materialize(part):
        bound, exe = part.bound, part.output
        kind = bound.kind
        if part.export:
            (child,) = part.children
            return exe.import_array(child.output, operand(child))
        if kind == "identity":
            return lowerer(exe).identity(bound.source.dim)
        if kind == "evolution":
            interval = bound.terms[0]
            flow = _numerical(bound, exe)
            return lowerer(exe).identity(bound.source.dim) if flow is None else flow.matrix(
                interval.start, interval.duration, **interval.options)
        if part.homogeneous and kind in ("compose", "add", "subtract"):
            left, right = (operand(term) for term in part.children)
            if kind == "compose":
                return exe.runtime.matmul(left, right)
            return exe.runtime.linear([left, right], [1, 1 if kind == "add" else -1])
        workspace = max(bound.source.space.dim**2, bound.target.space.dim**2)
        basis = basis_batches(part.first, bound.source.dim, workspace)
        return exe.runtime.join_columns(bound.target.dim, [part.apply(_resident(batch, part.first)) for batch in basis])

    return materialize(plan)


def factor(plan):
    if plan.has_callback or plan.coordinate_bytes > _MAX_FACTOR_BYTES:
        return plan.output.runtime.factor(coordinates(plan))
    return _cached_factor(plan)


@lru_cache(maxsize=4)
def _cached_factor(plan):
    return plan.output.runtime.factor(coordinates(plan))
