"""Execute a finite operator map without collapsing its mathematical domain or stage settings."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache, cached_property
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

from ..algebra.expression import expression_has_callback
from ..dynamics.preparation import dynamics_owners, operator_flow, prepare_dynamics
from ..measurement.channels import prepare_kraus
from .execution import execution, execution_defaults, validate_selection
from .lowering import lowerer, single_history, storage_owners
from .density_coordinates import basis_batches, grouped_density, pack_columns, ungrouped_density, unpack
from .retention import ByteLRU
from .resident import CoordinateData, dense, imported, kraus_data, linear, retained, scaled
from .factor_states import ProductTerms, factor_kraus, factor_linear_evolution, product_terms

if TYPE_CHECKING:
    from ..maps import _BoundMap
    from .execution import Execution


# The old per-entry limits multiplied by their entry counts gave these
# worst-case payloads. Share the bytes among entries on the same runtime.
@cache
def _matrix_cache(exe):
    return ByteLRU(192 * 2**20, 128, weak_keys=True)


@cache
def _factor_cache(exe):
    return ByteLRU(256 * 2**20, 32, weak_keys=True)


def _resident(values, owner):
    @cache
    def read(exe):
        return imported(values, owner, exe)

    return read


def _columns(values, exe):
    array = dense(values, exe)
    return array.view(values.full_elements, 1) if isinstance(values, ProductTerms) else array


def _ordinary_products(values, exe):
    from .resident import resident_data

    array = resident_data(values.expression(), exe).view(values.full_elements, 1)
    if isinstance(array, CoordinateData):
        n = values.target.dim
        return array, frozenset((i % n, i // n) for i in array.indices)
    return array, None


def _local_products(inner, values, exe):
    """Use the same child map on each complete local operator factor."""
    from ..algebra.linear import _tensor
    from ..algebra.spaces import tensor_quotient
    from .lowering import numeric_value
    from .resident import resident_data
    from .support import support

    source, target = inner.bound.source.space, inner.bound.target.space
    spectator = tensor_quotient(values.source, source)
    if spectator is None:
        return None
    view = product_terms(values.expression(), (source, spectator))
    if view is None:
        return None
    local_cache, terms = {}, []
    for coefficient, (active, rest) in view.terms:
        if active not in local_cache:
            def read(lane):
                return resident_data(active, lane).view(source.dim**2, 1)

            result, proved = inner.apply(read, support(active))
            if isinstance(result, ProductTerms):
                local = result.expression()
            else:
                local = numeric_value(result.view(target.dim, target.dim), exe, target, target,
                                      single_history=inner.single, support=proved)._expression
            local_cache[active] = local
        terms.append((coefficient, (local_cache[active], rest)))
    result = ProductTerms(target & spectator, target & spectator,
                          ((target, target), (spectator, spectator)), tuple(terms))
    if result.profitable(gram=False):
        return result, None
    return _ordinary_products(result, exe)


@dataclass(frozen=True)
class _MapExecution:
    binding: ReferenceType[_BoundMap]
    output: Execution
    children: tuple[_MapExecution, ...] = ()
    export: bool = False

    @property
    def bound(self):
        # The operation holds its bound root and hence all child bindings.
        return self.binding()

    @cached_property
    def _hash(self):
        # Cache matrices/factors by actual stage environments, not by unused defaults.
        return hash((self.binding, self.output, self.children, self.export))

    def __hash__(self):
        return self._hash

    @cached_property
    def first(self):
        if self.export or self.bound.kind in ("local", "scale"):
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
    def contains_evolution(self):
        return self.bound.kind == "evolution" or any(child.contains_evolution for child in self.children)

    @cached_property
    def has_callback(self):
        if self.children:
            return any(child.has_callback for child in self.children)
        if self.bound.kind != "evolution":
            return False
        interval = self.bound.terms[0]
        return bool(interval.duration) and any(
            expression_has_callback(term) for term in interval.model._coherent_terms + interval.model._collapse_terms
        )

    @property
    def coordinate_bytes(self):
        return self.bound.source.dim * self.bound.target.dim * (8 if self.output.fp32 else 16)

    def apply(self, read, support=None):
        """Apply to this input and return its proved output support separately.

        The binding and all matrix/LU caches keep the map's full mathematical
        endpoints. Only an evolution leaf chooses compressed coordinates for
        this particular input; a later input can select a different closure.
        """
        part, exe = self.bound, self.output
        kind, terms = part.kind, part.terms
        r = exe.runtime
        # A matrix assembled from individually integrated basis columns need
        # not meet the error request on a new RHS. Each evolution flow owns
        # reuse of endpoints that are accurate over the whole operator space.
        if kind in ("add", "subtract", "compose") and self.homogeneous and not self.contains_evolution:
            if (matrix := _matrix_cache(exe).get(self)) is not None:
                return r.matmul(matrix, _columns(read(exe), exe)), None
        if self.export:
            (child,) = self.children
            values, proved = child.apply(read, support)
            return imported(values, child.output, exe), proved
        if kind == "compose":
            left, right = self.children
            middle, proved = right.apply(read, support)
            return left.apply((lambda _: middle) if self.homogeneous else _resident(middle, right.output), proved)
        if kind in ("add", "subtract"):
            from .support import union_support

            left, right = self.children
            a, support_a = left.apply(read, support)
            a = imported(a, left.output, exe)
            if right is left and not self.has_callback:
                b, support_b = a, support_a
            else:
                b, support_b = right.apply(read, support)
                b = imported(b, right.output, exe)
            proved = union_support(support_a, support_b)
            return linear([a, b], [1, 1 if kind == "add" else -1], exe), proved
        if kind == "scale":
            (child,) = self.children
            values, proved = child.apply(read, support)
            if terms[1] == 0:
                columns = 1 if isinstance(values, ProductTerms) else values.cols
                return CoordinateData(r.full(0, 1, 0), (), part.target.dim, columns), frozenset()
            return scaled(values, terms[1], exe), (frozenset() if terms[1] == 0 else proved)
        if kind == "local":
            (inner,) = self.children
            _, axes, output_axes = terms
            values = read(inner.first)
            if isinstance(values, ProductTerms):
                result = _local_products(inner, values, exe)
                if result is not None:
                    return result

            @cache
            def grouped(lane):
                # One column for each spectator bra/ket pair, including
                # different configurations of a common spectator space.
                return grouped_density(lane, _columns(read(lane), lane), part.source.space, axes)

            acted, _ = inner.apply(grouped)
            acted = dense(acted, exe)
            batches = acted.cols // (part.target.space.dim // inner.bound.target.space.dim)**2
            return ungrouped_density(exe, acted, part.target.space, output_axes, batches), None

        values = read(exe)
        if kind == "identity":
            return values, support
        if kind == "coordinates":
            return r.matmul(coordinates(self), _columns(values, exe)), None
        if kind == "evolution":
            interval = terms[0]
            if not interval.segments or support == frozenset():
                return values, support
            if isinstance(values, ProductTerms):
                result = (None if interval.adapter is not None else factor_linear_evolution(
                    values, interval.model._on(part.source.space), exe, interval.segments, interval.options, terms[1]))
                if result is not None:
                    return result, None
                values, support = _ordinary_products(values, exe)
            from .effective_space import effective_coordinates

            actual = (part.source if exe.backend == "qutip" or interval.adapter is not None else
                      effective_coordinates(interval.model._on(part.source.space), silent=terms[1], support=support))
            flow = _evolution_flow(part, exe, actual)
            if flow is not None:
                packed = pack_columns(actual, values, exe)
                options = interval.options
                for start, duration in interval.segments:
                    packed = flow.apply(packed, start, duration, **options)
                dimension, columns = part.target.dim, values.cols
                positions = (None if not actual.restricted else actual.positions if columns == 1 else
                             tuple(i + dimension * c for c in range(columns) for i in actual.positions))
                values = retained(packed.view(packed.size, 1), positions, part.target.dim, values.cols, exe)
            return values, actual.support

        assert kind == "kraus"
        if isinstance(values, ProductTerms):
            result = factor_kraus(values.expression(), part.support_terms, exe)
            if result is not None:
                return product_terms(result._expression), None
            values, support = _ordinary_products(values, exe)
        if isinstance(values, CoordinateData) and values.cols == 1:
            compact = kraus_data(part.support_terms, values.view(part.source.space.dim, part.source.space.dim), exe)
            if compact is not None:
                proof = compact.support if isinstance(compact, CoordinateData) else None
                return compact.view(part.target.dim, 1), proof
        values = dense(values, exe)
        actions = _kraus_actions(exe)
        operators = actions.get(part)
        if operators is None:
            operators = prepare_kraus(lowerer(exe), terms[0])
            actions.put(part, operators, 0)
        _, placement = terms
        from .support import kraus_support

        proved = kraus_support(part.support_terms, support)
        if placement is not None:
            axes, output_axes = placement
            columns = grouped_density(exe, values, part.source.space, axes)
            acted = r.kraus_columns(operators, columns)
            return ungrouped_density(exe, acted, part.target.space, output_axes, values.cols), proved
        return r.kraus_columns(operators, values), proved


def _kraus_storage(bound):
    terms = tuple(k._expression for k in bound.terms[0])
    return storage_owners(*terms), single_history(*terms)


def select_plan(bound, owners, backend, device, precision):
    defaults = execution_defaults()
    if backend is device is precision is None:
        return bound.plan(frozenset(owners), defaults, None, None, None)
    backend = validate_selection(backend, device, precision)
    plan = bound.plan(frozenset(owners), defaults, backend, device, precision)
    output = execution(backend, device=device, precision=precision, owners=(plan.output,), defaults=defaults)
    if output is plan.output:
        return plan
    return bound.export_plan(plan, output)


def export_plan(plan, output):
    return _MapExecution(plan.binding, output, (plan,), export=True)


def build_plan(binding, owners, defaults, backend, device, precision):
    bound = binding()
    kind, terms = bound.kind, bound.terms
    options = defaults, backend, device, precision
    if kind == "compose":
        left, right = terms
        right = right.plan(owners, *options)
        left = left.plan(frozenset((right.output,)), *options)
        return _MapExecution(binding, left.output, (left, right))
    if kind in ("add", "subtract"):
        left, right = (term.plan(owners, *options) for term in terms)
        output = execution(backend, device=device, precision=precision,
                           owners=(left.output, right.output), defaults=defaults)
        return _MapExecution(binding, output, (left, right))
    if kind in ("local", "scale"):
        inner = terms[0].plan(owners, *options)
        return _MapExecution(binding, inner.output, (inner,))
    if kind == "evolution":
        interval = terms[0]
        if interval.duration:
            owners = owners | dynamics_owners(interval.model)
    elif kind == "kraus":
        owners = owners | _kraus_storage(bound)[0]
    stage_backend, stage_device, stage_precision = bound.selection
    if stage_backend is not None:
        backend = stage_backend
        device = None if backend != "cuda" else (device if stage_device is None else stage_device)
    precision = stage_precision or precision
    return _MapExecution(binding, execution(backend, device=device, precision=precision, owners=owners, defaults=defaults))


def _evolution_flow(bound, exe, actual=None):
    interval, silent = bound.terms
    if not interval.duration:
        return None
    model = prepare_dynamics(interval.model, bound.source.space, exe, interval.adapter)
    return operator_flow(model, bound.source if actual is None else actual, silent)


@cache
def _kraus_actions(exe):
    # Keep the historical entry limit; prepared operator actions may be structured.
    return ByteLRU(0, 32, weak_keys=True)


class _Materialization:
    """Numerical operands shared by one explicit matrix evaluation."""

    def __init__(self, root):
        self.references = Counter()
        self.shared = {}
        pending = [root]
        while pending:
            parent = pending.pop()
            if (parent.export or parent.bound.kind == "scale" or
                    parent.homogeneous and parent.bound.kind in ("compose", "add", "subtract")):
                for child in parent.children:
                    if not child.has_callback:
                        self.references[child] += 1
                        if self.references[child] > 1:
                            continue
                        hit = _matrix_cache(child.output).get(child)
                        if hit is not None:
                            # The cached matrix replaces its whole subtree.
                            # Hold it until use even if a sibling evicts it.
                            self.shared[child] = hit
                            continue
                    pending.append(child)

    def operand(self, part):
        if part.has_callback:
            return self.materialize(part)
        value = self.shared.get(part)
        if value is None:
            value = self.materialize(part)
            _matrix_cache(part.output).put(part, value, part.coordinate_bytes)
        if self.references[part] > 1:
            self.shared[part] = value
            self.references[part] -= 1
        else:
            self.shared.pop(part, None)
        return value

    def materialize(self, part):
        bound, exe = part.bound, part.output
        kind = bound.kind
        if part.export:
            (child,) = part.children
            return exe.import_array(child.output, self.operand(child))
        if kind == "scale":
            (child,) = part.children
            return exe.runtime.linear([self.operand(child)], [bound.terms[1]])
        if kind == "coordinates":
            return exe.runtime.upload(bound.target.dim, bound.source.dim, bound.terms[0])
        if kind == "identity":
            return lowerer(exe).identity(bound.source.dim)
        if kind == "evolution":
            interval = bound.terms[0]
            flow = _evolution_flow(bound, exe)
            if flow is None:
                return lowerer(exe).identity(bound.source.dim)
            options = interval.options
            start, duration = interval.segments[0]
            matrix = flow.matrix(start, duration, **options)
            for start, duration in interval.segments[1:]:
                matrix = flow.apply(matrix, start, duration, **options)
            return matrix
        if part.homogeneous and kind in ("compose", "add", "subtract"):
            left, right = (self.operand(term) for term in part.children)
            if kind == "compose":
                return exe.runtime.matmul(left, right)
            return exe.runtime.linear([left, right], [1, 1 if kind == "add" else -1])
        workspace = max(bound.source.space.dim**2, bound.target.space.dim**2)
        basis = basis_batches(part.first, bound.source.dim, workspace)
        return exe.runtime.join_columns(bound.target.dim,
            [_columns(part.apply(_resident(batch, part.first))[0], exe) for batch in basis])


def coordinates(plan):
    if (value := _matrix_cache(plan.output).get(plan)) is not None:
        return value
    return _Materialization(plan).operand(plan)


def factor(plan):
    cache = _factor_cache(plan.output)
    if (factorization := cache.get(plan)) is not None:
        return factorization
    # The LU owns its numerical storage. A solve can use an explicitly
    # requested matrix, but does not need to keep a second square payload.
    matrix = _matrix_cache(plan.output).get(plan)
    if matrix is None:
        matrix = _Materialization(plan).materialize(plan)
    factorization = plan.output.runtime.factor(matrix)
    if not plan.has_callback:
        # Dense LU and at most two arrays of pivot indices (host or device).
        cache.put(plan, factorization, plan.coordinate_bytes + 16 * plan.bound.source.dim)
    return factorization
