"""Exact finite products in the existing expression and Runtime contracts.

There is deliberately no second resident state type.  A product or a finite
product sum is an ordinary tensor/add/scale expression whose numerical leaves
are the same buffers used elsewhere.  This module obtains a bounded execution
view of that expression.  It never discovers rank by looking for small values.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import exp, fsum, isfinite, log, prod, sqrt

from ..algebra.expression import Expression, expression_timed
from ..algebra.linear import Ket, dag, from_node
from ..algebra.placement import resolve_ambient
from ..algebra.space_base import UNIT
from ..algebra.spaces import factors, identities, identity, tensor_product
from ..algebra.states import DensityOperator, density_expression
from .retention import ByteLRU


_ONE = Expression("scalar", (1 + 0j,), UNIT, UNIT)
_VIEWS = ByteLRU(16 * 2**20, 256, weak_keys=True)
_ALIGNMENTS = ByteLRU(16 * 2**20, 128, weak_keys=True)
_VALIDATED = ByteLRU(2**20, 256, weak_keys=True)
# This bounds expression references, not a particular Hilbert dimension.
_REFERENCE_BUDGET = 16 * 2**20 // 256


class _Unfactored(Exception):
    pass


def _coefficient(a, b):
    if a is _ONE:
        return b
    if b is _ONE:
        return a
    if a.operation == b.operation == "scalar":
        return Expression("scalar", (a.args[0] * b.args[0],), UNIT, UNIT)
    return Expression("mul", (a, b), UNIT, UNIT)


def _dual(expr):
    return dag(from_node(expr))._expression


@lru_cache(maxsize=256)
def _tensor_contract(left_source, left_target, right_source, right_target):
    source, target = left_source & right_source, left_target & right_target
    swap = (factors(right_source) + factors(left_source) == factors(source) and
            factors(right_target) + factors(left_target) == factors(target))
    return source, target, swap


def _product(terms):
    terms = iter(terms)
    result = next(terms, _ONE)
    for term in terms:
        source, target, swap = _tensor_contract(result.source, result.target, term.source, term.target)
        args = (term, result) if swap else (result, term)
        result = Expression("tensor", args, source, target)
    return result


def _active(expr):
    return identities(expr.source) | identities(expr.target)


def _components(supports):
    groups = []
    for support in supports:
        if not support:
            continue
        current, kept = set(support), []
        for group in groups:
            if current & group:
                current.update(group)
            else:
                kept.append(group)
        groups = [*kept, current]
    return tuple(frozenset(group) for group in sorted(groups, key=lambda group: tuple(sorted(group))))


def _composed(left, right):
    """Compose complete tensor maps, joining every overlapping physical factor.

    The intermediate endpoints must match in each group.  This is intentionally
    narrower than extending arbitrary local algebra into a projected sector.
    """
    groups = _components(_active(term) for term in (*left, *right))
    output = []
    coefficient = _ONE
    for group in groups:
        a = _product(term for term in left if _active(term) <= group)
        b = _product(term for term in right if _active(term) <= group)
        if a.source != b.target:
            raise _Unfactored
        if a is _ONE or a.operation == "identity":
            value = b
        elif b is _ONE or b.operation == "identity":
            value = a
        else:
            value = Expression("compose", (a, b), b.source, a.target)
        if value.source is value.target is UNIT:
            coefficient = _coefficient(coefficient, value)
        else:
            output.append(value)
    return coefficient, tuple(output)


def _raw_products(expr, partition=None):
    limit = min(_REFERENCE_BUDGET, max(1, expr.source.dim * expr.target.dim))
    memo = {}
    if partition is None:
        local_groups = _components(identities(part) for part in (*factors(expr.source), *factors(expr.target)))
    else:
        local_groups = tuple(identities(part) if not isinstance(part, tuple) else
                             identities(part[0]) | identities(part[1]) for part in partition)

    def bounded(terms):
        terms = tuple(terms)
        if len(terms) > limit or sum(1 + len(term) for _, term in terms) > _REFERENCE_BUDGET:
            raise _Unfactored
        return terms

    def cross(a, b, compose=False):
        if len(a) * len(b) > limit:
            raise _Unfactored
        output = []
        for ca, left in a:
            for cb, right in b:
                coefficient = _coefficient(ca, cb)
                if compose:
                    extra, parts = _composed(left, right)
                    coefficient = _coefficient(coefficient, extra)
                else:
                    parts = left + right
                output.append((coefficient, parts))
        return bounded(output)

    def visit(node):
        if node in memo:
            return memo[node]
        if node.source is node.target is UNIT:
            result = ((node, ()),)
        else:
            operation, args = node.operation, node.args
            if operation == "scale":
                result = tuple((_coefficient(args[0], c), parts) for c, parts in visit(args[1]))
            elif any(_active(node) <= group for group in local_groups):
                # An additive local state or mixed operator is one factor;
                # distributing its internal coordinates would create rank
                # growth without exposing another independent subsystem.
                result = ((_ONE, (node,)),)
            elif operation == "tensor":
                result = cross(visit(args[0]), visit(args[1]))
            elif operation == "add":
                result = bounded((*visit(args[0]), *visit(args[1])))
            elif operation == "dag":
                result = tuple((_dual(c), tuple(_dual(part) for part in parts))
                               for c, parts in visit(args[0]))
            elif operation == "compose":
                result = cross(visit(args[0]), visit(args[1]), compose=True)
            elif operation == "identity" and len(factors(node.source)) > 1:
                result = ((_ONE, tuple(identity(part)._expression for part in factors(node.source))),)
            elif operation == "lift":
                inner, axes = args
                spectators = tuple(identity(part)._expression for i, part in enumerate(factors(node.source))
                                   if i not in axes)
                result = tuple((c, parts + spectators) for c, parts in visit(inner))
            elif operation == "zero":
                result = ()
            else:
                result = ((_ONE, (node,)),)
        memo[node] = result
        return result

    return visit(expr)


@dataclass(frozen=True)
class ProductTerms:
    """A temporary execution view; leaves retain complete mathematical endpoints."""

    source: object
    target: object
    groups: tuple
    terms: tuple

    @cached_property
    def elements(self):
        # Count shared numerical leaves once, including compact local buffers.
        unique = {term for _, parts in self.terms for term in parts}
        return sum(_stored_elements(term) for term in unique)

    @property
    def full_elements(self):
        return self.source.dim * self.target.dim

    @cached_property
    def gram_work(self):
        from .support import support

        def coordinates(part):
            if part.operation == "buffer":
                return _stored_elements(part)
            proved = support(part)
            return part.source.dim * part.target.dim if proved is None else len(proved)

        sizes = [max(coordinates(parts[k]) for _, parts in self.terms) for k in range(len(self.groups))]
        return len(self.terms)**2 * sum(sizes)

    def profitable(self, *, gram=True, dispatch=False):
        # The product path also dispatches one action per term and factor and
        # retains that many expression operands. Price those visits alongside
        # the Gram contraction: fewer stored values alone is insufficient for
        # a short call. All quantities follow the actual expression and proved
        # coordinates; there is no fixed Hilbert-dimension cutoff.
        visits = 1 + len(self.terms) * len(self.groups) if dispatch else 1
        return len(self.groups) > 1 and self.elements < self.full_elements and (
            not gram or self.gram_work * visits < self.full_elements)

    def expression(self):
        result = None
        for coefficient, parts in self.terms:
            term = _product(parts)
            if coefficient is not _ONE:
                term = Expression("scale", (coefficient, term), term.source, term.target)
            result = term if result is None else Expression("add", (result, term), self.source, self.target)
        if result is None:
            result = Expression("zero", (), self.source, self.target)
        result = result.with_scope()
        if all(result is not part for _, parts in self.terms for part in parts):
            _VIEWS.put(result, self, 256 * sum(1 + len(parts) for _, parts in self.terms))
        return result


def _stored_elements(expr):
    if expr.operation == "buffer":
        value = expr.args[1]
        return value.values.size if hasattr(value, "values") else value.size
    return expr.source.dim * expr.target.dim


def _aligned(source, target, raw, partition=None):
    supports = (_active(part) for _, parts in raw for part in parts)
    groups = (_components(supports) if partition is None else
              tuple(identities(part) if not isinstance(part, tuple) else identities(part[0]) | identities(part[1])
                    for part in partition))
    rows, endpoints = [], None
    for coefficient, parts in raw:
        grouped = []
        for group in groups:
            included = tuple(part for part in parts if _active(part) <= group)
            if any(_active(part) & group and not _active(part) <= group for part in parts):
                raise _Unfactored
            grouped.append(_product(included))
        actual = tuple((part.source, part.target) for part in grouped)
        if endpoints is not None and endpoints != actual:
            raise _Unfactored
        endpoints = actual
        rows.append((coefficient, tuple(grouped)))
    if endpoints is None:
        return None
    if tensor_product(*(a for a, _ in endpoints)) != source or tensor_product(*(b for _, b in endpoints)) != target:
        raise _Unfactored
    # The same leaves represent the same exact mathematical product; merging
    # these coefficients is symbolic arithmetic, not a numerical rank test.
    merged = {}
    for coefficient, parts in rows:
        merged[parts] = (coefficient if parts not in merged else
                         Expression("add", (merged[parts], coefficient), UNIT, UNIT))
    rows = tuple((c, p) for p, c in merged.items())
    for axis in range(len(endpoints)):
        shared = {}
        for coefficient, parts in rows:
            key = parts[:axis] + parts[axis + 1:]
            shared.setdefault(key, []).append((coefficient, parts))
        combined = []
        for items in shared.values():
            if len(items) == 1 or any(expression_timed(c) for c, _ in items):
                combined.extend(items)
                continue
            local = None
            for coefficient, parts in items:
                term = parts[axis]
                if coefficient is not _ONE:
                    term = Expression("scale", (coefficient, term), term.source, term.target)
                local = term if local is None else Expression("add", (local, term), term.source, term.target)
            parts = list(items[0][1])
            parts[axis] = local
            combined.append((_ONE, tuple(parts)))
        rows = tuple(combined)
    return ProductTerms(source, target, endpoints, rows)


def product_terms(expr, partition=None):
    """Return exact products, or None when endpoint/work bounds prevent it.

    ``partition`` is an internal tuple of physical spaces (or endpoint pairs).
    It may merge factors but never split an opaque joint numerical operand.
    """
    expr = resolve_ambient(expr)
    if expr.operation in ("array", "buffer", "csr", "basis", "indices", "include", "zero"):
        return None
    if partition is not None:
        partition = tuple(partition)
        known = _VIEWS.get(expr)
        if known and (known.groups == partition or
                      all(a is UNIT or a == b for a, b in known.groups) and
                      tuple(b for _, b in known.groups) == partition):
            return known
        alignments = _ALIGNMENTS.get(expr)
        if alignments is not None and partition in alignments:
            return alignments[partition]
    if partition is None and (known := _VIEWS.get(expr)) is not None:
        return None if known is False else known
    if partition is None and len(factors(expr.source)) < 2 and len(factors(expr.target)) < 2:
        return None
    try:
        result = _aligned(expr.source, expr.target, _raw_products(expr, partition), partition)
    except _Unfactored:
        if partition is None:
            _VIEWS.put(expr, False, 0)
        return None
    if partition is not None:
        if result is not None and len(result.groups) > 1:
            alignments = dict(_ALIGNMENTS.get(expr) or {})
            if len(alignments) >= 4:
                alignments.pop(next(iter(alignments)))
            alignments[partition] = result
            size = 256 * sum(1 + len(parts) for value in alignments.values() for _, parts in value.terms)
            _ALIGNMENTS.put(expr, alignments, size)
        return result
    if (partition is None and result is not None and len(result.groups) > 1 and
            all(expr is not part for _, parts in result.terms for part in parts)):
        _VIEWS.put(expr, result, 256 * sum(1 + len(parts) for _, parts in result.terms))
    elif partition is None:
        _VIEWS.put(expr, False, 0)
    return result


def operator_products(expr, partition):
    view = product_terms(expr, partition)
    return None if view is None else view.terms


def _values(view, exe, *, preserve=False):
    from .lowering import lowerer
    from .resident import resident_data

    lower = lowerer(exe)
    values = {part: resident_data(part, exe) if preserve else lower(part)
              for _, parts in view.terms for part in parts}
    coefficients = tuple(c.args[0] if c.operation == "scalar" else lower.scalar(c) for c, _ in view.terms)
    return coefficients, tuple(tuple(values[part] for part in parts) for _, parts in view.terms)


def _sum_complex(values):
    values = tuple(values)
    return complex(fsum(z.real for z in values), fsum(z.imag for z in values))


def _common(a, b):
    if a.groups == b.groups:
        return a, b
    supports = (_active(part) for view in (a, b) for _, parts in view.terms for part in parts)
    groups = _components(supports)
    # Supply endpoint pairs to preserve rectangular maps and contractions.
    representative = a.terms[0][1]
    partition = tuple((tensor_product(*(part.source for part in representative if _active(part) <= group)),
                       tensor_product(*(part.target for part in representative if _active(part) <= group)))
                      for group in groups)
    return (_aligned(a.source, a.target, a.terms, partition),
            _aligned(b.source, b.target, b.terms, partition))


def inner_products(a, b, exe):
    """Full complex Gram contraction, including every interference term."""
    if (a.source, a.target) != (b.source, b.target):
        raise ValueError("factor inner product requires equal endpoints")
    same = a is b or a == b
    a, b = _common(a, b)
    from .resident import inner

    ca, va = _values(a, exe, preserve=True)
    cb, vb = (ca, va) if same else _values(b, exe, preserve=True)
    overlaps = {}

    def overlap(x, y):
        key = id(x), id(y)
        if key not in overlaps:
            overlaps[key] = inner(x, y, exe)
        return overlaps[key]

    terms = tuple(c.conjugate() * d * prod(overlap(x, y) for x, y in zip(u, v, strict=True))
                  for c, u in zip(ca, va, strict=True) for d, v in zip(cb, vb, strict=True))
    def full_inner():
        left = materialize_products(a, exe)
        right = left if same else materialize_products(b, exe)
        return exe.runtime.dot(left, right)

    if any(not isfinite(term.real) or not isfinite(term.imag) for term in terms):
        return full_inner()
    try:
        value = _sum_complex(terms)
        magnitude = fsum(abs(term) for term in terms)
    except (ValueError, OverflowError):
        return full_inner()
    if same and magnitude and value.real <= 64 * exe.epsilon * magnitude:
        # A tiny residual of large Gram terms is an ill-conditioned way to
        # obtain a probability.  Sum the actual coordinates instead; this is
        # an exact representation change, never a rank or amplitude cutoff.
        return full_inner()
    return value


def factor_inner(left, right, exe):
    a, b = product_terms(left), product_terms(right)
    if a is None or b is None or not a.profitable() or not b.profitable():
        return None
    return inner_products(a, b, exe)


def trace_products(view, exe):
    if view.source != view.target:
        raise ValueError("factor trace requires an endomorphism")
    from .resident import trace_data

    coefficients, values = _values(view, exe, preserve=True)
    return _sum_complex(c * prod(trace_data(part, exe) for part in parts)
                        for c, parts in zip(coefficients, values, strict=True))


def factor_trace(expr, exe):
    view = product_terms(expr)
    return None if view is None or not view.profitable(gram=False) else trace_products(view, exe)


def factor_scalar(expr, exe):
    """Recognize a complete bra-ket contraction before the full ket is lowered."""
    if expr.operation != "compose" or expr.source is not UNIT or expr.target is not UNIT:
        return None
    left, right = expr.args
    if left.target is not UNIT or right.source is not UNIT:
        return None
    return factor_inner(_dual(left), right, exe)


def _resident_expression(view, exe):
    from .lowering import lowerer, numeric_value, single_history
    from .resident import resident_data
    from .support import support

    prepared = {}
    terms = []
    for coefficient, parts in view.terms:
        local = []
        for part in parts:
            if part not in prepared:
                values = resident_data(part, exe)
                prepared[part] = numeric_value(values, exe, part.source, part.target,
                    single_history=single_history(part), support=support(part))._expression
            local.append(prepared[part])
        coefficient = Expression("scalar", (lowerer(exe).scalar(coefficient),), UNIT, UNIT)
        terms.append((coefficient, tuple(local)))
    return ProductTerms(view.source, view.target, view.groups, tuple(terms)).expression()


def factor_action(operator, state, exe):
    """Apply one complete coherent amplitude and retain affordable products.

    ``operator`` and ``state`` are already endpoint-resolved Expressions.
    A sum inside an amplitude stays coherent throughout this operation.
    """
    if operator.source != state.target:
        return None
    expr = Expression("compose", (operator, state), state.source, operator.target)
    view = product_terms(expr)
    if view is None or not view.profitable():
        return None
    return from_node(_resident_expression(view, exe))


def factor_kraus(state, amplitudes, exe, *, keep_pure=False):
    """Apply a Kraus group to one expression without dropping cross terms.

    A single selected amplitude may return a ket.  Multiple unobserved Kraus
    alternatives return their exact density sum, as in the existing contract.
    No normalization or probability interpretation is imposed here.
    """
    amplitudes = tuple(amplitudes)
    if not amplitudes:
        return None
    pure = state.source is UNIT
    if pure and keep_pure and len(amplitudes) == 1:
        return factor_action(amplitudes[0], state, exe)
    projected = (Expression("compose", (state, _dual(state)), state.target, state.target)
                 if pure else state)
    combined = None
    for operator in amplitudes:
        if operator.source != projected.target:
            return None
        left = Expression("compose", (operator, projected), projected.source, operator.target)
        term = Expression("compose", (left, _dual(operator)), operator.target, operator.target)
        combined = term if combined is None else Expression("add", (combined, term), term.source, term.target)
    view = product_terms(combined)
    if view is None or not view.profitable(gram=False):
        return None
    return from_node(_resident_expression(view, exe))


def factor_normalized(state, weight, exe, *, positive=False):
    """Normalize the complete weighted branch, never its separate product terms."""
    view = product_terms(state._expression)
    if view is None:
        return None
    pure = isinstance(state, Ket)
    if not isfinite(weight) or weight <= 0:
        raise ValueError("cannot normalize a zero or nonfinite branch")
    from .lowering import numeric_value
    from .resident import inner, scaled

    coefficients, values = _values(view, exe, preserve=True)
    # Normalize numerical factors only while transferring every norm to its
    # complex coefficient.  The full Gram weight remains the sole branch
    # normalization.  This prevents large reciprocal probabilities from
    # overflowing an FP32 scale before they meet a tiny local amplitude.
    denominator = (0.5 if pure else 1.0) * log(weight)
    max_scale = 3.4028234663852886e38 if exe.fp32 else 1.7976931348623157e308
    prepared, terms = {}, []
    for coefficient, arrays, (_, parts) in zip(coefficients, values, view.terms, strict=True):
        logarithm = log(abs(coefficient)) - denominator if coefficient else 0.0
        local = []
        for part, value in zip(parts, arrays, strict=True):
            if part not in prepared:
                norm = sqrt(max(0.0, inner(value, value, exe).real))
                if norm and norm != 1:
                    if norm < 1 / max_scale:
                        step = 1 / sqrt(norm)
                        value = scaled(scaled(value, step, exe), step, exe)
                    else:
                        value = scaled(value, 1 / norm, exe)
                prepared[part] = norm, numeric_value(value, exe, part.source, part.target)._expression
            norm, expression = prepared[part]
            local.append(expression)
            if norm:
                logarithm += log(norm)
        balanced = 0j if not coefficient else coefficient / abs(coefficient) * exp(logarithm)
        terms.append((Expression("scalar", (balanced,), UNIT, UNIT), tuple(local)))
    expr = ProductTerms(view.source, view.target, view.groups, tuple(terms)).expression()
    return density_expression(expr, positive_by_construction=True) if positive and not pure else from_node(expr)


def factor_partial_trace(state, over, exe):
    """Contract physical factors with all cross terms of a finite ket sum."""
    from .lowering import changed_precision
    from .resident import resident_data, trace_data

    expr = state._expression
    initial = product_terms(expr)
    if initial is None or not initial.profitable(gram=False):
        return None
    pure = isinstance(state, Ket)
    if pure:
        expr = Expression("compose", (expr, _dual(expr)), expr.target, expr.target)
    view = product_terms(expr)
    if view is None or not view.profitable(gram=False):
        return None
    discarded = identities(over)
    output = []
    cache = {}
    for coefficient, parts in view.terms:
        kept = []
        for part in parts:
            active = identities(part.source)
            if not active & discarded:
                kept.append(part)
            elif active <= discarded:
                if part not in cache:
                    weight = trace_data(resident_data(part, exe), exe)
                    cache[part] = Expression("scalar", (weight,), UNIT, UNIT)
                coefficient = _coefficient(coefficient, cache[part])
            else:
                # A previously joined factor can still be reduced locally.
                # The standard trace operation proves its complete context.
                local_over = tensor_product(*(factor for factor in factors(over)
                                               if identities(factor) <= active))
                if identities(local_over) != active & discarded:
                    return None
                if part not in cache:
                    from .subsystems import partial_trace

                    cache[part] = partial_trace(from_node(part), over=local_over, backend=exe.backend,
                                               device=exe.device, precision=exe.precision)._expression
                reduced = cache[part]
                if reduced.source is reduced.target is UNIT:
                    coefficient = _coefficient(coefficient, reduced)
                else:
                    kept.append(reduced)
        output.append((coefficient, tuple(kept)))
    first = output[0][1]
    source = tensor_product(*(part.source for part in first))
    target = tensor_product(*(part.target for part in first))
    result = _aligned(source, target, tuple(output))
    if result is None:
        return None
    expr = _resident_expression(result, exe)
    positive = pure or (isinstance(state, DensityOperator) and state._positive_by_construction
                        and not changed_precision(state._expression, exe))
    return (density_expression(expr, positive_by_construction=positive)
            if target is not UNIT and isinstance(state, (Ket, DensityOperator)) else from_node(expr))


def materialize_products(view, exe):
    """The single exact fallback boundary for an execution view."""
    from .lowering import lowerer

    return lowerer(exe)(view.expression())


def imported_products(view, owner, exe):
    from .lowering import move_value

    if exe.compatible(owner):
        return view
    terms = tuple((move_value(from_node(c), exe)._expression,
                   tuple(move_value(from_node(part), exe)._expression for part in parts))
                  for c, parts in view.terms)
    return ProductTerms(view.source, view.target, view.groups, terms)


def scaled_products(view, coefficient):
    return _rescale(view, coefficient)


def linear_products(values, coefficients, exe):
    """Share the existing map's add/subtract operation across representations."""
    from .resident import dense

    if not all(isinstance(value, ProductTerms) for value in values):
        full = [dense(value, exe) for value in values]
        # A map's ordinary coordinates are column-stacked; product views keep
        # mathematical endpoints and have no independent public array shape.
        full = [value.view(value.size, 1) for value in full]
        return exe.runtime.linear(full, coefficients)
    rows = tuple((_coefficient(Expression("scalar", (complex(weight),), UNIT, UNIT), c), parts)
                 for value, weight in zip(values, coefficients, strict=True) for c, parts in value.terms)
    result = _aligned(values[0].source, values[0].target, rows)
    if result is None or not result.profitable(gram=False):
        full = [materialize_products(value, exe).view(value.full_elements, 1) for value in values]
        return exe.runtime.linear(full, coefficients)
    return result


def _rescale(view, value):
    coefficient = Expression("scalar", (complex(value),), UNIT, UNIT)
    return ProductTerms(view.source, view.target, view.groups,
                        tuple((_coefficient(coefficient, c), parts) for c, parts in view.terms))


def _unit_weight(weight, tolerance, pure):
    if not isfinite(weight.real) or not isfinite(weight.imag) or abs(weight.imag) > tolerance:
        raise ValueError("state has invalid normalization")
    value = weight.real
    if value <= 0 or abs(value - 1) > tolerance:
        raise ValueError("ket must have unit norm" if pure else "density must have unit trace")
    return value


def validate_products(view, state, exe):
    """Validate the full state; local normalization is never an independence assumption."""
    from .lowering import changed_precision, lowerer, single_history

    if _VALIDATED.get(state._expression) is exe:
        return True
    pure = isinstance(state, Ket)
    tolerance = exe.state_tolerance(state.space.dim, single_history=single_history(state._expression))
    if pure:
        _unit_weight(inner_products(view, view, exe), tolerance, True)
        _VALIDATED.put(state._expression, exe, 64)
        return True
    _unit_weight(trace_products(view, exe), tolerance, False)
    if state._positive_by_construction and not changed_precision(state._expression, exe):
        _VALIDATED.put(state._expression, exe, 64)
        return True
    if len(view.terms) != 1:
        return False
    # A tensor product can have complex local trace conventions.  Move each
    # trace into the global coefficient before testing local positive factors.
    _, values = _values(view, exe)
    r = exe.runtime
    for part in values[0]:
        weight = r.trace(part)
        if not weight:
            return False
        try:
            r.validate(r.linear([part], [1 / weight]), False, True,
                       exe.state_tolerance(part.rows, single_history=single_history(state._expression)))
        except ValueError:
            return False
    _VALIDATED.put(state._expression, exe, 64)
    return True


@lru_cache(maxsize=128)
def _independent_models(bound):
    from ..dynamics.model import Dynamics
    from .tensor_support import independent_terms, local_terms

    if not bound._coherent_terms and not bound._collapse_terms:
        return tuple((space, None, ()) for space in factors(bound.space))
    groups = independent_terms(bound.space, bound._coherent_terms, bound._collapse_terms)
    if not groups:
        local = local_terms(bound.space, bound._coherent_terms, bound._collapse_terms)
        if local is None:
            return ()
        axes, space, h, l = local
        groups = ((axes, space, h, l, tuple(range(len(l)))),)
    result = tuple((space, Dynamics._from_terms(space, h, l), ids) for _, space, h, l, ids in groups)
    active = set().union(*(identities(space) for space, _, _ in result))
    return result + tuple((part, None, ()) for part in factors(bound.space) if not identities(part) & active)


@lru_cache(maxsize=128)
def _coarsened_models(models, state_groups):
    """Join independent generators only where a state factor cannot be split.

    This uses complete physical endpoints, without inspecting numerical rank.
    Original collapse-channel indices follow their amplitudes into each joined
    model, so selected no-jump channels keep their existing meaning.
    """
    from ..dynamics.model import Dynamics

    supports = tuple(identities(space) for space, _, _ in models)
    groups = _components((*supports, *(identities(source) | identities(target)
                                       for source, target in state_groups)))
    if len(groups) == len(models):
        return models
    result = []
    for group in groups:
        members = tuple(item for item, support in zip(models, supports, strict=True) if support <= group)
        if len(members) == 1:
            result.append(members[0])
            continue
        space = tensor_product(*(part for part, _, _ in members))
        coherent = tuple(term for _, model, _ in members if model is not None
                         for term in model._coherent_terms)
        channels = sorted((channel, term) for _, model, ids in members if model is not None
                          for channel, term in zip(ids, model._collapse_terms, strict=True))
        collapse = tuple(term for _, term in channels)
        joined = Dynamics._from_terms(space, coherent, collapse) if coherent or collapse else None
        result.append((space, joined, tuple(channel for channel, _ in channels)))
    return tuple(result)


def _local_evolution(expr, model, exe, segments, options, pure, silent=()):
    """Pass a local exact problem to the existing prepared generators and flows."""
    from ..dynamics.preparation import operator_flow, prepare_dynamics
    from .density_coordinates import pack
    from .effective_space import amplitude_support, effective_coordinates
    from .lowering import lowerer, numeric_value, single_history
    from .resident import CoordinateData, dense, resident_data, retained
    from .support import support

    if model is None or not segments:
        return expr
    space = expr.target
    bound = model._on(space)
    prepared = prepare_dynamics(model, space, exe)
    coords = resident_data(expr, exe)
    if pure:
        proved = amplitude_support(bound, support(expr))
        positions = tuple(sorted(i for i, _ in proved)) if proved else None
        compact = prepared.generator.compact(positions) if positions else None
        if compact is not None:
            values = (coords.gather(exe, positions) if isinstance(coords, CoordinateData) else
                      exe.runtime.gather(coords, exe.runtime.indices(positions), len(positions), 1))
            for start, duration in segments:
                values = compact.coherent(values, start, duration, **options)
            coords = retained(values, positions, space.dim, 1, exe)
        else:
            for start, duration in segments:
                coords = prepared.generator.coherent(dense(coords, exe), start, duration, **options)
            # General native algorithms can introduce roundoff outside the
            # exact structural support.  Only compact storage certifies zeros.
            proved = None
    else:
        selected = effective_coordinates(bound, support=support(expr), silent=silent)
        proved = selected.support
        flow = operator_flow(prepared, selected, silent)
        packed = pack(selected, coords, exe, check=False)
        for start, duration in segments:
            packed = flow.apply(packed, start, duration, **options)
        coords = retained(packed, selected.positions, space.dim, space.dim, exe)
    return numeric_value(coords, exe, UNIT if pure else space, space,
                         single_history=single_history(expr), support=proved)._expression


def _ready_models(models, exe):
    from ..dynamics.preparation import prepare_dynamics

    try:
        for space, model, _ in models:
            if model is not None:
                prepare_dynamics(model, space, exe)
    except ValueError as error:
        if "Hamiltonian must be Hermitian" not in str(error):
            raise
        # Opposite imaginary multiples of an identity may cancel only in the
        # full H.  That valid model still has its ordinary global execution.
        return False
    return True


def factor_linear_evolution(view, bound, exe, segments, options, silent=()):
    """An input-specific representation of the unchanged full OperatorMap."""
    if exe.backend not in ("native", "cuda") or view.source != view.target:
        return None
    models = _independent_models(bound)
    if len(models) < 2:
        return None
    try:
        view = _aligned(view.source, view.target, view.terms, tuple(space for space, _, _ in models))
    except _Unfactored:
        models = _coarsened_models(models, view.groups)
        if len(models) < 2:
            return None
        try:
            view = _aligned(view.source, view.target, view.terms, tuple(space for space, _, _ in models))
        except _Unfactored:
            return None
    if view is None or not view.profitable(gram=False):
        return None
    if not _ready_models(models, exe):
        return None
    from .lowering import lowerer

    memo, terms = {}, []
    for coefficient, parts in view.terms:
        evolved = []
        for part, (_, model, ids) in zip(parts, models, strict=True):
            local_silent = tuple(i for i, channel in enumerate(ids) if channel in silent)
            key = part, model, local_silent
            if key not in memo:
                memo[key] = _local_evolution(part, model, exe, segments, options, False, local_silent)
            evolved.append(memo[key])
        coefficient = Expression("scalar", (lowerer(exe).scalar(coefficient),), UNIT, UNIT)
        terms.append((coefficient, tuple(evolved)))
    return ProductTerms(view.source, view.target, view.groups, tuple(terms))


def try_factor_evolution(state, bound, exe, segments, options, *, sample=False, rng=None):
    """Execute proved independent factors before any joint state is materialized."""
    if exe.backend not in ("native", "cuda"):
        return None
    if sample:
        view = product_terms(state._expression)
        if not isinstance(state, Ket) or view is None or not view.profitable():
            return None
        from ..backends.structured_ket import try_factor_trajectory
        from ..dynamics.preparation import prepare_dynamics

        return try_factor_trajectory(state, prepare_dynamics(bound, bound.space, exe), segments, options, rng)
    models = _independent_models(bound)
    if len(models) < 2:
        return None
    pure = isinstance(state, Ket)
    view = product_terms(state._expression, tuple(space for space, _, _ in models))
    if view is None:
        natural = product_terms(state._expression)
        if natural is None:
            return None
        models = _coarsened_models(models, natural.groups)
        if len(models) < 2:
            return None
        view = product_terms(state._expression, tuple(space for space, _, _ in models))
    if view is None or not view.profitable(dispatch=True):
        return None
    if not _ready_models(models, exe):
        return None
    if not validate_products(view, state, exe):
        return None
    density_output = not pure or bool(bound._collapse_terms)
    if pure and density_output:
        projected = Expression("compose", (state._expression, _dual(state._expression)), state.space, state.space)
        view = product_terms(projected, tuple(space for space, _, _ in models))
        if view is None or not view.profitable(gram=False):
            return None
    from .lowering import lowerer

    memo = {}
    terms = []
    for coefficient, parts in view.terms:
        evolved = []
        for part, (_, model, _) in zip(parts, models, strict=True):
            key = part, model
            if key not in memo:
                memo[key] = _local_evolution(part, model, exe, segments, options, not density_output)
            evolved.append(memo[key])
        # This is a numerical result, so retain the evaluated coefficient
        # rather than an ever-growing history of stage normalizations.
        coefficient = Expression("scalar", (lowerer(exe).scalar(coefficient),), UNIT, UNIT)
        terms.append((coefficient, tuple(evolved)))
    output = ProductTerms(UNIT if not density_output else state.space, state.space,
                          tuple((part.source, part.target) for part in terms[0][1]), tuple(terms))
    tolerance = min(0.05, max(exe.state_tolerance(state.space.dim),
                             32 * ((options.get("rtol") or exe.tolerances[0]) +
                                   sqrt(output.full_elements) * (options.get("atol") or exe.tolerances[1]))))
    weight = trace_products(output, exe) if density_output else inner_products(output, output, exe)
    weight = _unit_weight(weight, tolerance, not density_output)
    output = _rescale(output, 1 / weight if density_output else 1 / sqrt(weight))
    expr = output.expression()
    _VALIDATED.put(expr, exe, 64)
    return density_expression(expr, positive_by_construction=True) if density_output else from_node(expr)
