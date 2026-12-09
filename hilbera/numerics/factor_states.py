"""Language views of native exact finite-product execution.

The ordinary expression DAG owns every product and sum. This adapter exposes
an internal inspection view for external Python backends; native preparation,
Gram contractions, local execution, and growth fallback remain in C++.
"""

from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.linear import Ket, from_node
from ..algebra.space_base import UNIT
from ..algebra.spaces import wrap_space
from ..algebra.states import DensityOperator, density_expression


def _partition(groups):
    return tuple((group[0]._native, group[1]._native) if isinstance(group, tuple)
                 else (group._native, group._native) for group in groups)


class ProductTerms:
    """A language view, without a second expression or numerical representation."""
    __slots__ = ("_native",)

    def __init__(self, source, target, groups, terms):
        self._native = _core.make_product_view(source._native, target._native, _partition(groups),
            tuple((coefficient._native, tuple(part._native for part in parts))
                  for coefficient, parts in terms))

    @property
    def source(self):
        return wrap_space(self._native.source)

    @property
    def target(self):
        return wrap_space(self._native.target)

    @property
    def groups(self):
        return tuple((wrap_space(source), wrap_space(target)) for source, target in self._native.groups)

    @property
    def terms(self):
        return tuple((wrap_expression(coefficient), tuple(wrap_expression(part) for part in parts))
                     for coefficient, parts in self._native.terms)

    @property
    def elements(self):
        return self._native.elements

    @property
    def full_elements(self):
        return self._native.full_elements

    @property
    def gram_work(self):
        return self._native.gram_work

    def profitable(self, *, gram=True, dispatch=False):
        return self._native.profitable(gram=gram, dispatch=dispatch)

    def expression(self):
        return wrap_expression(self._native.expression())


def _view(native):
    if native is None:
        return None
    result = object.__new__(ProductTerms)
    result._native = native
    return result


def _value(native):
    return None if native is None else from_node(wrap_expression(native))


def _coefficient(a, b):
    return wrap_expression(_core.product_coefficient(a._native, b._native))


def product_terms(expr, partition=None):
    return _view(_core.product_terms(expr._native, () if partition is None else _partition(partition)))


def operator_products(expr, partition):
    view = product_terms(expr, partition)
    return None if view is None else view.terms


def inner_products(a, b, exe):
    return _core.product_inner(exe._native, a._native, b._native, a is b or a._native is b._native)


def factor_inner(left, right, exe):
    return _core.product_factor_inner(exe._native, left._native, right._native)


def trace_products(view, exe):
    return _core.product_trace(exe._native, view._native)


def factor_trace(expr, exe):
    return _core.product_factor_trace(exe._native, expr._native)


def factor_scalar(expr, exe):
    return _core.product_factor_scalar(exe._native, expr._native)


def factor_action(operator, state, exe):
    return _value(_core.product_factor_action(exe._native, operator._native, state._native))


def factor_kraus(state, amplitudes, exe, *, keep_pure=False):
    return _value(_core.product_factor_kraus(exe._native, state._native,
                  tuple(amplitude._native for amplitude in amplitudes), keep_pure))


def factor_normalized(state, weight, exe, *, positive=False):
    native = _core.product_normalized(exe._native, state._expression._native, weight, isinstance(state, Ket))
    if native is None:
        return None
    expr = wrap_expression(native)
    return (density_expression(expr, positive_by_construction=True)
            if positive and not isinstance(state, Ket) else from_node(expr))


def factor_partial_trace(state, over, exe):
    from .lowering import changed_precision

    pure = isinstance(state, Ket)
    native = _core.product_partial_trace(exe._native, state._expression._native, over._native, pure)
    if native is None:
        return None
    expr = wrap_expression(native)
    positive = pure or (isinstance(state, DensityOperator) and state._positive_by_construction
                       and not changed_precision(state._expression, exe))
    return (density_expression(expr, positive_by_construction=positive)
            if expr.target is not UNIT and isinstance(state, (Ket, DensityOperator)) else from_node(expr))


def materialize_products(view, exe):
    return exe._native.dense(view._native.expression())


def imported_products(view, owner, exe):
    return view if exe.compatible(owner) else _view(_core.product_imported(exe._native, view._native))


def scaled_products(view, coefficient):
    return _view(_core.product_scaled(view._native, complex(coefficient)))


def linear_products(values, coefficients, exe):
    from .resident import _native, _plain

    native = _core.product_linear_values(exe._native,
        tuple(value._native if isinstance(value, ProductTerms) else _native(value) for value in values),
        tuple(complex(value) for value in coefficients))
    return _view(native) if isinstance(native, _core.NativeProductView) else _plain(native)


def validate_products(view, state, exe):
    return _core.product_validate(exe._native, view._native, state._expression._native,
        isinstance(state, Ket), isinstance(state, DensityOperator) and state._positive_by_construction)


def _evolve(expr, pure, positive, bound, exe, segments, options, *, sampled=False,
            silent=(), rng=None, observe=None, normalize=True):
    from .execution import uniform

    rtol, atol = exe.tolerances
    return _core.product_evolve(exe._native, expr._native, pure, positive, bound._native, tuple(segments),
        options.get("rtol") or rtol, options.get("atol") or atol,
        options.get("max_step") or float("inf"), sampled, tuple(silent),
        None if rng is None else lambda: uniform(rng), observe, normalize)


def factor_linear_evolution(view, bound, exe, segments, options, silent=()):
    result = _evolve(view.expression(), False, False, bound, exe, segments, options,
                     silent=silent, normalize=False)
    return None if result is None else _view(_core.product_terms(result))


def try_factor_evolution(state, bound, exe, segments, options, *, sample=False, rng=None):
    native = _evolve(state._expression, isinstance(state, Ket),
        isinstance(state, DensityOperator) and state._positive_by_construction,
        bound, exe, segments, options, sampled=sample, rng=rng)
    if native is None:
        return None
    expr = wrap_expression(native)
    return (from_node(expr) if expr.source is UNIT else
            density_expression(expr, positive_by_construction=True))
