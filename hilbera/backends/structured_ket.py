"""Bind exact product-sum states to the ordinary native joint trajectory loop."""

from functools import cached_property
from ..algebra.expression import Expression, expression_timed
from ..algebra.linear import from_node
from ..algebra.space_base import UNIT
from ..algebra.spaces import factors, tensor_product
from ..numerics.basis_order import invert_indices, permuted_indices
from ..numerics.execution import uniform
from ..numerics.factor_states import ProductTerms, _coefficient, _values, operator_products, product_terms, validate_products
from ..numerics.fourier import operator_terms
from ..numerics.lowering import numeric_value, single_history
from ..numerics.operator_action import native_actions
from .native_generator import scalar_code, solver_options


class ProductTrajectory:
    """A numerical view of one generator, never an independent stochastic model."""

    def __init__(self, kernel):
        self.kernel, self.exe = kernel, kernel.exe
        self.partition = ()
        if self.exe.fp32 or not kernel.factor_modes:
            return
        leaves = factors(kernel.model.space)
        groups = {axes: flow for (axes, _), (flow, _, _) in zip(kernel.factor_modes, kernel.local_waiting)}
        active = {axis for axes in groups for axis in axes}
        for axis, space in enumerate(leaves):
            if axis not in active:
                groups[axis,] = None
        axes = tuple(sorted(groups))
        self.partition = tuple(tensor_product(*(leaves[i] for i in group)) for group in axes)
        self.flows = tuple(groups[group] for group in axes)
        self.restore = self.exe.runtime.indices(invert_indices(permuted_indices(
            tuple(space.dim for space in leaves), tuple(i for group in axes for i in group))))

    @cached_property
    def jumps(self):
        if not self.partition:
            return None
        kernel, exe = self.kernel, self.exe
        lower = kernel.structure.lower
        terms = []
        for expression in kernel.model._collapse_terms:
            channel = []
            for coefficient, operator in operator_terms(expression, separate_summands=True):
                products = operator_products(operator, self.partition)
                if products is None:
                    return None
                channel.extend((_coefficient(coefficient, local), parts) for local, parts in products)
            terms.append(tuple(channel))
        timed = [coefficient for channel in terms for coefficient, _ in channel if expression_timed(coefficient)]
        code, roots, callbacks = scalar_code(timed, exe, lower)
        roots = iter(roots)
        prepare = native_actions(lower)
        channels = []
        for channel in terms:
            products = []
            for coefficient, parts in channel:
                root, scale = ((next(roots), 1) if expression_timed(coefficient) else
                               (-1, lower.scalar(coefficient)))
                actions = tuple(None if part.operation == "identity" else prepare(part) for part in parts)
                products.append((scale, root, actions))
            channels.append(products)
        return code, channels, callbacks

    def apply(self, state, segments, options, rng, *, observe=None):
        if not self.partition:
            return None
        view = product_terms(state._expression, self.partition)
        if view is None or not view.profitable() or not validate_products(view, state, self.exe):
            return None
        if self.jumps is None:
            return None
        kernel, exe = self.kernel, self.exe
        code, channels, callbacks = self.jumps
        coefficients, terms = _values(view, exe)
        dense = None
        draw = None if rng is None else lambda: uniform(rng)
        for left, duration in segments:
            native_options = solver_options(exe, left, duration, **options, timed=kernel.structure.timed)
            if dense is not None:
                dense = kernel.core.once(dense, native_options, False, draw, kernel.product_waiting, observe)
            else:
                coefficients, terms, dense = kernel.core.once_factored(coefficients, terms, native_options,
                    self.flows, self.restore, code, channels, callbacks, draw, kernel.product_waiting, observe)
        if dense is not None:
            return numeric_value(dense, exe, UNIT, state.space, normalized=True,
                                 single_history=single_history(state._expression))
        rows = []
        for coefficient, parts in zip(coefficients, terms, strict=True):
            scalar = Expression("scalar", (coefficient,), UNIT, UNIT)
            values = tuple(numeric_value(value, exe, UNIT, space,
                single_history=single_history(state._expression))._expression
                for value, space in zip(parts, self.partition, strict=True))
            rows.append((scalar, values))
        return from_node(ProductTerms(UNIT, state.space, tuple((UNIT, space) for space in self.partition),
                                      tuple(rows)).expression())


def try_factor_trajectory(state, prepared, segments, options, rng=None, *, observe=None):
    kernel = prepared.generator.full
    plan = kernel.__dict__.get("product_trajectory")
    if plan is None:
        plan = kernel.__dict__["product_trajectory"] = ProductTrajectory(kernel)
    return plan.apply(state, segments, options, rng, observe=observe)
