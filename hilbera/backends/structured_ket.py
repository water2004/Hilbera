"""Bind exact product-sum states to the ordinary native joint trajectory loop."""

from collections import defaultdict
from functools import cached_property
from math import prod
from .._core import NoJumpFlow
from ..algebra.expression import Expression, expression_timed
from ..algebra.linear import from_node
from ..algebra.space_base import UNIT
from ..algebra.spaces import factors, tensor_product
from ..numerics.basis_order import invert_indices, permuted_indices
from ..numerics.execution import uniform
from ..numerics.effective_space import amplitude_closure, generator_relations
from ..numerics.factor_states import ProductTerms, _coefficient, operator_products, product_terms, validate_products
from ..numerics.fourier import operator_terms, period
from ..numerics.lowering import numeric_value, single_history
from ..numerics.operator_action import native_actions, sparse_action
from ..numerics.resident import CoordinateData, dense as dense_data, resident_data, retained
from ..numerics.sparse_coordinates import HOST_COORDINATE_CAPACITY, number_bytes, sparse_reader
from ..numerics.support import support
from .native_generator import scalar_code, solver_options


class ProductTrajectory:
    """A numerical view of one generator, never an independent stochastic model."""

    def __init__(self, kernel):
        self.kernel, self.exe = kernel, kernel.exe
        self.partition = ()
        if self.exe.fp32 or not kernel.waiting_axes:
            return
        self.leaves = factors(kernel.model.space)
        self.mode_data = dict(kernel.factor_modes)
        self.callback_data = dict(kernel.callback_factors)
        active = {axis for axes in kernel.waiting_axes for axis in axes}
        self.axes = tuple(sorted((*kernel.waiting_axes, *((axis,) for axis in range(len(self.leaves)) if axis not in active))))
        self.partition = tuple(tensor_product(*(self.leaves[i] for i in group)) for group in self.axes)
        self._selections = {}

    @cached_property
    def jump_products(self):
        if not self.partition:
            return None
        terms = []
        for expression in self.kernel.model._collapse_terms:
            channel = []
            for coefficient, operator in operator_terms(expression, separate_summands=True):
                products = operator_products(operator, self.partition)
                if products is None:
                    return None
                channel.extend((_coefficient(coefficient, local), parts) for local, parts in products)
            terms.append(tuple(channel))
        return tuple(terms)

    @cached_property
    def jump_scalars(self):
        lower = self.kernel.structure.lower
        timed = [c for channel in self.jump_products for c, _ in channel if expression_timed(c)]
        code, roots, callbacks = scalar_code(timed, self.exe, lower)
        roots = iter(roots)
        scalars = tuple(tuple((1, next(roots)) if expression_timed(c) else (lower.scalar(c), -1)
                              for c, _ in channel) for channel in self.jump_products)
        return code, scalars, callbacks

    @cached_property
    def jump_entries(self):
        read = sparse_reader(self.kernel.structure.lower.scalar)
        return {part: read(part) for channel in self.jump_products for _, parts in channel for part in parts
                if part.operation != "identity"}

    def coordinates(self, view):
        initial = []
        for index in range(len(self.partition)):
            proofs = [support(parts[index]) for _, parts in view.terms]
            initial.append(None if any(value is None for value in proofs) else frozenset().union(*proofs))
        key = tuple(initial)
        if key in self._selections:
            return self._selections[key]
        positions = []
        for index, (axes, space, proof) in enumerate(zip(self.axes, self.partition, initial)):
            relations = []
            if proof is not None:
                if axes in self.callback_data:
                    known = generator_relations(self.callback_data[axes].model)
                    if known is None:
                        proof = None
                    else:
                        relations.extend((known.drift, *known.channels))
                for entries in self.mode_data.get(axes, {}).values():
                    relation = defaultdict(set)
                    for row, col in entries:
                        relation[col].add(row)
                    relations.append(relation)
                for channel in self.jump_products:
                    for _, parts in channel:
                        part = parts[index]
                        if part.operation == "identity":
                            continue
                        coordinates = support(part)
                        if coordinates is None:
                            proof = None
                            break
                        relation = defaultdict(set)
                        for row, col in coordinates:
                            relation[col].add(row)
                        relations.append(relation)
                    if proof is None:
                        break
            reached = amplitude_closure(space.dim, proof, relations)
            positions.append(tuple(range(space.dim)) if reached is None else tuple(sorted(i for i, _ in reached)))
        result = self._prepare_coordinates(tuple(positions))
        if result is None and any(len(p) != space.dim for p, space in zip(positions, self.partition)):
            result = self._prepare_coordinates(tuple(tuple(range(space.dim)) for space in self.partition))
        if len(self._selections) == 8:
            self._selections.pop(next(iter(self._selections)))
        self._selections[key] = result
        return result

    def _prepare_coordinates(self, positions):
        dims = tuple(len(p) for p in positions)
        dimension = prod(dims)
        if not dimension or dimension > HOST_COORDINATE_CAPACITY:
            return None
        exe, original = self.exe, self.kernel
        r = exe.runtime
        full_dims = tuple(space.dim for space in self.leaves)
        strides = tuple(prod(full_dims[i+1:]) for i in range(len(full_dims)))
        raw = [0]
        for axes, selected in zip(self.axes, positions):
            offsets = []
            for value in selected:
                offset = 0
                for axis in reversed(axes):
                    value, digit = divmod(value, full_dims[axis])
                    offset += digit * strides[axis]
                offsets.append(offset)
            raw = [left+right for left in raw for right in offsets]
        canonical_to_raw = tuple(sorted(range(dimension), key=raw.__getitem__))
        joint = tuple(raw[i] for i in canonical_to_raw)
        raw_to_canonical = invert_indices(canonical_to_raw)
        kernel = original if dimension == original.model.space.dim else original.restricted(joint)
        if kernel is None:
            return None
        flows, lifted = [], []
        for index, (axes, selected) in enumerate(zip(self.axes, positions)):
            modes = self.mode_data.get(axes)
            if modes is None and axes not in self.callback_data:
                flows.append(None)
                continue
            count = len(selected)
            if modes is None:
                local = self.callback_data[axes]
                if count != local.model.space.dim:
                    local = local.restricted(selected)
                    if local is None:
                        return None
                flow = NoJumpFlow(r, count, local.core)
            else:
                arrays = [(float(w), r.upload(count, count, number_bytes(entries.get((i, j), 0j)
                           for j in selected for i in selected))) for w, entries in modes.items()]
                flow = NoJumpFlow(r, arrays, period(modes))
            flows.append(flow)
            rest = dimension // count
            order = (index, *(i for i in range(len(dims)) if i != index))
            permuted = permuted_indices(dims, order)
            gather = [raw_to_canonical[permuted[i*rest+j]] for j in range(rest) for i in range(count)]
            lifted.append((flow, r.indices(gather), r.indices(invert_indices(gather))))
        waiting = NoJumpFlow(r, dimension, lifted)
        prepare = native_actions(kernel.structure.lower)
        code, scalars, callbacks = self.jump_scalars
        channels = []
        for channel, weights in zip(self.jump_products, scalars):
            terms = []
            for (_, parts), (scale, root) in zip(channel, weights):
                actions = []
                for part, selected, space in zip(parts, positions, self.partition):
                    if part.operation == "identity":
                        actions.append(None)
                    elif len(selected) == space.dim:
                        actions.append(prepare(part))
                    else:
                        entries = self.jump_entries[part]
                        if entries is None:
                            return None
                        lookup = {value: i for i, value in enumerate(selected)}
                        reduced = {(lookup[i], lookup[j]): value for (i, j), value in entries.items()
                                   if i in lookup and j in lookup}
                        actions.append(sparse_action(exe, len(selected), len(selected), reduced))
                terms.append((scale, root, actions))
            channels.append(terms)
        return kernel, tuple(flows), waiting, r.indices(canonical_to_raw), tuple(channels), positions, joint

    def input_values(self, view, positions):
        lower = self.kernel.structure.lower
        coefficients = tuple(lower.scalar(c) for c, _ in view.terms)
        prepared = {}
        terms = []
        for _, parts in view.terms:
            arrays = []
            for part, selected in zip(parts, positions):
                key = part, selected
                if key not in prepared:
                    value = resident_data(part, self.exe)
                    if isinstance(value, CoordinateData):
                        value = value.gather(self.exe, selected)
                    else:
                        value = dense_data(value, self.exe)
                        if len(selected) != value.rows:
                            value = self.exe.runtime.gather(value, self.exe.runtime.indices(selected), len(selected), 1)
                    prepared[key] = value
                arrays.append(prepared[key])
            terms.append(tuple(arrays))
        return coefficients, tuple(terms)

    def apply(self, state, segments, options, rng, *, observe=None):
        if not self.partition:
            return None
        view = product_terms(state._expression, self.partition)
        if view is None or not view.profitable() or not validate_products(view, state, self.exe):
            return None
        if self.jump_products is None:
            return None
        selection = self.coordinates(view)
        if selection is None:
            return None
        kernel, flows, waiting, restore, channels, positions, joint = selection
        exe = self.exe
        code, _, callbacks = self.jump_scalars
        coefficients, terms = self.input_values(view, positions)
        dense = None
        draw = None if rng is None else lambda: uniform(rng)
        for left, duration in segments:
            native_options = solver_options(exe, left, duration, **options, timed=kernel.structure.timed)
            if dense is not None:
                dense = kernel.core.once(dense, native_options, False, draw, waiting, observe)
            else:
                coefficients, terms, dense = kernel.core.once_factored(coefficients, terms, native_options,
                    flows, restore, code, channels, callbacks, draw, waiting, observe)
        if dense is not None:
            return numeric_value(retained(dense, joint, state.space.dim, 1, exe), exe, UNIT, state.space,
                                 normalized=True, single_history=single_history(state._expression),
                                 support=frozenset((i, 0) for i in joint) if len(joint) < state.space.dim else None)
        rows = []
        for coefficient, parts in zip(coefficients, terms, strict=True):
            scalar = Expression("scalar", (coefficient,), UNIT, UNIT)
            values = tuple(numeric_value(retained(value, selected, space.dim, 1, exe), exe, UNIT, space,
                single_history=single_history(state._expression),
                support=frozenset((i, 0) for i in selected) if len(selected) < space.dim else None)._expression
                for value, selected, space in zip(parts, positions, self.partition, strict=True))
            rows.append((scalar, values))
        return from_node(ProductTerms(UNIT, state.space, tuple((UNIT, space) for space in self.partition),
                                      tuple(rows)).expression())


def try_factor_trajectory(state, prepared, segments, options, rng=None, *, observe=None):
    kernel = prepared.generator.full
    plan = kernel.__dict__.get("product_trajectory")
    if plan is None:
        plan = kernel.__dict__["product_trajectory"] = ProductTrajectory(kernel)
    return plan.apply(state, segments, options, rng, observe=observe)
