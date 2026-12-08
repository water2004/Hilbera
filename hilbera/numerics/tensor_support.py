"""Recover proved tensor supports from concrete Hilbert-space maps for execution."""

from collections.abc import Iterable
from functools import lru_cache, reduce
from operator import and_

from ..algebra.expression import Expression, is_endomorphism
from ..algebra.linear import _tensor, dag, from_node
from ..algebra.placement import tensor_lift
from ..algebra.spaces import Space, TensorSpace, factors, identity, reorder


def _axis_union(actions):
    return tuple(sorted({axis for axes, _ in actions for axis in axes}))


def _on_axes(action, space, axes):
    support, expr = action
    if not support:
        return identity(space).expression
    return tensor_lift(expr, space, tuple(axes.index(axis) for axis in support))


def _permuted_action(left, right, space):
    if left.operation == "compose":
        inverse, middle = left.args
        permutation = right
    elif right.operation == "compose":
        middle, permutation = right.args
        inverse = left
    else:
        return None
    if (permutation.operation != "reorder" or inverse.operation != "dag"
            or inverse.args[0] is not permutation or not is_endomorphism(middle)):
        return None
    support, local = _tensor_action(middle)
    axes = tuple(permutation.args[1][i] for i in support)
    ordered = tuple(sorted(axes))
    if axes != ordered:
        leaves = factors(space)
        active = reduce(and_, (leaves[i] for i in ordered))
        change = reorder(local.source, active, order=tuple(axes.index(i) for i in ordered))
        local = (change @ from_node(local) @ dag(change)).expression
    return ordered, local


@lru_cache(maxsize=512)
def _tensor_action(expr):
    """Factor out proven identity spectators from a bound endomorphism."""
    space = expr.source
    leaves = factors(space)
    if expr.operation == "compose":
        permuted = _permuted_action(*expr.args, space)
        if permuted is not None:
            return permuted
    match expr.operation, expr.args:
        case "identity", _:
            return (), expr
        case "lift", (inner, axes):
            support, local = _tensor_action(inner)
            return tuple(axes[i] for i in support), local
        case "tensor", (left, right) if is_endomorphism(left) and is_endomorphism(right):
            a, local_left = _tensor_action(left)
            b, local_right = _tensor_action(right)
            offset = len(factors(left.source))
            b = tuple(offset + i for i in b)
            if not a:
                return b, local_right
            if not b:
                return a, local_left
            if local_left is left and local_right is right:
                return a + b, expr
            return a + b, _tensor(local_left, local_right)
        case operation, args if operation in ("add", "compose", "scale", "dag", "power"):
            operands = tuple((i, arg) for i, arg in enumerate(args)
                             if isinstance(arg, Expression) and arg.source is not None)
            if all(arg.source == arg.target == space for _, arg in operands):
                actions = tuple(_tensor_action(arg) for _, arg in operands)
                # Nontrivial combinations of identities may still carry scalar values.
                axes = _axis_union(actions) or (0,)
                if len(axes) < len(leaves):
                    local_space = reduce(and_, (leaves[i] for i in axes))
                    local_args = list(args)
                    for (i, _), action in zip(operands, actions, strict=True):
                        local_args[i] = _on_axes(action, local_space, axes)
                    return axes, Expression(operation, tuple(local_args), local_space, local_space)
    return tuple(range(len(leaves))), expr


def local_terms(
    space: Space, coherent_terms: Iterable[Expression], collapse_terms: Iterable[Expression],
) -> tuple[tuple[int, ...], Space, tuple[Expression, ...], tuple[Expression, ...]] | None:
    """Find the common support of terms already bound to the input space.

    Each collapse expression remains one channel. Explicit conjugation by
    a known permutation reindexes support; opaque joint operations are not factored.
    """
    if not isinstance(space, TensorSpace):
        return None
    coherent, collapse = (tuple(_tensor_action(expr) for expr in terms)
                          for terms in (coherent_terms, collapse_terms))
    if not (coherent or collapse):
        return None
    axes = _axis_union(coherent + collapse) or (0,)
    leaves = factors(space)
    if len(axes) == len(leaves):
        return None
    active_space = reduce(and_, (leaves[i] for i in axes))
    return (axes, active_space, tuple(_on_axes(action, active_space, axes) for action in coherent),
            tuple(_on_axes(action, active_space, axes) for action in collapse))


def independent_terms(space, coherent, collapse):
    """Partition a bound generator into strictly disjoint tensor supports."""
    if not isinstance(space, TensorSpace):
        return ()

    def summands(expr):
        match expr.operation, expr.args:
            case "add", (a, b):
                yield from summands(a)
                yield from summands(b)
            case "dag", (operand,):
                for item in summands(operand):
                    yield Expression("dag", (item,), item.target, item.source)
            case "lift", (local, axes):
                for item in summands(local):
                    yield tensor_lift(item, expr.source, axes)
            case "scale", (c, operand):
                for item in summands(operand):
                    yield Expression("scale", (c, item), expr.source, expr.target)
            case _:
                yield expr

    H = tuple(_tensor_action(part) for term in coherent for part in summands(term))
    L = tuple(_tensor_action(term) for term in collapse)
    groups = []
    for support, _ in H + L:
        if not support:
            continue
        current = set(support)
        keep = []
        for group in groups:
            if current & group:
                current |= group
            else:
                keep.append(group)
        groups = [*keep, current]
    if len(groups) < 2:
        return ()

    leaves = factors(space)
    result = []
    for index, group in enumerate(groups):
        def contains(action):
            support = action[0]
            return set(support).issubset(group) if support else index == 0

        axes = tuple(sorted(group))
        active = reduce(and_, (leaves[i] for i in axes))
        channel_ids = tuple(i for i, action in enumerate(L) if contains(action))
        amplitudes = tuple(_on_axes(action, active, axes) for action in H if contains(action))
        result.append((axes, active, amplitudes, tuple(_on_axes(L[i], active, axes) for i in channel_ids), channel_ids))
    return tuple(result)
