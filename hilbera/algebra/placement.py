"""Resolve local maps in an already declared, ordered tensor product."""

from functools import lru_cache, reduce
from operator import and_

from .expression import OPEN, Expression, is_endomorphism
from .linear import Bra, Operator, SpaceError, dag, from_node
from .spaces import TensorSpace, _tensor_factors, identity, reorder, require_space


class _Absent(SpaceError):
    """No admissible placement (as distinct from multiple placements)."""


@lru_cache(maxsize=256)
def factors(space):
    """Tensor leaves in declared order, with each direct sum kept whole."""
    return tuple(_tensor_factors(space))


@lru_cache(maxsize=512)
def _ordered_matches(local, ambient):
    leaves, support = factors(ambient), factors(local)

    def first(haystack, needle):
        matches = []
        for axis, factor in enumerate(haystack):
            if factor == needle[len(matches)]:
                matches.append(axis)
                if len(matches) == len(needle):
                    return tuple(matches)
        return None

    # An ordered embedding is unique iff the first and last choices coincide.
    earliest = first(leaves, support)
    if earliest is None:
        return None
    latest = first(leaves[::-1], support[::-1])
    return earliest, tuple(len(leaves) - 1 - axis for axis in reversed(latest))


@lru_cache(maxsize=512)
def _support(expr):
    if expr.source is not OPEN:
        return (expr.source,)
    return tuple(dict.fromkeys(space for arg in expr.args
                               if isinstance(arg, Expression) and arg.source is not None
                               for space in _support(arg)))


def common_space(terms):
    """Use an existing space only if it contains all supports unambiguously."""
    supports = tuple(dict.fromkeys(space for term in terms for space in _support(term)))
    candidates = [ambient for ambient in supports
                  if all(_ordered_matches(local, ambient) is not None for local in supports)]
    if len(candidates) != 1:
        return None  # The caller must supply the joint space and its grouping.
    ambient, = candidates
    for local in supports:
        tensor_axes(local, ambient)
    return ambient


def _exact_paths(local, ambient, path=(), offset=0):
    if local == ambient:
        yield path, offset
    elif isinstance(ambient, TensorSpace):
        yield from _exact_paths(local, ambient.left, (*path, 0), offset)
        yield from _exact_paths(local, ambient.right, (*path, 1), offset + len(factors(ambient.left)))


def _unique_path(local, ambient):
    matches = _exact_paths(local, ambient)
    match = next(matches, None)
    if match is None:
        raise _Absent("local map's source is not a tensor subtree of the input space")
    if next(matches, None) is not None:
        raise SpaceError("ambiguous tensor placement; explicitly select the factor with tensor products")
    return match


def tensor_axes(local, ambient, *, exact=False):
    """Ordered input axes for an endomorphism, or for an exact rectangular subtree."""
    if exact:
        _, offset = _unique_path(local, ambient)
        return tuple(range(offset, offset + len(factors(local))))
    matches = _ordered_matches(local, ambient)
    if matches is None:
        raise _Absent("local space is not an ordered tensor subsystem of the input space")
    earliest, latest = matches
    if earliest != latest:
        raise SpaceError("ambiguous tensor placement; explicitly select the factor with tensor products")
    return earliest


def replace_factor(local, replacement, ambient):
    """Replace the same exact input subtree used for a rectangular map."""
    path, _ = _unique_path(local, ambient)

    def replace(space, path):
        if not path:
            return replacement
        if path[0] == 0:
            return replace(space.left, path[1:]) & space.right
        return space.left & replace(space.right, path[1:])

    return replace(ambient, path)


def _embed(expr, space, path):
    if not path:
        return expr
    side, *rest = path
    if side == 0:
        return (from_node(_embed(expr, space.left, rest)) & identity(space.right)).expression
    return (identity(space.left) & from_node(_embed(expr, space.right, rest))).expression


@lru_cache(maxsize=512)
def place(expr, space):
    """Give a linear expression this input space while retaining its local action."""
    require_space(space)
    if expr.source == space:
        return expr
    if expr.source is OPEN:
        args = tuple(place(arg, space) if isinstance(arg, Expression) and arg.source is not None else arg
                     for arg in expr.args)
        return Expression(expr.operation, args, space, space)
    if expr.source is None:
        raise SpaceError("cannot supply missing input factors to a state or scalar")
    if not is_endomorphism(expr):
        path, _ = _unique_path(expr.source, space)
        return _embed(expr, space, path)

    axes = tensor_axes(expr.source, space)
    # Keep the common one-subtree case as a tensor, not a matrix or permutation.
    for path, offset in _exact_paths(expr.source, space):
        if offset == axes[0]:
            return _embed(expr, space, path)

    leaves = factors(space)
    spectators = tuple(axis for axis in range(len(leaves)) if axis not in axes)
    if spectators:
        rest = reduce(and_, (leaves[axis] for axis in spectators))
        grouped = expr.source & rest
        local = from_node(expr) & identity(rest)
    else:
        grouped = expr.source
        local = from_node(expr)
    permutation = reorder(space, grouped, order=axes + spectators)
    return (dag(permutation) @ local @ permutation).expression


def contextual_binary(operation, left, right):
    if is_endomorphism(left) and is_endomorphism(right):
        combined = Expression(operation, (left, right), OPEN, OPEN)
        space = common_space((left, right))
        return combined if space is None else place(combined, space)

    if operation == "add":
        raise SpaceError("addition requires the same source and target for general linear maps")
    if left.source is not None and right.target not in (None, OPEN):
        try:
            lifted = place(left, right.target)
        except _Absent:
            pass
        else:
            return Expression("compose", (lifted, right), right.source, lifted.target)
    if is_endomorphism(right) and left.source not in (None, OPEN):
        try:
            lifted = place(right, left.source)
        except _Absent:
            pass
        else:
            return Expression("compose", (left, lifted), lifted.source, left.target)
    raise SpaceError("composition requires matching intermediate spaces or a unique tensor placement")


def on(value: Operator | Bra, space) -> Operator | Bra:
    """Place a map on a given input space using unique tensor-factor identities."""
    if not isinstance(value, (Operator, Bra)):
        raise TypeError("on requires an operator or bra, not a state")
    expr = place(value.expression, space)
    return value if expr is value.expression else from_node(expr)
