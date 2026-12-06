"""Bind local expressions to a declared sum or ordered tensor product."""

from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import islice
from operator import and_

from .expression import OPEN, Expression, is_endomorphism
from .linear import Bra, Operator, SpaceError, dag, from_node
from .spaces import Space, SumSpace, TensorSpace, _tensor_factors, identity, reorder, require_space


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
        return tuple(space for space in (expr.source, expr.target) if space is not None)
    return tuple(dict.fromkeys(space for arg in expr.args
                               if isinstance(arg, Expression) and arg.source is not None
                               for space in _support(arg)))


def common_space(terms):
    """Find an already declared space on which all terms act as operators."""
    supports = tuple(dict.fromkeys(space for term in terms for space in _support(term)))
    found = None
    for candidate in supports:
        try:
            for term in terms:
                place_square(term, candidate)
        except SpaceError:
            continue
        if found is not None:
            return None
        found = candidate
    return found


def resolve_ambient(expr):
    """Resolve an expression for inspection where no explicit space was supplied."""
    if expr.source is not OPEN:
        return expr
    space = common_space((expr,))
    if space is None:
        raise SpaceError("supply the joint tensor space or direct sum before evaluating this operator")
    return place_square(expr, space)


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


def tensor_lift(expr, space, axes):
    """Extend a square expression on tensor axes already resolved by the caller."""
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


def _branches(space):
    return ((space.left, space.left_space), (space.right, space.right_space))


@lru_cache(maxsize=128)
def _sectors(space):
    """The whole space and its declared sum descendants, with inclusion paths."""
    result = [(space, (), identity(space))]
    if isinstance(space, SumSpace):
        for side, (J, branch) in enumerate(_branches(space)):
            for sector, path, inside in _sectors(branch):
                result.append((sector, (side, *path), J if not path else J @ inside))
    return tuple(result)


def _disjoint(left, right):
    shared = min(len(left), len(right))
    return left[:shared] != right[:shared]


def _zero_lift(expr, Js, Jt):
    return (Jt @ from_node(expr) @ dag(Js)).expression


@dataclass(frozen=True, slots=True)
class _Section:
    sector: Space
    path: tuple[int, ...]
    axes: tuple[int, ...]
    spectators: tuple[Space, ...]
    include: Operator


def _prefix_axes(support, leaves, start=0, axes=()):
    if axes:
        yield axes
    if len(axes) < len(support):
        for axis in range(start, len(leaves)):
            if leaves[axis] == support[len(axes)]:
                yield from _prefix_axes(support, leaves, axis + 1, (*axes, axis))


def _sections(support, space):
    for sector, path, J in _sectors(space):
        leaves = factors(sector)
        for axes in _prefix_axes(support, leaves):
            rest = tuple(i for i in range(len(leaves)) if i not in axes)
            spectators = tuple(leaves[i] for i in rest)
            include = J
            if rest:
                order = axes + rest
                grouped = reduce(and_, (leaves[i] for i in axes)) & reduce(and_, spectators)
                include = J @ reorder(grouped, sector, order=tuple(order.index(i) for i in range(len(leaves))))
            yield _Section(sector, path, axes, spectators, include)


def _section_lift(expr, inputs, outputs):
    if all(section.include.expression.operation == "identity" for section in inputs + outputs):
        return expr
    Js = reduce(and_, (section.include for section in inputs))
    Jt = reduce(and_, (section.include for section in outputs))
    rest = tuple(factor for section in inputs for factor in section.spectators)
    local = from_node(expr)
    if rest:
        local = local & identity(reduce(and_, rest))

    def align(sections, J, support):
        active, spectator = 0, len(factors(support)) - len(rest)
        order = []
        for section in sections:
            n, m = len(section.axes), len(section.spectators)
            order.extend(range(active, active + n))
            order.extend(range(spectator, spectator + m))
            active, spectator = active + n, spectator + m
        order = tuple(order)
        return J if support == J.source and order == tuple(range(len(order))) else (
            J @ reorder(support, J.source, order=order))

    return _zero_lift(local.expression, align(inputs, Js, local.source), align(outputs, Jt, local.target))


def _tensor_sectors(expr, space):
    leaves = factors(space)
    sources, targets = factors(expr.source), factors(expr.target)

    # A local operator, including one on a composite sector, may act inside
    # a single factor of the ambient product.
    for axis, leaf in enumerate(leaves):
        for term in _square_placements(expr, leaf):
            yield tensor_lift(term, space, (axis,))

    if min(len(sources), len(targets)) <= 1:
        return

    # Shared spectator axes are skipped. Each active axis uses either the
    # same sector on both ends or a transition between disjoint sectors.
    def options(src, tgt, start):
        if not src or not tgt:
            if not src and not tgt:
                yield (), (), (), False
            return
        for axis in range(start, len(leaves)):
            leaf = leaves[axis]
            for s in _sections(src, leaf):
                for t in _sections(tgt, leaf):
                    if s.spectators != t.spectators:
                        continue
                    same = s.path == t.path and s.axes == t.axes
                    transition = not is_endomorphism(expr) and s.sector != t.sector and _disjoint(s.path, t.path)
                    if not (same or transition):
                        continue
                    for axes, inputs, outputs, crosses in options(src[len(s.axes):], tgt[len(t.axes):], axis + 1):
                        yield (axis, *axes), (s, *inputs), (t, *outputs), crosses or transition

    for axes, inputs, outputs, crosses in options(sources, targets, 0):
        if len(axes) < 2 or (not is_endomorphism(expr) and not crosses):
            continue
        yield tensor_lift(_section_lift(expr, inputs, outputs), space, axes)


def _square_placements(expr, space):
    if expr.source == expr.target == space:
        yield expr
    elif isinstance(space, SumSpace):
        if not is_endomorphism(expr):
            # Cross the two immediate branches here. Transitions entirely in
            # one branch are found by recursion, so each placement occurs once.
            sources, targets = factors(expr.source), factors(expr.target)
            for s in _sections(sources, space):
                if len(s.axes) != len(sources) or not s.path:
                    continue
                for t in _sections(targets, space):
                    if (len(t.axes) == len(targets) and t.path and s.path[0] != t.path[0]
                            and s.sector != t.sector and s.spectators == t.spectators):
                        yield _section_lift(expr, (s,), (t,))
        for J, sector in _branches(space):
            for term in _square_placements(expr, sector):
                yield _zero_lift(term, J, J)
    elif isinstance(space, TensorSpace):
        if any(isinstance(leaf, SumSpace) for leaf in factors(space)):
            yield from _tensor_sectors(expr, space)
        elif is_endomorphism(expr):
            try:
                axes = tensor_axes(expr.source, space)
            except _Absent:
                return
            yield tensor_lift(expr, space, axes)


@lru_cache(maxsize=512)
def place_square(expr, space):
    """Resolve an operator term in a context that requires a square operator."""
    require_space(space)
    if expr.source is None or expr.target is None:
        raise SpaceError("a square operator term needs two Hilbert-space endpoints")
    if expr.source is OPEN:
        args = tuple(place_square(arg, space) if isinstance(arg, Expression) and arg.source is not None else arg
                     for arg in expr.args)
        return Expression(expr.operation, args, space, space)
    placements = tuple(islice(_square_placements(expr, space), 2))
    if not placements:
        raise _Absent("operator has no placement in the declared Hilbert space")
    if len(placements) != 1:
        raise SpaceError("ambiguous space placement; explicitly select a sum sector or tensor factor")
    return placements[0]


@lru_cache(maxsize=512)
def place(expr, space):
    """Bind an operator or bra while preserving exact rectangular compositions."""
    require_space(space)
    if expr.source == space:
        return expr
    if expr.source is None:
        raise SpaceError("cannot supply missing input factors to a state or scalar")
    if is_endomorphism(expr):
        return place_square(expr, space)

    if expr.target is not None:
        try:
            square = place_square(expr, space)
        except _Absent:
            pass
        else:
            try:
                _unique_path(expr.source, space)
            except _Absent:
                return square
            raise SpaceError("ambiguous space placement; operator can also replace a tensor factor")
    path, _ = _unique_path(expr.source, space)
    return _embed(expr, space, path)


def contextual_binary(operation, left, right):
    operators = all(expr.source is not None and expr.target is not None for expr in (left, right))
    if operators and (operation == "add" or (is_endomorphism(left) and is_endomorphism(right))):
        # Keep the original scopes even when one term supplies a plausible
        # tensor context. A later operand may declare a larger direct sum.
        return Expression(operation, (left, right), OPEN, OPEN)
    if operation == "add":
        raise SpaceError("addition requires the same source and target for general linear maps")
    if left.source is not None and right.target not in (None, OPEN):
        try:
            lifted = place(left, right.target)
        except _Absent:
            pass
        else:
            return Expression("compose", (lifted, right), right.source, lifted.target)
    if right.source is not None and right.target is not None and left.source not in (None, OPEN):
        try:
            lifted = place_square(right, left.source)
        except _Absent:
            pass
        else:
            return Expression("compose", (left, lifted), lifted.source, left.target)
    raise SpaceError("composition requires matching intermediate spaces or a unique tensor placement")


def on(value: Operator | Bra, space) -> Operator | Bra:
    """Place a map through unique inclusions and tensor factors of the input."""
    if not isinstance(value, (Operator, Bra)):
        raise TypeError("on requires an operator or bra, not a state")
    expr = place(value.expression, space)
    return value if expr is value.expression else from_node(expr)
