"""Bind local expressions to a declared sum or ordered tensor product."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import chain
from operator import and_

from .expression import OPEN, Expression, is_endomorphism
from .linear import Bra, Operator, SpaceError, _tensor, dag, from_node
from .spaces import (
    Space, SumSpace, TensorSpace, _replace_tensor_subtree, _tensor_nodes, factors, identity, reorder, require_space,
)


class _Absent(SpaceError):
    """No admissible placement (as distinct from multiple placements)."""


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


def common_space(terms):
    """Use an agreed square endpoint, or the unique explicitly supplied scope."""
    terms = tuple(terms)
    if not terms:
        return None
    space = terms[0].source
    if space not in (None, OPEN) and all(term.source == term.target == space for term in terms):
        return space
    try:
        anchors = {resolve_ambient(term).source for term in terms if term.has_context}
        if len(anchors) == 1:
            space, = anchors
            for term in terms:
                place_square(term, space)
            return space
    except SpaceError:
        pass
    return None


@lru_cache(maxsize=512)
def resolve_ambient(expr):
    """Inspect using only scopes actually supplied by a state or explicit binding."""
    if expr.source is not OPEN:
        return expr
    if not expr.has_context:
        raise SpaceError("supply the joint tensor space or direct sum before evaluating this operator")
    match expr.operation, expr.args:
        case ("compose" | "add") as operation, (left, right):
            if left.has_context and right.has_context:
                a, b = resolve_ambient(left), resolve_ambient(right)
                match = (a.source, a.target) == (b.source, b.target) if operation == "add" else a.source == b.target
                if not match:
                    if operation == "compose":
                        return _unique_binding(_compose_scoped(a, b))
                    raise SpaceError("the operand scopes differ; supply the joint tensor space or direct sum")
            elif right.has_context:
                b = resolve_ambient(right)
                a = place(left, b.source, target=b.target) if operation == "add" else place(left, b.target)
            else:
                a = resolve_ambient(left)
                b = place(right, a.source, target=a.target) if operation == "add" else (
                    _adjoint(place(_adjoint(right), a.source)))
            return _bound_binary(operation, a, b)
        case "dag", (operand,):
            return _adjoint(resolve_ambient(operand))
        case "scale", (coefficient, operand):
            value = resolve_ambient(operand)
            return Expression("scale", (coefficient, value), value.source, value.target)
        case "power", (operand, n):
            value = resolve_ambient(operand)
            if not is_endomorphism(value):
                raise SpaceError("operator powers require the same source and target space")
            return Expression("power", (value, n), value.source, value.target)
    raise ValueError(f"unsupported contextual operation {expr.operation!r}")


def _compose_scoped(left, right):
    """Either explicit operand can supply the shared intermediate endpoint."""
    try:
        lifted = place(left, right.target)
    except _Absent:
        pass
    else:
        yield _bound_binary("compose", lifted, right)
    try:
        backwards = place(_adjoint(right), left.source)
    except _Absent:
        pass
    else:
        yield _bound_binary("compose", left, _adjoint(backwards))


def _unique_path(local, ambient):
    matches = ((path, offset) for path, space, offset in _tensor_nodes(ambient) if space == local)
    match = next(matches, None)
    if match is None:
        raise _Absent("local map's source is not a tensor subtree of the input space")
    if next(matches, None) is not None:
        raise SpaceError("ambiguous tensor placement; select the intended axes explicitly with on(..., axes=...)")
    return match


def tensor_axes(local, ambient):
    """Unique ordered occurrence of the declared tensor factors."""
    matches = _ordered_matches(local, ambient)
    if matches is None:
        raise _Absent("local space is not an ordered tensor subsystem of the input space")
    earliest, latest = matches
    if earliest != latest:
        raise SpaceError("ambiguous tensor placement; select the intended axes explicitly with on(..., axes=...)")
    return earliest


def _replace_tensor_leaves(space, replacements):
    """Rebuild the declared tree, pruning deleted leaves and empty branches."""
    if not isinstance(space, TensorSpace):
        return next(replacements)
    left = _replace_tensor_leaves(space.left, replacements)
    right = _replace_tensor_leaves(space.right, replacements)
    if left is None or right is None:
        return right if left is None else left
    return space if left is space.left and right is space.right else left & right


def _tensor_occurrences(local, joint, start=0):
    if not local:
        yield ()
    else:
        for i in range(start, len(joint) - len(local) + 1):
            if joint[i] == local[0]:
                for tail in _tensor_occurrences(local[1:], joint, i + 1):
                    yield (i, *tail)


@lru_cache(maxsize=512)
def tensor_map_geometry(source, target, joint, axes=None):
    """Input/output axes and surviving tensor tree; restrictions fix the input occurrence."""
    leaves = factors(joint)
    explicit = axes is not None
    if not explicit:
        axes = tensor_axes(source, joint)
    elif (not isinstance(axes, tuple) or any(type(i) is not int or i < 0 or i >= len(leaves) for i in axes)
          or axes != tuple(sorted(set(axes))) or tuple(leaves[i] for i in axes) != factors(source)):
        raise SpaceError("selected axes must match the ordered tensor factors of the map source")
    if source == target:
        return axes, axes, joint
    if target is None:
        surviving = _replace_tensor_leaves(joint, (None if i in axes else leaf for i, leaf in enumerate(leaves)))
        return axes, (), surviving
    for path, subtree, start in _tensor_nodes(joint):
        if subtree == source and start == axes[0] and axes == tuple(range(start, start + len(factors(source)))):
            outputs = tuple(range(start, start + len(factors(target))))
            return axes, outputs, _replace_tensor_subtree(joint, path, target)
    if not explicit or len(axes) != len(factors(target)):
        raise SpaceError("supply the rectangular map's output space or reorder its source into a tensor subtree")
    replacements = dict(zip(axes, factors(target), strict=True))
    surviving = _replace_tensor_leaves(joint, (replacements.get(i, leaf) for i, leaf in enumerate(leaves)))
    return axes, axes, surviving


def _bra_placements(expr, space, target, axes=None):
    leaves = factors(space)
    if axes is not None:
        choices = (axes,)
    else:
        matches = _ordered_matches(expr.source, space)
        if matches is None or target == space:
            return
        first, last = matches
        if first == last:
            choices = (first,)
        elif target is _INFER:
            raise SpaceError("ambiguous destructive placement; select the tensor axes explicitly")
        else:
            choices = _tensor_occurrences(factors(expr.source), leaves)
    for selected in choices:
        _, _, surviving = tensor_map_geometry(expr.source, None, space, selected)
        if target is not _INFER and surviving != target:
            continue
        for path, subtree, start in _tensor_nodes(space):
            if subtree == expr.source and selected == tuple(range(start, start + len(factors(subtree)))):
                yield _embed(expr, space, path)
                break
        else:
            remaining = tuple(i for i in range(len(leaves)) if i not in selected)
            grouped = expr if surviving is None else _tensor(expr, identity(surviving).expression)
            change = reorder(space, grouped.source, order=selected + remaining)
            yield Expression("compose", (grouped, change.expression), space, surviving)


def _embed(expr, space, path):
    if not path:
        return expr
    side, *rest = path
    if side == 0:
        return _tensor(_embed(expr, space.left, rest), identity(space.right).expression)
    return _tensor(identity(space.left).expression, _embed(expr, space.right, rest))


def tensor_lift(expr, space, axes):
    """Extend a concrete endomorphism on ordered, already resolved tensor axes."""
    leaves = factors(space)
    if (not is_endomorphism(expr) or expr.source is OPEN or not axes
            or tuple(sorted(set(axes))) != axes or axes[0] < 0 or axes[-1] >= len(leaves)
            or tuple(leaves[i] for i in axes) != factors(expr.source)):
        raise SpaceError("tensor lift requires matching endomorphism factors in declared order")
    if expr.source == space:
        return expr
    return Expression("lift", (expr, axes), space, space)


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
    """Return active leaf axes, space and bound terms, or None if no spectators are proven.

    Each collapse expression remains one channel. Explicit conjugation by
    a known permutation reindexes support; opaque joint operations are not factored.
    """
    if not isinstance(space, TensorSpace):
        return None
    coherent, collapse = (tuple(_tensor_action(place_square(expr, space)) for expr in terms)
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


@lru_cache(maxsize=256)
def _branches(space):
    return ((space.left, space.left_space), (space.right, space.right_space))


def _zero_lift(expr, Js, Jt):
    result = from_node(expr)
    if Jt.expression.operation != "identity":
        result = Jt @ result
    if Js.expression.operation != "identity":
        result = result @ dag(Js)
    return result.expression


@dataclass(frozen=True, slots=True)
class _Section:
    # Paths identify actual occurrences even when two sectors or factors
    # are the very same object. Spectators retain their declaration order.
    axes: tuple[tuple[int, ...], ...]
    branches: tuple[tuple[tuple[int, ...], int], ...]
    gaps: tuple[int, ...]  # Number of preceding spectator factors for each selected axis.
    spectators: tuple[Space, ...]
    include: Operator


@lru_cache(maxsize=1024)
def _contains(space, local):
    """Reject impossible section prefixes before constructing any inclusions."""
    if space == local:
        return True
    if isinstance(space, TensorSpace):
        return _contains(space.left, local) or _contains(space.right, local)
    if isinstance(space, SumSpace):
        return _contains(space.left_space, local) or _contains(space.right_space, local)
    return False


def _sections(support, space, path=()):
    """Inclusions of nonempty ordered prefixes, across alternating sums/products."""
    if not support or not _contains(space, support[0]):
        return
    if support[0] == space:
        yield _Section((path,), (), (0,), (), identity(space))
        return
    if isinstance(space, SumSpace):
        for side, (J, branch) in enumerate(_branches(space)):
            for section in _sections(support, branch, (*path, side)):
                inside = section.include
                include = J if inside.expression.operation == "identity" else J @ inside
                yield _Section(section.axes, ((path, side), *section.branches), section.gaps, section.spectators, include)
    if isinstance(space, TensorSpace):
        def with_spectator(parts, subtree, side):
            yield _Section((), (), (), factors(subtree), identity(subtree))
            yield from _sections(parts, subtree, (*path, side))

        for a in with_spectator(support, space.left, 0):
            n = len(a.axes)
            for b in with_spectator(support[n:], space.right, 1):
                m = len(b.axes)
                active = n + m
                if not active:
                    continue
                rest = a.spectators + b.spectators
                grouped = reduce(and_, support[:active])
                if rest:
                    grouped = grouped & reduce(and_, rest)
                natural = a.include.source & b.include.source
                right_spectators = active + len(a.spectators)
                order = (*range(n), *range(active, right_spectators), *range(n, active),
                         *range(right_spectators, active + len(rest)))
                if all(item.include.expression.operation == "identity" for item in (a, b)):
                    include = identity(space)
                else:
                    include = from_node(_tensor(a.include.expression, b.include.expression))
                if grouped != natural or order != tuple(range(len(order))):
                    change = reorder(grouped, natural, order=order)
                    include = change if include.expression.operation == "identity" else include @ change
                gaps = a.gaps + tuple(len(a.spectators) + gap for gap in b.gaps)
                yield _Section(a.axes + b.axes, a.branches + b.branches, gaps, rest, include)


def _same_spectators(s, t):
    return s.spectators == t.spectators and set(s.gaps) == set(t.gaps)


def _section_pairs(expr, source, target, axes=None):
    sources, targets = factors(expr.source), factors(expr.target)
    for s in _sections(sources, source):
        if len(s.axes) != len(sources):
            continue
        if axes is not None:
            selected = tuple(i for i, leaf in enumerate(_tensor_leaf_paths(source))
                             if any(p[:len(leaf)] == leaf for p in s.axes))
            if axes != selected:
                continue
        for t in _sections(targets, target):
            if len(t.axes) == len(targets) and _same_spectators(s, t):
                yield s, t


@lru_cache(maxsize=256)
def _tensor_leaf_paths(space):
    return tuple(path for path, subtree, _ in _tensor_nodes(space) if not isinstance(subtree, TensorSpace))


def _between(expr, source, target, axes=None):
    """Place a map between declared endpoints, retaining proved subtree structure."""
    pairs = _section_pairs(expr, source, target, axes)
    first = next(pairs, None)
    if first is None:
        return
    second = next(pairs, None)
    if second is None:
        # The section search above also checked for other ordered placements.
        # Only now can the cheaper identity-tensor representation be selected.
        for path, subtree, offset in _tensor_nodes(source):
            if subtree != expr.source:
                continue
            if axes is not None and axes != tuple(range(offset, offset + len(factors(subtree)))):
                continue
            if _replace_tensor_subtree(source, path, expr.target) == target:
                yield _embed(expr, source, path)
                return
        yield _section_lift(expr, (first[0],), (first[1],))
        return
    for s, t in chain((first, second), pairs):
        yield _section_lift(expr, (s,), (t,))


def _section_lift(expr, inputs, outputs):
    if all(not section.spectators and section.include.expression.operation == "identity"
           for section in inputs + outputs):
        source = reduce(and_, (section.include.target for section in inputs))
        target = reduce(and_, (section.include.target for section in outputs))
        if source == expr.source and target == expr.target:
            return expr
    Js = from_node(reduce(_tensor, (section.include.expression for section in inputs)))
    Jt = from_node(reduce(_tensor, (section.include.expression for section in outputs)))
    rest = tuple(factor for section in inputs for factor in section.spectators)
    local = from_node(expr)
    if rest:
        local = from_node(_tensor(local.expression, identity(reduce(and_, rest)).expression))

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
                    if not _same_spectators(s, t):
                        continue
                    same = s.axes == t.axes
                    choices = dict(t.branches)
                    transition = not is_endomorphism(expr) and any(
                        choices.get(path, side) != side for path, side in s.branches)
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
            branches = _branches(space)
            for (Js, source), (Jt, target) in (branches, branches[::-1]):
                for term in _between(expr, source, target):
                    yield _zero_lift(term, Js, Jt)
        for i, sector in enumerate((space.left_space, space.right_space)):
            for term in _square_placements(expr, sector):
                other = space.left_space if i else space.right_space
                blocks = (_zero(other), term) if i else (term, _zero(other))
                yield Expression("sum", blocks, space, space)
    elif isinstance(space, TensorSpace):
        if any(isinstance(leaf, SumSpace) for leaf in factors(space)):
            yield from _tensor_sectors(expr, space)
        elif is_endomorphism(expr):
            try:
                axes = tensor_axes(expr.source, space)
            except _Absent:
                return
            yield tensor_lift(expr, space, axes)


@lru_cache(maxsize=256)
def _zero(space):
    return Expression("zero", (space.dim,), space, space)


def _bound_binary(operation, left, right):
    """Retain block and tensor structure proved by the two concrete maps."""
    source = right.source
    target = left.target
    if left.source == left.target == right.source == right.target:
        if operation == "compose" and "zero" in (left.operation, right.operation):
            return Expression("zero", (left, right), source, target)
        if operation == "add":
            if left.operation == "zero" and not any(isinstance(arg, Expression) for arg in left.args):
                return right
            if right.operation == "zero" and not any(isinstance(arg, Expression) for arg in right.args):
                return left
        if left.operation == right.operation == "sum":
            blocks = tuple(_bound_binary(operation, a, b) for a, b in zip(left.args, right.args, strict=True))
            node = "zero" if all(b.operation == "zero" for b in blocks) else "sum"
            return Expression(node, blocks, source, target)
        if operation == "compose" and left.operation == right.operation == "lift":
            # Products on disjoint, ordered axes can be sent to the existing
            # tensor action without multiplying two ambient-space operators.
            a, b = sorted((left.args, right.args), key=lambda item: item[1][0])
            if a[1][-1] < b[1][0]:
                return tensor_lift(_tensor(a[0], b[0]), source, a[1] + b[1])
    return Expression(operation, (left, right), source, target)


@lru_cache(maxsize=512)
def _square_only(expr):
    if expr.source is not OPEN:
        return is_endomorphism(expr)
    match expr.operation, expr.args:
        case "power", _:
            return True
        case "compose", (a, b):
            return _square_only(a) and _square_only(b)
        case "add", (a, b):
            return _square_only(a) and _square_only(b)
        case ("scale", (_, a)) | ("dag", (a,)):
            return _square_only(a)
    raise ValueError(f"unsupported contextual operation {expr.operation!r}")


def _square_context(expr, space):
    if expr.operation in ("add", "compose"):
        return _bound_binary(expr.operation, *(place_square(arg, space) for arg in expr.args))
    args = tuple(place_square(arg, space) if isinstance(arg, Expression) and arg.source is not None else arg
                 for arg in expr.args)
    return Expression(expr.operation, args, space, space)


@lru_cache(maxsize=512)
def _adjoint(expr):
    """Reverse open maps before their input and intermediate spaces are known."""
    if expr.operation == "dag":
        return expr.args[0]
    if expr.source is OPEN:
        match expr.operation, expr.args:
            case "compose", (a, b):
                args = (_adjoint(b), _adjoint(a))
            case "add", (a, b):
                args = (_adjoint(a), _adjoint(b))
            case "scale", (coefficient, a):
                args = (_adjoint(coefficient), _adjoint(a))
            case "power", (a, n):
                args = (_adjoint(a), n)
            case _:
                raise ValueError(f"unsupported contextual adjoint {expr.operation!r}")
        return Expression(expr.operation, args, OPEN, OPEN)
    return Expression("dag", (expr,), expr.target, expr.source)


_INFER = object()


def _bindings(expr, space, target, memo):
    """Replay alternatives lazily so shared expressions are placed once per context."""
    key = expr, space, target
    if key not in memo:
        memo[key] = [], _candidates(expr, space, target, memo)
    values, pending = memo[key]
    i = 0
    while True:
        if i == len(values):
            item = next(pending, None)
            if item is None:
                return
            values.append(item)
        yield values[i]
        i += 1


def _tensor_intermediates(left, right, source, target):
    """Candidate intermediate layouts induced by the two declared tensor endpoints."""
    if source == target or not isinstance(source, TensorSpace) or not isinstance(target, TensorSpace):
        return

    def changes(before, after, path):
        if before == after:
            return
        if path:
            # The right map can change this subtree first, or the left can
            # change it last. The two full-map bindings must still prove it.
            yield _replace_tensor_subtree(source, path, after)
            yield _replace_tensor_subtree(target, path, before)
        if isinstance(before, TensorSpace) and isinstance(after, TensorSpace):
            yield from changes(before.left, after.left, (*path, 0))
            yield from changes(before.right, after.right, (*path, 1))

    yield from changes(source, target, ())
    if len(factors(source)) != len(factors(target)):
        return
    # A map on several ordered, noncontiguous factors need not be a subtree.
    # Its concrete endpoint identities restrict which axes it can change.
    for local, before, after in ((right.source, source, target), (left.target, target, source)):
        if local in (OPEN, None) or len(factors(local)) < 2:
            continue
        support = factors(local)
        paths, replacements = _tensor_leaf_paths(before), factors(after)
        for section in _sections(support, before):
            if len(section.axes) != len(support):
                continue
            middle = before
            for path, replacement in zip(paths, replacements, strict=True):
                if any(position[:len(path)] == path for position in section.axes):
                    middle = _replace_tensor_subtree(middle, path, replacement)
            yield middle


def _composition_bindings(left, right, source, target, memo):
    forward = _bindings(right, source, _INFER, memo)
    if target is _INFER or target is None:
        for b in forward:
            for a in _bindings(left, b.target, target, memo):
                yield _bound_binary("compose", a, b)
        return

    # Either boundary can fix the intermediate. When both transitions act
    # inside sectors of different tensor factors, only both boundaries together
    # specify the intermediate. Deduplicate layouts, never operator occurrences.
    reverse = _bindings(_adjoint(left), target, _INFER, memo)
    middles = chain((b.target for b in forward), (a.target for a in reverse),
                    _tensor_intermediates(left, right, source, target))
    seen = set()
    for middle in middles:
        if middle in seen or middle is None:
            continue
        seen.add(middle)
        for b in _bindings(right, source, middle, memo):
            for a in _bindings(left, middle, target, memo):
                yield _bound_binary("compose", a, b)


def _candidates(expr, space, target, memo):
    """Enumerate maps compatible with the input and optional output endpoint."""
    square = target is _INFER or target == space
    if expr.source is OPEN:
        if _square_only(expr) and square:
            try:
                yield _square_context(expr, space)
            except _Absent:
                pass
            return
        match expr.operation, expr.args:
            case "compose", (left, right):
                yield from _composition_bindings(left, right, space, target, memo)
            case "add", (left, right):
                if left is right:
                    for a in _bindings(left, space, target, memo):
                        yield _bound_binary("add", a, a)
                elif target is _INFER:
                    # Either summand may declare the otherwise missing output.
                    seen = set()
                    for operand in (left, right):
                        for bound in _bindings(operand, space, _INFER, memo):
                            if bound.target not in seen:
                                seen.add(bound.target)
                                yield from _bindings(expr, space, bound.target, memo)
                else:
                    for a in _bindings(left, space, target, memo):
                        for b in _bindings(right, space, target, memo):
                            yield _bound_binary("add", a, b)
            case "scale", (c, arg):
                for bound in _bindings(arg, space, target, memo):
                    yield Expression("scale", (c, bound), space, bound.target)
            case "dag", (arg,):
                yield from _bindings(_adjoint(arg), space, target, memo)
        return
    if expr.source == space and (target is _INFER or expr.target == target):
        yield expr
        return
    if expr.source is None:
        return
    if expr.target is None:
        yield from _bra_placements(expr, space, target)
        return
    if square:
        yield from _square_placements(expr, space)
    if target not in (_INFER, None, space) and expr.target is not None:
        yield from _between(expr, space, target)
    elif not is_endomorphism(expr) and target != space:
        # Without a declared output, a changing map can replace an exact
        # input subtree. Check each resulting layout for alternative placements.
        seen = set()
        for path, subtree, _ in _tensor_nodes(space):
            if subtree == expr.source:
                output = _replace_tensor_subtree(space, path, expr.target)
                if target is not _INFER and target != output:
                    continue
                if output not in seen:
                    seen.add(output)
                    yield from _bindings(expr, space, output, memo)


def _unique_binding(choices):
    first = next(choices, None)
    if first is None:
        raise _Absent("operator has no placement in the declared Hilbert space")
    second = next(choices, None)
    if second is not None:
        if first.target != second.target:
            raise SpaceError("ambiguous space placement; operator can also replace a tensor factor; specify target=")
        raise SpaceError("ambiguous space placement; select the intended sum sector or tensor axes")
    return first


@lru_cache(maxsize=512)
def place(expr, space, *, target=_INFER):
    """Bind a linear map at the input, optionally constraining its output."""
    require_space(space)
    if target is _INFER and _square_only(expr):
        return place_square(expr, space)
    memo = {}
    try:
        return _unique_binding(_bindings(expr, space, target, memo))
    finally:
        memo.clear()


def place_square(expr, space):
    """Resolve an operator term in a context that requires a square operator."""
    return place(expr, space, target=space)


def contextual_binary(operation, left, right):
    if all(expr.source is not None and expr.target is not None for expr in (left, right)):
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
            lifted = place(_adjoint(right), left.source)
        except _Absent:
            pass
        else:
            return Expression("compose", (left, _adjoint(lifted)), lifted.target, left.target)
    raise SpaceError("composition requires matching intermediate spaces or a unique map placement")


def on(value: Operator | Bra, space, *, target=_INFER, axes=None) -> Operator | Bra:
    """Bind to an input space. Select an output or ordered tensor axes when needed."""
    if not isinstance(value, (Operator, Bra)):
        raise TypeError("on requires an operator or bra, not a state")
    require_space(space)
    if target is not _INFER and target is not None:
        require_space(target)
    if axes is not None and not isinstance(axes, tuple):
        raise SpaceError("axes must be a tuple of increasing tensor axis indices")
    if axes is None:
        expr = place(value.expression, space, target=target)
    else:
        expr = _place_axes(value.expression, space, axes, target)
    if expr is value.expression:
        from .states import DensityOperator

        if expr.has_context or isinstance(value, DensityOperator):
            return value
    result = from_node(expr.with_context())
    if isinstance(result, Operator):
        # A collapse channel may later be selected through its bound operator.
        # Keep this relation on the public value, independent of node caches.
        object.__setattr__(result, "_placed_from", (value, axes))
    return result


@lru_cache(maxsize=256)
def _place_axes(expr, space, axes, target):
    leaves = factors(space)
    if (not isinstance(axes, tuple) or not axes or any(type(i) is not int for i in axes)
            or axes != tuple(sorted(set(axes))) or axes[0] < 0 or axes[-1] >= len(leaves)):
        raise SpaceError("axes must be a nonempty tuple of increasing tensor axis indices")
    path, local = next(((path, subtree) for path, subtree, start in _tensor_nodes(space)
                        if axes == tuple(range(start, start + len(factors(subtree))))),
                       (None, None))
    if path is None:
        local = reduce(and_, (leaves[i] for i in axes))

    memo = {}

    def choices():
        for term in _bindings(expr, local, local if target == space else _INFER, memo):
            if term.target is None:
                yield from _bra_placements(term, space, target, axes)
                continue
            if term.target == local:
                candidate = tensor_lift(term, space, axes)
            elif target not in (_INFER, None, space) and term.target is not None:
                yield from _between(term, space, target, axes)
                continue
            elif path is not None:
                candidate = _embed(term, space, path)
            else:
                _, _, output = tensor_map_geometry(term.source, term.target, space, axes)
                yield from _between(term, space, output, axes)
                continue
            if target is _INFER or target == candidate.target:
                yield candidate

    try:
        return _unique_binding(choices())
    finally:
        memo.clear()
