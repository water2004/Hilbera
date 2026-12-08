"""Bind local expressions to a declared sum or ordered tensor product."""

from functools import lru_cache, reduce
from itertools import chain
from operator import and_

from .expression import OPEN, Expression, is_endomorphism
from .linear import Bra, Operator, SpaceError, _tensor, dag, from_node
from .occurrences import (
    _child_paths, _occurrences, _product, _selected_axes, _tensor_leaf_paths, occurrence_pairs, section_layout,
    selected_occurrences, validate_axes,
)
from .spaces import (
    Space, SumSpace, TensorSpace, _replace_tensor_subtree, _tensor_nodes, factors, identity, reorder, require_space,
)


_INFER = object()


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


class ContextRequired(SpaceError):
    """Inspection requires a declared joint input or output."""


@lru_cache(maxsize=512)
def _inspection_endpoints(expr):
    """Outer endpoint proposals from actual state/binding declarations in the DAG."""
    if expr.source is not OPEN:
        return ((expr.source, expr.target),) if expr.scoped else ()
    match expr.operation, expr.args:
        case "add", (left, right):
            pairs = (*_inspection_endpoints(left), *_inspection_endpoints(right))
        case "compose", (left, right):
            # An anchor in the middle supplies the output for its right-hand
            # neighbour and the input for its left-hand neighbour.
            pairs = []
            for source, middle in _inspection_endpoints(right):
                for a in _bindings(left, middle, _INFER, {}):
                    pairs.append((source, a.target))
            for middle, target in _inspection_endpoints(left):
                for b in _bindings(_adjoint(right), middle, _INFER, {}):
                    pairs.append((b.target, target))
        case "dag", (a,):
            pairs = ((t, s) for s, t in _inspection_endpoints(a))
        case ("scale", (_, a)) | ("power", (a, _)):
            return _inspection_endpoints(a)
        case _:
            raise ValueError(f"unsupported contextual operation {expr.operation!r}")
    return tuple(dict.fromkeys(pairs))


def common_space(terms):
    """An agreed square endpoint or a unique declared scope fitting every term."""
    terms = tuple(terms)
    if not terms:
        return None
    space = terms[0].source
    if space not in (None, OPEN) and all(term.source == term.target == space for term in terms):
        return space
    proposals = {s for term in terms for s, t in _inspection_endpoints(term) if s == t}
    valid = []
    for space in proposals:
        try:
            for term in terms:
                place_square(term, space)
        except SpaceError:
            continue
        valid.append(space)
    return valid[0] if len(valid) == 1 else None


@lru_cache(maxsize=512)
def resolve_ambient(expr):
    """Inspect on endpoints supplied by a concrete operand of this expression."""
    if expr.source is not OPEN:
        return expr
    def placements():
        for source, target in _inspection_endpoints(expr):
            yield from _bindings(expr, source, target, {})
    try:
        return _unique_binding(placements())
    except _Absent:
        raise ContextRequired("supply the joint tensor space or direct sum before evaluating this operator") from None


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
    if axes is None:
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
    if len(axes) != len(factors(target)):
        raise _Absent("supply the rectangular map's output space or reorder its source into a tensor subtree")
    replacements = dict(zip(axes, factors(target), strict=True))
    surviving = _replace_tensor_leaves(joint, (replacements.get(i, leaf) for i, leaf in enumerate(leaves)))
    return axes, axes, surviving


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


def _sector_include(space, paths):
    """Map the selected natural-order sector into the ambient space; None is identity."""
    if not paths or paths == ((),):
        return None
    if isinstance(space, SumSpace):
        side = paths[0][0]
        branch = space.right if side else space.left
        inside = _sector_include(branch.source, _child_paths(paths, side))
        return branch if inside is None else branch @ inside
    left = _sector_include(space.left, _child_paths(paths, 0))
    right = _sector_include(space.right, _child_paths(paths, 1))
    if left is None and right is None:
        return None
    return from_node(_tensor((left or identity(space.left)).expression, (right or identity(space.right)).expression))


def _inclusion(space, paths, local, spectator):
    """J from local ⊗ ordered spectators to the selected ambient sector."""
    natural, axes, _ = section_layout(space, paths)
    include = _sector_include(space, paths)
    grouped = _product(local, spectator)
    other = tuple(i for i in range(len(factors(natural))) if i not in axes)
    order = tuple((axes + other).index(i) for i in range(len(axes) + len(other)))
    if grouped != natural or order != tuple(range(len(order))):
        change = reorder(grouped, natural, order=order)
        include = change if include is None else include @ change
    return include


def _extend(expr, source, target, src, dst):
    """Lower a proved occurrence pair, retaining tensor lifts and diagonal blocks."""
    if source == target:
        if isinstance(source, SumSpace) and src[0] and dst[0] and src[0][0] == dst[0][0]:
            side = src[0][0]
            branch = source.right_space if side else source.left_space
            inner = _extend(expr, branch, branch, _child_paths(src, side), _child_paths(dst, side))
            blocks = (_zero(source.left_space), inner) if side else (inner, _zero(source.right_space))
            return Expression("sum", blocks, source, source)
        if isinstance(source, TensorSpace):
            leaves, paths = factors(source), _tensor_leaf_paths(source)
            axes = _selected_axes(source, src)
            roots = tuple(paths[i] for i in axes)
            if roots == src == dst and is_endomorphism(expr):
                return tensor_lift(expr, source, axes)
            if len(axes) < len(paths):
                active = reduce(and_, (leaves[i] for i in axes))
                def restrict(selected):
                    return tuple(new + path[len(old):] for old, new in zip(roots, _tensor_leaf_paths(active), strict=True)
                                 for path in selected if path[:len(old)] == old)
                inner = _extend(expr, active, active, restrict(src), restrict(dst))
                return tensor_lift(inner, source, axes)
    if expr.source == source and expr.target == target:
        return expr
    # A subtree replacement has the same J geometry with no permutations.
    # Verify both path lists: equal output trees alone do not identify a site.
    if target is not None:
        for path, subtree, _ in _tensor_nodes(source):
            if subtree != expr.source or _replace_tensor_subtree(source, path, expr.target) != target:
                continue
            if (src == tuple(path + p for p in _tensor_leaf_paths(expr.source))
                    and dst == tuple(path + p for p in _tensor_leaf_paths(expr.target))):
                return _embed(expr, source, path)
    _, _, spectator = section_layout(source, src)
    local = expr if spectator is None else _tensor(expr, identity(spectator).expression)
    Js = _inclusion(source, src, expr.source, spectator)
    Jt = None if expr.target is None else _inclusion(target, dst, expr.target, spectator)
    result = from_node(local)
    if Jt is not None:
        result = Jt @ result
    if Js is not None:
        result = result @ dag(Js)
    return result.expression


def map_occurrences(local_source, local_target, space, target=_INFER, axes=None):
    """Outer output and two occurrence paths, independent of operator coordinates."""
    if axes is not None:
        validate_axes(space, axes)
    if local_source == space and (target is _INFER or local_target == target) and axes is None:
        dst = () if local_target is None else _tensor_leaf_paths(local_target)
        yield local_target, _tensor_leaf_paths(space), dst
        return
    if local_source is None:
        return
    if local_target is None:
        for src in selected_occurrences(local_source, space, axes):
            _, _, surviving = section_layout(space, src)
            if target is _INFER or target == surviving:
                yield surviving, src, ()
        return

    def fixed(output):
        for src, dst in occurrence_pairs(local_source, local_target, space, output, axes):
            yield output, src, dst

    if target is not _INFER:
        if target is not None:
            yield from fixed(target)
        return

    yield from fixed(space)
    if local_source == local_target:
        return
    # Only an actual tensor occurrence determines a new outer space. Entering
    # a sum sector cannot determine the other sectors of a new output sum.
    leaves = factors(space)
    seen = {space}
    choices = (axes,) if axes is not None else _tensor_occurrences(factors(local_source), leaves)
    for selected in choices:
        if tuple(leaves[i] for i in selected) != factors(local_source):
            continue
        try:
            _, _, output = tensor_map_geometry(local_source, local_target, space, selected)
        except _Absent:
            continue
        if output not in seen:
            seen.add(output)
            yield from fixed(output)


def _atomic_bindings(expr, space, target, axes=None):
    if expr.source == space and (target is _INFER or expr.target == target) and axes is None:
        yield expr
        return
    for output, src, dst in map_occurrences(expr.source, expr.target, space, target, axes):
        yield _extend(expr, space, output, src, dst)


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



def _bindings(expr, space, target, memo, hint=_INFER):
    """Replay a DAG node for these exact constraints within one binding request."""
    key = expr, space, target, hint
    if key not in memo:
        memo[key] = [], _candidates(expr, space, target, memo, hint)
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


def _atomic_outputs(expr, source, destination):
    """Only the axes touched by this input occurrence can change declaration."""
    if not isinstance(source, TensorSpace) or not isinstance(destination, TensorSpace):
        return
    before, after = factors(source), factors(destination)
    if len(before) != len(after) or expr.source is None or expr.target is None:
        return
    for paths in _occurrences(factors(expr.source), source):
        selected = _selected_axes(source, paths)
        leaves = (after[i] if i in selected else old for i, old in enumerate(before))
        yield _replace_tensor_leaves(source, leaves)


def _composition_bindings(left, right, source, target, memo, hint):
    """A shared edge must be reached by one of its two incident maps."""
    destination = hint if target is _INFER else target
    forward = _bindings(right, source, _INFER, memo, destination)
    if target is _INFER or target is None:
        for b in forward:
            for a in _bindings(left, b.target, target, memo, destination):
                yield _bound_binary("compose", a, b)
        return
    # The same intermediate can be discovered from both ends. Bind its
    # two maps once; distinct occurrences with that endpoint still count.
    reverse = _bindings(_adjoint(left), target, _INFER, memo, source)
    middles = set()
    for bound in chain(forward, reverse):
        middle = bound.target
        if middle in middles or middle is None:
            continue
        middles.add(middle)
        for b in _bindings(right, source, middle, memo):
            for a in _bindings(left, middle, target, memo):
                yield _bound_binary("compose", a, b)


def _group_bindings(terms, source, target, memo, hint=_INFER):
    """Parallel summands or Kraus arms must all reach the same output."""
    terms = tuple(terms)
    unique = tuple(dict.fromkeys(terms))
    if target is _INFER:
        seen = set()
        for term in unique:
            for bound in _bindings(term, source, _INFER, memo, hint):
                if bound.target not in seen:
                    seen.add(bound.target)
                    yield from _group_bindings(terms, source, bound.target, memo)
        return
    choices = {term: _bindings(term, source, target, memo) for term in unique}
    first = {term: next(stream, None) for term, stream in choices.items()}
    if any(value is None for value in first.values()):
        return
    yield tuple(first[term] for term in terms)
    # Once two real placements share these endpoints, downstream constraints
    # cannot distinguish them. There is no need for a Cartesian product.
    for term, stream in choices.items():
        alternate = next(stream, None)
        if alternate is not None:
            yield tuple(alternate if arg is term else first[arg] for arg in terms)
            return


def _candidates(expr, space, target, memo, hint):
    if expr.source is not OPEN:
        seen = set()
        for bound in _atomic_bindings(expr, space, target):
            seen.add(bound.target)
            yield bound
        if target is _INFER and hint is not _INFER and hint != space:
            for output in _atomic_outputs(expr, space, hint):
                if output not in seen:
                    seen.add(output)
                    yield from _atomic_bindings(expr, space, output)
        return
    # A product of endomorphisms on a single declared system needs no
    # intermediate system proposal. Use the same DAG memo as other operands.
    if target is _INFER and hint is _INFER and _square_only(expr):
        target = space
    match expr.operation, expr.args:
        case "compose", (left, right):
            if target == space and _square_only(expr):
                for a, b in _group_bindings((left, right), space, space, memo):
                    yield _bound_binary("compose", a, b)
            else:
                yield from _composition_bindings(left, right, space, target, memo, hint)
        case "add", (left, right):
            for a, b in _group_bindings((left, right), space, target, memo, hint):
                yield _bound_binary("add", a, b)
        case "scale", (c, arg):
            for bound in _bindings(arg, space, target, memo, hint):
                yield Expression("scale", (c, bound), space, bound.target)
        case "dag", (arg,):
            yield from _bindings(_adjoint(arg), space, target, memo, hint)
        case "power", (arg, n):
            if target is _INFER or target == space:
                for bound in _bindings(arg, space, space, memo):
                    yield Expression("power", (bound, n), space, space)
        case _:
            raise ValueError(f"unsupported contextual operation {expr.operation!r}")


def place_group(expressions, source, *, target=_INFER):
    """Bind Kraus operators with joint input and common output constraints."""
    require_space(source)
    memo = {}
    try:
        choices = _group_bindings(expressions, source, target, memo)
        first = next(choices, None)
        if first is None:
            raise _Absent("operators have no placement with shared input and target spaces")
        second = next(choices, None)
        if second is not None:
            raise SpaceError("ambiguous group placement; specify the output and local occurrences")
        return first
    finally:
        memo.clear()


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


def _rebase_paths(space, inner, outer):
    """Express positions inside a local factor in the enclosing coordinate tree."""
    leaves = _tensor_leaf_paths(space)
    return tuple(placed + path[len(leaf):] for path in inner
                 for leaf, placed in zip(leaves, outer, strict=True) if path[:len(leaf)] == leaf)


def _operator_occurrence(expr, source, target, axes=None):
    """A symbol's input/output positions, independent of binding stages and caches."""
    if expr.source is OPEN:
        # A polynomial in different local maps acquires its first complete
        # endpoints here. Its scope matters (e.g. the identity of a zeroth power).
        if axes == tuple(range(len(factors(source)))):
            axes = None
        return (source, target, axes), _tensor_leaf_paths(source), _tensor_leaf_paths(target)
    previous = expr.operand.occurrence
    if (expr.source, expr.target) == (source, target):
        return previous
    pairs = occurrence_pairs(expr.source, expr.target, source, target, axes)
    occurrence = next(pairs, None)
    if occurrence is None or next(pairs, None) is not None:
        raise SpaceError("operator does not identify a unique occurrence at the declared endpoints")
    if previous is None:
        return None, *occurrence
    scope, inputs, outputs = previous
    return (scope, _rebase_paths(expr.source, inputs, occurrence[0]),
            _rebase_paths(expr.target, outputs, occurrence[1]))


@lru_cache(maxsize=512)
def _named_binding(original, bound, axes=None):
    """A fresh scoped node shares its symbol with precisely this input amplitude."""
    occurrence = _operator_occurrence(original, bound.source, bound.target, axes)
    return bound.as_placement(original, occurrence)


def place_amplitude(expr, space):
    """Bind one declared collapse amplitude, retaining its location for selectors."""
    bound = place_square(expr, space)
    return expr if bound is expr else _named_binding(expr, bound)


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

        if expr.scoped or isinstance(value, DensityOperator):
            return value
    if isinstance(value, Operator) and expr.target is not None:
        return from_node(_named_binding(value.expression, expr, axes))
    return from_node(expr.with_scope())


@lru_cache(maxsize=256)
def _place_axes(expr, space, axes, target):
    leaves = factors(space)
    validate_axes(space, axes)
    if expr.source is not OPEN:
        return _unique_binding(_atomic_bindings(expr, space, target, axes))
    # For a deferred expression the chosen axes declare one complete local
    # context for its operands; preserve the parent grouping if it exists.
    local = next((subtree for _, subtree, i in _tensor_nodes(space)
                  if axes == tuple(range(i, i + len(factors(subtree))))), None)
    if local is None:
        local = reduce(and_, (leaves[i] for i in axes))
    memo = {}
    try:
        def choices():
            for term in _bindings(expr, local, local if target == space else _INFER, memo):
                yield from _atomic_bindings(term, space, target, axes)
        return _unique_binding(choices())
    finally:
        memo.clear()
