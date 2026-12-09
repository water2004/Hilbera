"""Bind local expressions to a declared sum or ordered tensor product."""

from functools import lru_cache, reduce
from itertools import chain
from operator import and_, attrgetter, itemgetter

from .expression import OPEN, Expression, is_endomorphism
from .linear import Bra, Operator, SpaceError, _tensor, dag, from_node
from .occurrences import (
    _child_paths, _product, _selected_axes, _tensor_leaf_paths, occurrence_pairs, section_layout,
    selected_occurrences, validate_axes,
)
from .spaces import (
    Space, SumSpace, TensorSpace, _replace_tensor_subtree, _tensor_nodes, factors, identity, reorder, require_space,
)


_INFER = object()


class _Absent(SpaceError):
    """No admissible placement (as distinct from multiple placements)."""


class ContextRequired(SpaceError):
    """Inspection requires a declared joint input or output."""


def _inspection_endpoints(expr, memo):
    """Only concrete scopes can propose endpoints for an open expression."""
    if expr not in memo:
        memo[expr] = [], _scope_proposals(expr, memo)
    yield from _replay(memo[expr])


def _scope_proposals(expr, memo):
    if expr.source is not OPEN:
        if expr.scoped:
            yield expr.source, expr.target
        return
    match expr.operation, expr.args:
        case "add", (left, right):
            proposals = chain(_inspection_endpoints(left, memo), _inspection_endpoints(right, memo))
        case "compose", (left, right):
            def from_edge(anchors, far):
                for outer, middle in anchors:
                    if _square_only(far):
                        yield outer, middle
                    else:
                        for bound in _bindings(far, middle, _INFER, memo):
                            yield outer, bound.target
            forward = from_edge(_inspection_endpoints(right, memo), left)
            inverse = ((t, s) for s, t in _inspection_endpoints(left, memo))
            backwards = from_edge(inverse, _adjoint(right))
            proposals = chain(forward, ((s, t) for t, s in backwards))
        case "dag", (a,):
            proposals = ((t, s) for s, t in _inspection_endpoints(a, memo))
        case ("scale", (_, a)) | ("power", (a, _)):
            yield from _inspection_endpoints(a, memo)
            return
        case _:
            raise ValueError(f"unsupported contextual operation {expr.operation!r}")
    seen = set()
    for pair in proposals:
        if pair not in seen:
            seen.add(pair)
            yield pair


def common_space(terms):
    """An agreed square endpoint or a unique declared scope fitting every term."""
    terms = tuple(terms)
    if not terms:
        return None
    space = terms[0].source
    if space not in (None, OPEN) and all(term.source == term.target == space for term in terms):
        return space
    memo = {}
    proposals = {s for term in terms for s, t in _inspection_endpoints(term, memo) if s == t}
    valid = []
    try:
        for space in proposals:
            if all(next(_bindings(term, space, space, memo), None) is not None for term in terms):
                valid.append(space)
        return valid[0] if len(valid) == 1 else None
    finally:
        memo.clear()


@lru_cache(maxsize=512)
def resolve_ambient(expr):
    """Inspect on endpoints supplied by a concrete operand of this expression."""
    if expr.source is not OPEN:
        return expr
    memo = {}

    def placements():
        for source, target in _inspection_endpoints(expr, memo):
            yield from _bindings(expr, source, target, memo)
    try:
        return _unique_binding(placements())
    except _Absent:
        raise ContextRequired("supply the joint tensor space or direct sum before evaluating this operator") from None
    finally:
        memo.clear()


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


def _replacement_space(source, target, joint, axes):
    """Replace an exact tensor subtree, or substitute equally many selected leaves."""
    for path, subtree, start in _tensor_nodes(joint):
        if subtree == source and axes == tuple(range(start, start + len(factors(source)))):
            return _replace_tensor_subtree(joint, path, target)
    if len(axes) == len(factors(target)):
        replacements = dict(zip(axes, factors(target), strict=True))
        return _replace_tensor_leaves(joint, (replacements.get(i, leaf) for i, leaf in enumerate(factors(joint))))
    return None


def _embed(expr, space, path):
    if not path:
        return expr
    side, *rest = path
    if side == 0:
        return _tensor(_embed(expr, space.left, rest), identity(space.right)._expression)
    return _tensor(identity(space.left)._expression, _embed(expr, space.right, rest))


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
    return from_node(_tensor((left or identity(space.left))._expression, (right or identity(space.right))._expression))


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
    local = expr if spectator is None else _tensor(expr, identity(spectator)._expression)
    Js = _inclusion(source, src, expr.source, spectator)
    Jt = None if expr.target is None else _inclusion(target, dst, expr.target, spectator)
    result = from_node(local)
    if Jt is not None:
        result = Jt @ result
    if Js is not None:
        result = result @ dag(Js)
    return result._expression


def _output_layouts(domains, ranges, space, axes=None):
    """Potential non-scalar outputs, without constructing any occurrence pairs."""
    leaves = factors(space)
    proposed = set()
    for domain in domains:
        if domain == space and (axes is None or axes == tuple(range(len(leaves)))):
            for output in ranges:
                if output not in proposed:
                    proposed.add(output)
                    yield output
            continue
        if space not in proposed:
            proposed.add(space)
            yield space
        changes = tuple(output for output in ranges if output != domain)
        if changes:
            choices = (axes,) if axes is not None else _tensor_occurrences(factors(domain), leaves)
            for selected in choices:
                if tuple(leaves[i] for i in selected) != factors(domain):
                    continue
                for end in changes:
                    output = _replacement_space(domain, end, space, selected)
                    if output is not None and output not in proposed:
                        proposed.add(output)
                        yield output


def map_occurrences(local_source, local_target, space, target=_INFER, axes=None):
    """Outer output and two occurrence paths, independent of operator coordinates."""
    if axes is not None:
        validate_axes(space, axes)
    if (local_source == space and (target is _INFER or local_target == target)
            and (axes is None or axes == tuple(range(len(factors(space)))))):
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

    outputs = _output_layouts((local_source,), (local_target,), space, axes) if target is _INFER else (target,)
    for output in outputs:
        if output is not None:
            for src, dst in occurrence_pairs(local_source, local_target, space, output, axes):
                yield output, src, dst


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
        operand, = expr.args
        return operand.with_scope() if expr.scoped else operand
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
    return Expression("dag", (expr,), expr.target, expr.source, expr.scoped)



def _bindings(expr, space, target, memo, hint=_INFER):
    """Replay a DAG node for these exact constraints within one binding request."""
    key = expr, space, target, hint
    if key not in memo:
        memo[key] = [], _candidates(expr, space, target, memo, hint)
    yield from _replay(memo[key])


def _replay(stream):
    values, pending = stream
    i = 0
    while True:
        if i == len(values):
            item = next(pending, None)
            if item is None:
                return
            values.append(item)
        yield values[i]
        i += 1


def _destination_layouts(domain, source, destination):
    """Only the axes touched by this input occurrence can change declaration."""
    if not isinstance(source, TensorSpace) or not isinstance(destination, TensorSpace):
        return
    before, after = factors(source), factors(destination)
    if len(before) != len(after) or domain is None:
        return
    for paths in selected_occurrences(domain, source, None):
        selected = _selected_axes(source, paths)
        leaves = (after[i] if i in selected else old for i, old in enumerate(before))
        yield _replace_tensor_leaves(source, leaves)


@lru_cache(maxsize=512)
def _identities(space):
    if isinstance(space, SumSpace):
        return _identities(space.left_space) | _identities(space.right_space)
    if isinstance(space, TensorSpace):
        return _identities(space.left) | _identities(space.right)
    return frozenset((space,))


@lru_cache(maxsize=512)
def _operand_identities(expr):
    if expr.source is not OPEN:
        return _identities(expr.source) | _identities(expr.target)
    return frozenset().union(*(_operand_identities(arg) for arg in expr.args
                               if isinstance(arg, Expression) and arg.source is not None))


def _independent_middle(left, right, source, target):
    """Prove which declared tensor axes each side must leave untouched."""
    if not isinstance(source, TensorSpace) or not isinstance(target, TensorSpace):
        return None
    lhs, rhs = _operand_identities(left), _operand_identities(right)
    if not lhs.isdisjoint(rhs):
        return None

    def intermediate(before, after):
        local = _identities(before) | _identities(after)
        touches_left, touches_right = not lhs.isdisjoint(local), not rhs.isdisjoint(local)
        if not touches_left:
            return after if touches_right or before == after else None
        if not touches_right:
            return before
        if isinstance(before, TensorSpace) and isinstance(after, TensorSpace):
            a = intermediate(before.left, after.left)
            b = intermediate(before.right, after.right)
            if a is not None and b is not None:
                return a & b
        return None

    return intermediate(source, target)


@lru_cache(maxsize=512)
def _local_endpoints(expr):
    """Local domains and ranges of sums and already composable map families."""
    if expr.source is not OPEN:
        return frozenset((expr.source,)), frozenset((expr.target,))
    if expr.operation == "scale":
        return _local_endpoints(expr.args[1])
    if expr.operation in ("add", "compose"):
        left, right = expr.args
        a, b = _local_endpoints(left)
        c, d = _local_endpoints(right)
        if a and c:
            if expr.operation == "add":
                return a | c, b | d
            if a == d and len(a) == 1:
                return c, b
    return frozenset(), frozenset()


def _contracted_middles(domains, local_middle, source):
    """Strip the selected sum inclusions at the matched internal edge."""
    for domain in domains:
        for paths in selected_occurrences(domain, source, None):
            natural, axes, spectator = section_layout(source, paths)
            if spectator is None:
                yield local_middle
            else:
                middle = _replacement_space(domain, local_middle, natural, axes)
                if middle is None:
                    continue
                # Tensor parentheses on an internal spectator are a coordinate
                # choice. Both operators are checked in its ordered factors.
                yield reduce(and_, factors(middle))


def _outputs(expr, source, memo, hint=_INFER):
    """Nominate a shared endpoint; the caller verifies both maps on it."""
    if expr.source is OPEN:
        for bound in _bindings(expr, source, _INFER, memo, hint):
            yield bound.target
    elif expr.target is None:
        for output, _, _ in map_occurrences(expr.source, None, source):
            yield output
    elif expr.source is not None:
        yield from _output_layouts((expr.source,), (expr.target,), source)
        if hint is not _INFER:
            yield from _destination_layouts(expr.source, source, hint)


def _composition_bindings(left, right, source, target, memo, hint):
    """A shared edge must be reached by one of its two incident maps."""
    left_sources, ranges = _local_endpoints(left)
    domains, right_targets = _local_endpoints(right)
    if left_sources == right_targets and len(left_sources) == 1:
        # A sum of rows into B followed by a sum of columns out of B has a
        # declared local contraction even if B does not occur in either
        # ambient sum. Keep the two sums factored across that edge.
        middle, = left_sources
        if target is _INFER:
            outputs = _output_layouts(domains, ranges, source)
            if hint is not _INFER:
                outputs = chain(outputs, *(_destination_layouts(domain, source, hint) for domain in domains))
            tried = set()
            for output in outputs:
                if output not in tried:
                    tried.add(output)
                    yield from _composition_bindings(left, right, source, output, memo, hint)
            return
        middles = _contracted_middles(domains, middle, source)
        if target is not None:
            middles = chain(middles, _contracted_middles(ranges, middle, target))
    else:
        destination = hint if target is _INFER else target
        if target is _INFER or target is None:
            for b in _bindings(right, source, _INFER, memo, destination):
                for a in _bindings(left, b.target, target, memo, destination):
                    yield _bound_binary("compose", a, b)
            return
        proven = _independent_middle(left, right, source, target)
        if proven is not None:
            middles = (proven,)
        else:
            middles = chain(_outputs(right, source, memo, target), _outputs(_adjoint(left), target, memo, source))
    seen = set()
    for middle in middles:
        if middle in seen or middle is None:
            continue
        seen.add(middle)
        for b in _bindings(right, source, middle, memo):
            for a in _bindings(left, middle, target, memo):
                yield _bound_binary("compose", a, b)


def _group_bindings(terms, source, target, memo, hint=_INFER, axes=None):
    """Parallel summands or Kraus arms must all reach the same output."""
    terms = tuple(terms)
    unique = tuple(dict.fromkeys(terms))

    def alternatives(term, output):
        if axes is not None:
            return _axes_bindings(term, source, axes, output, memo)
        return _bindings(term, source, output, memo, hint if output is _INFER else _INFER)

    if target is _INFER and hint is _INFER and all(_square_only(term) for term in unique):
        target = source
    if target is _INFER:
        seen = set()
        for term in unique:
            outputs = _outputs(term, source, memo, hint) if axes is None else (b.target for b in alternatives(term, _INFER))
            for output in outputs:
                if output not in seen:
                    seen.add(output)
                    yield from _group_bindings(terms, source, output, memo, axes=axes)
        return
    choices = {term: alternatives(term, target) for term in unique}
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
            for output in _destination_layouts(expr.source, space, hint):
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


def place_group(expressions, source, *, target=_INFER, axes=None):
    """Bind Kraus operators with joint input and common output constraints."""
    require_space(source)
    memo = {}
    try:
        choices = _group_bindings(expressions, source, target, memo, axes=axes)
        return _unique_binding(choices, output=lambda group: group[0].target)
    finally:
        memo.clear()


def _unique_binding(choices, output=attrgetter("target")):
    first = next(choices, None)
    if first is None:
        raise _Absent("operator has no placement in the declared Hilbert space")
    second = next(choices, None)
    if second is not None:
        if output(first) != output(second):
            raise SpaceError("ambiguous space placement; operator can also replace a tensor factor; specify target=")
        raise SpaceError("ambiguous space placement; select the intended sum sector or tensor axes")
    return first


@lru_cache(maxsize=512)
def map_occurrence(local_source, local_target, space, target=_INFER, axes=None):
    """Resolve one geometric site before constructing numerical or symbolic actions."""
    sites = map_occurrences(local_source, local_target, space, target, axes)
    return _unique_binding(sites, output=itemgetter(0))


def _place_concrete(expr, space, target, axes=None):
    if axes is None and expr.source == space and (target is _INFER or target == expr.target):
        return expr
    output, src, dst = map_occurrence(expr.source, expr.target, space, target, axes)
    return _extend(expr, space, output, src, dst)


@lru_cache(maxsize=512)
def place(expr, space, *, target=_INFER):
    """Bind a linear map at the input, optionally constraining its output."""
    require_space(space)
    if expr.source is not OPEN:
        return _place_concrete(expr, space, target)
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


def _join_composable_edges(left, right):
    """Compose adjacent concrete maps even across parentheses in an open product."""
    sources, _ = _local_endpoints(left)
    _, targets = _local_endpoints(right)
    if len(sources) == 1 and sources == targets:
        return _product_node(left, right)
    if left.source is OPEN and left.operation == "scale":
        coefficient, operand = left.args
        joined = _join_composable_edges(operand, right)
    elif right.source is OPEN and right.operation == "scale":
        coefficient, operand = right.args
        joined = _join_composable_edges(left, operand)
    else:
        coefficient = None
    if coefficient is not None:
        if joined is None:
            return None
        return Expression("scale", (coefficient, joined), joined.source, joined.target, joined.scoped)
    if left.source is OPEN and left.operation == "compose":
        a, b = left.args
        joined = _join_composable_edges(b, right)
        if joined is not None:
            return _product_node(a, joined)
    elif right.source is OPEN and right.operation == "compose":
        a, b = right.args
        joined = _join_composable_edges(left, a)
        if joined is not None:
            return _product_node(joined, b)
    return None


def _product_node(left, right):
    if left.source is not OPEN and left.source == right.target:
        node = _bound_binary("compose", left, right)
        return node.with_scope() if left.scoped or right.scoped else node
    return Expression("compose", (left, right), OPEN, OPEN)


def contextual_binary(operation, left, right):
    if all(expr.source is not None and expr.target is not None for expr in (left, right)):
        if operation == "compose":
            joined = _join_composable_edges(left, right)
            if joined is not None:
                return joined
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
    if right.target is not None and left.source not in (None, OPEN):
        try:
            lifted = place(_adjoint(right), left.source)
        except _Absent:
            pass
        else:
            # The adjoint of a local bra with surviving spectators is a
            # rectangular insertion. A ket entering a sum still needs its J.
            if right.source is not None or lifted.target is not None:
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
        return (source, target), _tensor_leaf_paths(source), _tensor_leaf_paths(target)
    previous = expr.operand.occurrence
    if (expr.source, expr.target) == (source, target):
        return previous
    _, src, dst = map_occurrence(expr.source, expr.target, source, target, axes)
    if previous is None:
        return None, src, dst
    scope, inputs, outputs = previous
    return scope, _rebase_paths(expr.source, inputs, src), _rebase_paths(expr.target, outputs, dst)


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
        expr = place(value._expression, space, target=target)
    else:
        expr = _place_axes(value._expression, space, axes, target)
        if value._expression.source is OPEN:
            return from_node(expr)
    if expr is value._expression:
        from .states import DensityOperator

        if expr.scoped or isinstance(value, DensityOperator):
            return value
    if isinstance(value, Operator) and expr.target is not None:
        return from_node(_named_binding(value._expression, expr, axes))
    return from_node(expr.with_scope())


def _axis_space(space, axes):
    return _replace_tensor_leaves(space, (leaf if i in axes else None for i, leaf in enumerate(factors(space))))


def _axes_bindings(expr, space, axes, target, memo):
    validate_axes(space, axes)
    if expr.source is not OPEN:
        yield from _atomic_bindings(expr, space, target, axes)
        return
    leaves = factors(space)
    if len(axes) == len(leaves):
        for term in _bindings(expr, space, target, memo):
            yield _named_binding(expr, term)
        return
    # Evaluate the polynomial within the selected input. When both outer
    # endpoints declare the same spectator axes, they fix the local output.
    local = _axis_space(space, axes)
    output = _INFER
    if target is not _INFER and target is not None:
        other = factors(target)
        if len(other) == len(leaves) and all(other[i] == leaf for i, leaf in enumerate(leaves) if i not in axes):
            output = _axis_space(target, axes)
    for term in _bindings(expr, local, output, memo):
        for final, src, dst in map_occurrences(term.source, term.target, space, target, axes):
            bound = _extend(term, space, final, src, dst)
            yield bound.as_placement(expr, ((local, term.target), src, dst))


@lru_cache(maxsize=256)
def _place_axes(expr, space, axes, target):
    if expr.source is not OPEN:
        return _place_concrete(expr, space, target, axes)
    memo = {}
    try:
        return _unique_binding(_axes_bindings(expr, space, axes, target, memo))
    finally:
        memo.clear()
