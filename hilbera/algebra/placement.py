"""Resolve local linear maps from physical endpoints and spectator identities."""

from functools import lru_cache
from itertools import chain
from operator import attrgetter, itemgetter

from .expression import OPEN, Expression, is_endomorphism
from .linear import SpaceError, _tensor, dag, from_node
from .space_base import UNIT
from .occurrences import Section, map_sections, section_layout, selected_section
from .spaces import (
    Space, SumSpace, TensorSpace, factors, identities, identity, require_space, tensor_product,
    tensor_quotient,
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


@lru_cache(maxsize=512)
def _edge_scopes(expr, source):
    """Known outer endpoints of a composition, without solving its middle."""
    if expr.source is not OPEN:
        return (expr.source if source else expr.target,) if expr.scoped else ()
    if expr.operation == "compose":
        return _edge_scopes(expr.args[1 if source else 0], source)
    if expr.operation == "scale":
        return _edge_scopes(expr.args[1], source)
    if expr.operation == "dag":
        return _edge_scopes(expr.args[0], not source)
    if expr.operation == "power":
        return _edge_scopes(expr.args[0], source)
    if expr.operation == "add":
        return tuple(dict.fromkeys(_edge_scopes(expr.args[0], source) + _edge_scopes(expr.args[1], source)))
    return ()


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
            inputs, outputs = _edge_scopes(right, True), _edge_scopes(left, False)
            outer = ((s, t) for s in inputs for t in outputs)
            proposals = chain(outer, forward, ((s, t) for t, s in backwards))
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
    if space not in (UNIT, OPEN) and all(term.source == term.target == space for term in terms):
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


def _replacement_space(source, target, joint):
    """Replace a genuine common tensor factor, independent of its spelling."""
    spectator = tensor_quotient(joint, source)
    if spectator is None:
        return None
    try:
        return tensor_product(target, spectator)
    except SpaceError:
        return None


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


def _sector_include(space, section):
    """Inclusion of a complete coherent support; None is the identity."""
    support = section.space
    return None if support == space else space.inclusion(support)


def _extend(expr, source, target, src, dst):
    """Jt (A tensor I_R) Js†, with the whole spectator family R at once."""
    if expr.source == source and expr.target == target:
        return expr
    support_in, axes, spectator = section_layout(source, src)
    support_out, _, _ = section_layout(target, dst)
    if (source == target == support_in == support_out
            and is_endomorphism(expr) and axes):
        return tensor_lift(expr, source, axes)
    if source == target and isinstance(source, TensorSpace):
        # Keep every independent ambient spectator outside the active action.
        # A sector projector on G inside (G|E)&N is a small operator on G|E
        # tensored with I_N, even though its support itself is only G&N.
        active_ids = identities(expr.source) | identities(expr.target)
        leaves = factors(source)
        active_axes = tuple(i for i, part in enumerate(leaves)
                            if identities(part) & active_ids)
        if active_axes and len(active_axes) < len(leaves):
            active = tensor_product(*(leaves[i] for i in active_axes))
            rest = tensor_product(*(part for i, part in enumerate(leaves) if i not in active_axes))
            remaining = tensor_quotient(spectator, rest)
            if remaining is not None:
                inner = _extend(expr, active, active,
                                Section(expr.source, remaining), Section(expr.target, remaining))
                return tensor_lift(inner, source, active_axes)
    local = expr if spectator is UNIT else _tensor(expr, identity(spectator)._expression)
    Js, Jt = _sector_include(source, src), _sector_include(target, dst)
    result = from_node(local)
    if Jt is not None:
        result = Jt @ result
    if Js is not None:
        result = result @ dag(Js)
    return result._expression


def _output_layouts(domains, ranges, space):
    """Only the given system, an exact endpoint, or physical factor replacement."""
    proposed = set()
    for domain in domains:
        if domain == space:
            outputs = ranges
        else:
            outputs = chain((space,), (_replacement_space(domain, end, space) for end in ranges))
        for output in outputs:
            if output is not None and output not in proposed:
                proposed.add(output)
                yield output


def map_occurrences(local_source, local_target, space, target=_INFER):
    """Yield possible output systems, each with one complete coherent action."""
    if local_source == space and (target is _INFER or local_target == target):
        yield local_target, Section(local_source, UNIT), Section(local_target, UNIT)
        return
    if target is _INFER and (local_source is UNIT or local_target is UNIT):
        # Automatic insertion/contraction must cover the entire input. Partial
        # occupancy needs explicit endpoints defining the intended linear map.
        output = _replacement_space(local_source, local_target, space)
        outputs = () if output is None else (output,)
    else:
        outputs = _output_layouts((local_source,), (local_target,), space) if target is _INFER else (target,)
    for output in outputs:
        try:
            sections = map_sections(local_source, local_target, space, output)
        except SpaceError:
            # An endpoint proposal can fail while another complete proposal
            # succeeds. Absence must not terminate the enclosing DAG search.
            continue
        if sections is not None:
            yield output, *sections


def _atomic_bindings(expr, space, target):
    if expr.source == space and (target is _INFER or expr.target == target):
        yield expr
        return
    for output, src, dst in map_occurrences(expr.source, expr.target, space, target):
        yield _extend(expr, space, output, src, dst)

@lru_cache(maxsize=256)
def _zero(space):
    return Expression("scalar", (0j,), UNIT, UNIT) if space is UNIT else Expression("zero", (space.dim,), space, space)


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


def _destination_layouts(domain, source, destination, local_target=None):
    """Use explicitly declared destination factors, never invent new sectors."""
    if not isinstance(source, TensorSpace) or not isinstance(destination, TensorSpace):
        return
    touched = identities(domain) | (identities(local_target) if local_target is not None else frozenset())
    before, after = factors(source), factors(destination)
    changed = tuple(factor for factor in before if not identities(factor).isdisjoint(touched))
    replacements = tuple(factor for factor in after if not identities(factor).isdisjoint(touched))
    if not changed or not replacements:
        return
    try:
        yield tensor_product(*(factor for factor in before if factor not in changed), *replacements)
    except SpaceError:
        return


@lru_cache(maxsize=512)
def _operand_identities(expr):
    if expr.source is not OPEN:
        return identities(expr.source) | identities(expr.target)
    return frozenset().union(*(_operand_identities(arg) for arg in expr.args if isinstance(arg, Expression)))


def _independent_middle(left, right, source, target):
    """The two disjoint physical supports fix their shared intermediate."""
    if not isinstance(source, TensorSpace) or not isinstance(target, TensorSpace):
        return None
    lhs, rhs = _operand_identities(left), _operand_identities(right)
    if not lhs.isdisjoint(rhs):
        return None
    before, after = factors(source), factors(target)
    if any(not identities(f).isdisjoint(lhs) and not identities(f).isdisjoint(rhs) for f in before + after):
        return None
    keep = tuple(f for f in before if identities(f).isdisjoint(rhs))
    changed = tuple(f for f in after if not identities(f).isdisjoint(rhs))
    try:
        return tensor_product(*keep, *changed)
    except SpaceError:
        return None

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
    """A declared contracted edge carries the complete spectator family."""
    for domain in domains:
        try:
            section = selected_section(domain, source)
            if section is not None:
                yield tensor_product(local_middle, section.spectator)
        except SpaceError:
            continue


def _outputs(expr, source, memo, hint=_INFER):
    if expr.source is OPEN:
        for bound in _bindings(expr, source, _INFER, memo, hint):
            yield bound.target
    elif expr.target is UNIT:
        for output, _, _ in map_occurrences(expr.source, UNIT, source):
            yield output
    else:
        yield from _output_layouts((expr.source,), (expr.target,), source)
        if hint is not _INFER:
            yield from _destination_layouts(expr.source, source, hint, expr.target)

def _composition_bindings(left, right, source, target, memo, hint):
    """A shared edge must be reached by one of its two incident maps."""
    # Endpoint identities constrain a whole map. They must not first be
    # compressed to a smaller tentative intermediate, which would contradict
    # the complete-endpoint contract for general concrete maps.
    if left.operation == "identity" and left.source == target:
        yield from _bindings(right, source, target, memo, hint)
        return
    if right.operation == "identity" and right.source == source:
        yield from _bindings(left, source, target, memo, hint)
        return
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
        if target is not UNIT:
            middles = chain(middles, _contracted_middles(ranges, middle, target))
    else:
        destination = hint if target is _INFER else target
        if target is _INFER or target is UNIT:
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
        if middle in seen:
            continue
        seen.add(middle)
        for b in _bindings(right, source, middle, memo):
            for a in _bindings(left, middle, target, memo):
                yield _bound_binary("compose", a, b)


def _group_bindings(terms, source, target, memo, hint=_INFER):
    """Parallel summands or Kraus arms must all reach the same output."""
    terms = tuple(terms)
    unique = tuple(dict.fromkeys(terms))

    def alternatives(term, output):
        return _bindings(term, source, output, memo, hint if output is _INFER else _INFER)

    if target is _INFER and hint is _INFER and all(_square_only(term) for term in unique):
        target = source
    if target is _INFER:
        seen = set()
        for term in unique:
            outputs = _outputs(term, source, memo, hint)
            for output in outputs:
                if output not in seen:
                    seen.add(output)
                    yield from _group_bindings(terms, source, output, memo)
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
            for output in _destination_layouts(expr.source, space, hint, expr.target):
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
        return _unique_binding(choices, output=lambda group: group[0].target)
    finally:
        memo.clear()


def _unique_binding(choices, output=attrgetter("target")):
    first = next(choices, None)
    if first is None:
        raise _Absent("operator has no placement with complete local endpoints in the declared Hilbert space")
    second = next(choices, None)
    if second is not None:
        if output(first) != output(second):
            raise SpaceError("ambiguous space placement; operator can also replace a tensor factor; specify target=")
        raise SpaceError("ambiguous linear-map endpoints; specify the complete source and target")
    return first


@lru_cache(maxsize=512)
def map_occurrence(local_source, local_target, space, target=_INFER):
    """Resolve a complete physical action before constructing numerical arrays."""
    sites = map_occurrences(local_source, local_target, space, target)
    return _unique_binding(sites, output=itemgetter(0))


def _place_concrete(expr, space, target):
    if expr.source == space and (target is _INFER or target == expr.target):
        return expr
    output, src, dst = map_occurrence(expr.source, expr.target, space, target)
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
    if operation == "add":
        if any(expr.source is UNIT or expr.target is UNIT for expr in (left, right)):
            raise SpaceError("addition requires the same source and target for linear maps")
        return Expression(operation, (left, right), OPEN, OPEN)
    # General operator products can await a declared tensor or sum context.
    if all(expr.source is not UNIT and expr.target is not UNIT for expr in (left, right)):
        joined = _join_composable_edges(left, right)
        return joined if joined is not None else Expression(operation, (left, right), OPEN, OPEN)
    if right.target is not OPEN:
        try:
            lifted = place(left, right.target)
        except _Absent:
            pass
        else:
            return Expression("compose", (lifted, right), right.source, lifted.target,
                              scoped=True)
    if left.source is not OPEN:
        try:
            lifted = place(_adjoint(right), left.source)
        except _Absent:
            pass
        else:
            return Expression("compose", (left, _adjoint(lifted)), lifted.target, left.target,
                              scoped=True)
    # A state fixes its entire domain. Missing factors cannot be invented.
    if right.source is UNIT:
        if (left.operation == "identity" and right.target is not OPEN
                and selected_section(right.target, left.target) is not None):
            # An explicit output endpoint may be the unfinished left half of
            # I_T @ ket @ I_S, provided the complete ket range occurs in T.
            # Await the input without inventing unrelated state amplitudes.
            return Expression(operation, (left, right), OPEN, OPEN)
        raise SpaceError("composition requires matching physical endpoints; different-space bra and ket are not an inner product")
    return Expression(operation, (left, right), OPEN, OPEN)

@lru_cache(maxsize=512)
def _named_binding(original, bound):
    """Keep channel identity distinct from numerical expression/cache identity."""
    if original.source is OPEN:
        occurrence = (bound.source, bound.target)
    else:
        _, src, dst = map_occurrence(original.source, original.target, bound.source, bound.target)
        occurrence = (original.source, original.target, bound.source, bound.target, src, dst)
    return bound.as_placement(original, occurrence)

def place_amplitude(expr, space):
    """Bind one declared collapse amplitude, retaining its location for selectors."""
    bound = place_square(expr, space)
    return expr if bound is expr else _named_binding(expr, bound)
