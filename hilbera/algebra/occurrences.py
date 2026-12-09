"""Identity-selected local factors and explicitly distinguished sum sectors.

Tensor membership is determined by physical identity, not by a subsequence of
ordered axes. Private paths record only the selected canonical sum inclusions;
the numerical layer derives its axes after the physical selection is known.
"""

from functools import lru_cache

from .space_base import Space, UNIT
from .spaces import SumSpace, TensorSpace, _tensor_nodes, factors, identities, space_order, tensor_product


def _product(left, right):
    return tensor_product(left, right)


def _partition(support, space):
    """Independent tensor children have disjoint identity sets: routing is unique."""
    left_ids, right_ids = identities(space._left), identities(space._right)
    left, right = [], []
    for factor in support:
        own = identities(factor)
        if own and own.issubset(left_ids):
            left.append(factor)
        elif own and own.issubset(right_ids):
            right.append(factor)
        else:
            return None
    return tuple(left), tuple(right)


def _sum_selection(support, space):
    if len(support) != 1 or not isinstance(space, SumSpace):
        return None
    local, = support
    if isinstance(local, SumSpace) and set(local.parts).issubset(space.parts):
        return local
    return None


@lru_cache(maxsize=1024)
def _fits(support, space):
    if not support or support == (space,) or _sum_selection(support, space) is not None:
        return True
    if isinstance(space, SumSpace):
        return _fits(support, space._left) or _fits(support, space._right)
    if isinstance(space, TensorSpace):
        parts = _partition(support, space)
        return parts is not None and _fits(parts[0], space._left) and _fits(parts[1], space._right)
    return False


def _occurrences(support, space, path=()):
    if not support:
        yield ()
    elif support == (space,):
        yield (path,)
    elif (selected := _sum_selection(support, space)) is not None:
        # A sub-sum need not be contiguous in default coordinates. Keep its
        # identity here; inclusion constructs the numerical row selection.
        yield ((*path, selected),)
    elif isinstance(space, SumSpace):
        for side, branch in enumerate((space._left, space._right)):
            if _fits(support, branch):
                yield from _occurrences(support, branch, (*path, side))
    elif isinstance(space, TensorSpace):
        parts = _partition(support, space)
        if parts is not None:
            left, right = parts
            if _fits(left, space._left) and _fits(right, space._right):
                for a in _occurrences(left, space._left, (*path, 0)):
                    for b in _occurrences(right, space._right, (*path, 1)):
                        # Local canonical factors can change their relative
                        # order after selecting a sector. Order by identity.
                        paths = a + b
                        yield tuple(path for _, path in sorted(
                            zip(left + right, paths, strict=True), key=lambda pair: space_order(pair[0])))


@lru_cache(maxsize=256)
def _tensor_leaf_paths(space):
    if space is UNIT:
        return ()
    return tuple(path for path, subtree, _ in _tensor_nodes(space) if not isinstance(subtree, TensorSpace))


def _selected_axes(space, paths):
    return tuple(i for i, leaf in enumerate(_tensor_leaf_paths(space))
                 if any(path[:len(leaf)] == leaf for path in paths))


def selected_occurrences(local, space):
    support = factors(local)
    if _fits(support, space):
        yield from _occurrences(support, space)


def _child_paths(paths, side):
    return tuple(path[1:] for path in paths if path and path[0] == side)


@lru_cache(maxsize=512)
def section_layout(space, paths):
    """Selected physical sector, its local axes, and its surviving spectators."""
    if not paths:
        return space, (), space
    if paths == ((),):
        return space, tuple(range(len(factors(space)))), UNIT
    if isinstance(space, SumSpace):
        side = paths[0][0]
        if isinstance(side, Space):
            return side, (0,), UNIT
        branch = space._right if side else space._left
        return section_layout(branch, _child_paths(paths, side))
    left, a, x = section_layout(space._left, _child_paths(paths, 0))
    right, b, y = section_layout(space._right, _child_paths(paths, 1))
    selected = tensor_product(left, right)
    active = tuple(factors(left)[i] for i in a) + tuple(factors(right)[i] for i in b)
    axes = tuple(factors(selected).index(factor) for factor in sorted(active, key=space_order))
    return selected, axes, tensor_product(x, y)


def occurrence_pairs(source, target, ambient_source, ambient_target):
    """The source and destination must preserve exactly the same spectators."""
    for src in selected_occurrences(source, ambient_source):
        _, _, spectator = section_layout(ambient_source, src)
        if source == target and ambient_source == ambient_target:
            yield src, src
            continue
        for dst in selected_occurrences(target, ambient_target):
            if section_layout(ambient_target, dst)[2] == spectator:
                yield src, dst
