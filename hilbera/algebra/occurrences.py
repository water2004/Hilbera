"""Ordered occurrences of local spaces in a declared sum/product tree."""

from functools import lru_cache

from .linear import SpaceError

from .spaces import SumSpace, TensorSpace, _tensor_nodes, factors


def _product(left, right):
    if left is None or right is None:
        return right if left is None else left
    return left & right


@lru_cache(maxsize=1024)
def _fits(support, space):
    """Whether a contiguous part of the local factor list can occur here."""
    if not support or support == (space,):
        return True
    if isinstance(space, SumSpace):
        return _fits(support, space.left_space) or _fits(support, space.right_space)
    if isinstance(space, TensorSpace):
        return any(_fits(support[:i], space.left) and _fits(support[i:], space.right)
                   for i in range(len(support) + 1))
    return False


def _occurrences(support, space, path=()):
    """One path per local factor. An unused subtree is always one spectator choice."""
    if not support:
        yield ()
    elif support == (space,):
        yield (path,)
    elif isinstance(space, SumSpace):
        for side, branch in enumerate((space.left_space, space.right_space)):
            if _fits(support, branch):
                yield from _occurrences(support, branch, (*path, side))
    elif isinstance(space, TensorSpace):
        for i in range(len(support) + 1):
            left, right = support[:i], support[i:]
            if _fits(left, space.left) and _fits(right, space.right):
                for a in _occurrences(left, space.left, (*path, 0)):
                    for b in _occurrences(right, space.right, (*path, 1)):
                        yield a + b


@lru_cache(maxsize=256)
def _tensor_leaf_paths(space):
    return tuple(path for path, subtree, _ in _tensor_nodes(space) if not isinstance(subtree, TensorSpace))


def _selected_axes(space, paths):
    return tuple(i for i, leaf in enumerate(_tensor_leaf_paths(space))
                 if any(path[:len(leaf)] == leaf for path in paths))


def validate_axes(space, axes):
    if (not isinstance(axes, tuple) or not axes or any(type(i) is not int for i in axes)
            or axes != tuple(sorted(set(axes))) or axes[0] < 0 or axes[-1] >= len(factors(space))):
        raise SpaceError("axes must be a nonempty tuple of increasing tensor axis indices")


def selected_occurrences(local, space, axes):
    """Enumerate only the selected tensor leaves, allowing sectors within each."""
    support = factors(local)
    if axes is None:
        if _fits(support, space):
            yield from _occurrences(support, space)
        return
    validate_axes(space, axes)
    paths, leaves = _tensor_leaf_paths(space), factors(space)

    def select(i, rest):
        if i == len(axes):
            if not rest:
                yield ()
            return
        axis = axes[i]
        for n in range(1, len(rest) - (len(axes) - i - 1) + 1):
            if _fits(rest[:n], leaves[axis]):
                for first in _occurrences(rest[:n], leaves[axis], paths[axis]):
                    for tail in select(i + 1, rest[n:]):
                        yield first + tail

    yield from select(0, support)


def _child_paths(paths, side):
    return tuple(path[1:] for path in paths if path and path[0] == side)


@lru_cache(maxsize=512)
def section_layout(space, paths):
    """Selected sector, ordered coordinates of its local factors, and surviving tree."""
    if not paths:
        return space, (), space
    if paths == ((),):
        return space, (0,), None
    if isinstance(space, SumSpace):
        side = paths[0][0]
        branch = space.right_space if side else space.left_space
        return section_layout(branch, _child_paths(paths, side))
    left, a, x = section_layout(space.left, _child_paths(paths, 0))
    right, b, y = section_layout(space.right, _child_paths(paths, 1))
    return left & right, a + tuple(len(factors(left)) + i for i in b), _product(x, y)


def _signature(ambient, paths):
    _, axes, spectator = section_layout(ambient, paths)
    # A run of adjacent local factors may change arity. An unchanged factor
    # cannot move from one side of that run to the other.
    return (() if spectator is None else factors(spectator),
            frozenset(axis - i for i, axis in enumerate(axes)))


def _same_tensor_sites(space, source, target):
    """A square map can cross sum sectors but cannot transfer between tensor siblings."""
    if not source or not target:
        return not source and not target
    if source == target or source == ((),) or target == ((),):
        return True
    if isinstance(space, TensorSpace):
        return all(_same_tensor_sites(child, _child_paths(source, i), _child_paths(target, i))
                   for i, child in enumerate((space.left, space.right)))
    a, b = source[0][0], target[0][0]
    return a != b or _same_tensor_sites(space.right_space if a else space.left_space,
                                        _child_paths(source, a), _child_paths(target, b))


def occurrence_pairs(source, target, ambient_source, ambient_target, axes=None):
    """Compatible paths for both non-scalar endpoints; no inclusion operators are built."""
    if not _fits(factors(target), ambient_target):
        return
    for src in selected_occurrences(source, ambient_source, axes):
        if source == target and ambient_source == ambient_target:
            yield src, src
            continue
        spectators = _signature(ambient_source, src)
        for dst in _occurrences(factors(target), ambient_target):
            if (spectators == _signature(ambient_target, dst)
                    and (ambient_source != ambient_target or _same_tensor_sites(ambient_source, src, dst))):
                yield src, dst
