"""Bounded, input-dependent invariant coordinates of a Lindblad generator.

The graph is a conservative boolean relation, not a numerical Liouvillian.
Its closure is a coordinate invariant subspace containing this input, not the
smallest linear invariant space. Physical spaces and reusable maps stay full.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from weakref import ref

from .density_coordinates import DensityCoordinates
from .retention import ByteLRU
from .sparse_coordinates import HOST_COORDINATE_BYTES, HOST_COORDINATE_CAPACITY
from .support import projector_support, support as expression_support


# Share the existing bounded host-coordinate policy. Relations and per-input
# closures have independent byte budgets; no d^2-by-d^2 graph is constructed.
_relations = ByteLRU(16 * 2**20, 32)
_closures = ByteLRU(16 * 2**20, 128)
_WORK_LIMIT = 4 * HOST_COORDINATE_CAPACITY
_UNKNOWN = object()


def _key(model):
    return (model.space, tuple(map(ref, model._coherent_terms)), tuple(map(ref, model._collapse_terms)))


def _owners(model):
    return model._coherent_terms + model._collapse_terms


@dataclass(frozen=True)
class _Relations:
    drift: dict
    channels: tuple[dict, ...]
    entries: int

    @cached_property
    def components(self):
        """Conservative G-components and directed relations for each whole L.

        Every Cartesian pair of drift components is closed under G X + X G†.
        Recycling still connects component pairs in its original direction;
        these components are not independent Lindblad or stochastic systems.
        Only vertices touched by G are grouped. All other basis indices stay
        implicit singleton components, even for very large physical spaces.
        """
        edges = sum(map(len, self.drift.values()))
        if not edges:
            return {}, {}, self.channels
        channel_edges = self.entries - edges
        # At most two vertices per drift edge. Charge union-find parents and
        # sizes, component membership/rows and the original/coarsened channel
        # edges before building dictionaries. Reuse the existing host budget.
        if 8 * edges + 2 * channel_edges > HOST_COORDINATE_CAPACITY:
            return None
        parents, sizes = {}, {}

        def root(vertex):
            if vertex not in parents:
                parents[vertex], sizes[vertex] = vertex, 1
            while parents[vertex] != vertex:
                parents[vertex] = parents[parents[vertex]]
                vertex = parents[vertex]
            return vertex

        for source, targets in self.drift.items():
            for target in targets:
                left, right = root(source), root(target)
                if left != right:
                    if sizes[left] < sizes[right]:
                        left, right = right, left
                    parents[right] = left
                    sizes[left] += sizes.pop(right)
        members = defaultdict(list)
        for vertex in parents:
            component = root(vertex)
            parents[vertex] = component
            members[component].append(vertex)
        members = {component: tuple(sorted(rows)) for component, rows in members.items()}
        channels = []
        for channel in self.channels:
            targets = defaultdict(set)
            for source, rows in channel.items():
                targets[parents.get(source, source)].update(parents.get(row, row) for row in rows)
            channels.append({source: tuple(sorted(rows)) for source, rows in targets.items()})
        return parents, members, tuple(channels)


def generator_relations(model):
    """Read local/configuration expressions before considering joint coordinates.

    ``support`` follows inclusions, tensor identities and local actions. Only
    bounded coordinate sets are expanded. A sum within one L stays one
    relation on both sides of L X L† and in all cross terms of L†L.
    Time coefficients are never sampled, including opaque scalar callbacks.
    """
    key = _key(model)
    known = _relations.get(key)
    if known is not None:
        return None if known is _UNKNOWN else known
    drift, channels, work, entries = defaultdict(set), [], 0, 0

    def abandon():
        _relations.put(key, _UNKNOWN, 1, owners=_owners(model))
        return None

    for term in model._coherent_terms:
        coordinates = expression_support(term)
        if coordinates is None:
            return abandon()
        work += len(coordinates)
        if work > _WORK_LIMIT:
            return abandon()
        for row, col in coordinates:
            if row != col:
                targets = drift[col]
                before = len(targets)
                targets.add(row)
                entries += len(targets) - before
        if entries > HOST_COORDINATE_CAPACITY:
            return abandon()
    for term in model._collapse_terms:
        coordinates = expression_support(term)
        if coordinates is None:
            return abandon()
        # Each original amplitude keeps its own relation. Charge it before
        # allocating row/column sets, so many modest channels cannot exceed
        # the total proof budget before the final retained-size check.
        entries += len(coordinates)
        work += len(coordinates)
        if entries > HOST_COORDINATE_CAPACITY or work > _WORK_LIMIT:
            return abandon()
        outputs, inputs = defaultdict(set), defaultdict(set)
        for row, col in coordinates:
            outputs[col].add(row)
            inputs[row].add(col)
        # L†L connects every pair of inputs sharing a possible output in
        # this one amplitude. This also retains different time-mode pairs.
        for sources in inputs.values():
            work += len(sources)**2
            if work > _WORK_LIMIT:
                return abandon()
            for col in sources:
                targets = drift[col]
                before = len(targets)
                targets.update(sources)
                targets.discard(col)
                entries += len(targets) - before
                if entries > HOST_COORDINATE_CAPACITY:
                    return abandon()
        channels.append({i: tuple(sorted(rows)) for i, rows in outputs.items()})
    result = _Relations({i: tuple(sorted(rows)) for i, rows in drift.items()}, tuple(channels), entries)
    # The lazy drift components and per-channel component relations also
    # belong to this entry; count their retained dictionaries conservatively.
    return _relations.put(key, result, max(1, 3 * entries) * HOST_COORDINATE_BYTES, owners=_owners(model))


def _reachable(relations, initial, dimension, silent):
    grouped = relations.components
    if grouped is None:
        return None
    component_of, members, channels = grouped
    active = tuple(channel for i, channel in enumerate(channels) if i not in silent)
    reached = {(component_of.get(i, i), component_of.get(j, j)) for i, j in initial}
    pending = list(reached)
    full = dimension**2
    retained = sum(len(members.get(i, (i,))) * len(members.get(j, (j,))) for i, j in reached)
    if retained >= full or retained > HOST_COORDINATE_CAPACITY:
        return None
    work = len(initial)
    while pending:
        i, j = pending.pop()
        # Empty channels still cost a lookup. Keep the same work cap as the
        # coordinate reader without storing a graph of all density entries.
        work += len(active)
        if work > _WORK_LIMIT:
            return None
        for channel in active:
            a, b = channel.get(i, ()), channel.get(j, ())
            work += len(a) * len(b)
            if work > _WORK_LIMIT:
                return None
            for k in a:
                for l in b:
                    pair = k, l
                    if pair not in reached:
                        retained += len(members.get(k, (k,))) * len(members.get(l, (l,)))
                        if retained >= full or retained > HOST_COORDINATE_CAPACITY:
                            return None
                        reached.add(pair)
                        pending.append(pair)
    # Count complete component rectangles before enumerating any matrix
    # coordinates. A full result takes the ordinary execution immediately.
    return frozenset((row, col) for i, j in reached
                     for row in members.get(i, (i,)) for col in members.get(j, (j,)))


def effective_coordinates(model, expression=None, silent=(), *, support=None):
    """Choose proved coordinates for one input of an already bound generator.

    Unknown support, costly relations, or an exhausted closure budget yield
    the ordinary full execution. The result can grow for a different input,
    generator, or selected recycling set. It never becomes a map endpoint.
    """
    space = model.space
    if space is None:
        raise ValueError("effective-coordinate analysis needs the actual system space")
    if expression is not None:
        support = expression_support(expression)
        if expression.source.dim == 1 and expression.target == space and expression.source != space:
            support = projector_support(support, space.dim)
    full = DensityCoordinates(space)
    if support is None or len(support) >= full.dim:
        return full
    if not support:
        return DensityCoordinates(space, ())
    silent = tuple(silent)
    key = _key(model), support, silent
    known = _closures.get(key)
    if known is not None:
        return known
    relation = generator_relations(model)
    reached = None if relation is None else _reachable(relation, support, space.dim, silent)
    result = full if reached is None else DensityCoordinates(space, tuple(sorted(i + space.dim * j for i, j in reached)))
    # Charge both the input proof used by the key and the result's coordinates
    # (including its lazily reconstructed pair support) to the retention pool.
    cost = max(1, len(support) + (2 * result.dim if result.restricted else 0)) * HOST_COORDINATE_BYTES
    return _closures.put(key, result, cost, owners=_owners(model))


def invariant_coordinates(model, coordinates, silent):
    """Prove a selection before asking the existing projected action to use it."""
    return (not coordinates.restricted or
            effective_coordinates(model, silent=silent, support=coordinates.support).support == coordinates.support)


def amplitude_support(model, initial):
    """A conservative Hilbert closure for a coherent or sampled endpoint.

    For sampling all original jumps remain possible. This is support metadata,
    never a factorization into independently sampled stochastic processes.
    """
    if initial is None or len(initial) >= model.space.dim:
        return None
    key = "amplitude", _key(model), initial
    known = _closures.get(key)
    if known is not None:
        return None if known is _UNKNOWN else known

    def remember(result):
        cost = max(1, len(initial) + (len(result) if result is not None else 0)) * HOST_COORDINATE_BYTES
        _closures.put(key, _UNKNOWN if result is None else result, cost, owners=_owners(model))
        return result

    relation = generator_relations(model)
    if relation is None:
        return remember(None)
    return remember(amplitude_closure(model.space.dim, initial, (relation.drift, *relation.channels)))


def amplitude_closure(dimension, initial, relations):
    """One bounded Hilbert reachability engine for joint and local factors.

    Relations describe already proved fixed linear actions. A tensor plan
    supplies the complete local drift and every product component of each
    original jump. Their union is only a safe coordinate bound; it never
    changes the physical channel grouping used by the trajectory sampler.
    """
    if initial is None or len(initial) >= dimension:
        return None
    reached = {i for i, _ in initial}
    pending, work = list(reached), 0
    while pending:
        i = pending.pop()
        destinations = set()
        for relation in relations:
            destinations.update(relation.get(i, ()))
        work += len(destinations) + len(relations)
        if work > _WORK_LIMIT:
            return None
        new = destinations - reached
        reached.update(new)
        if len(reached) >= dimension:
            return None
        pending.extend(new)
    return frozenset((i, 0) for i in reached)


def hermitian_support(coordinates):
    """Include normalization's transpose partners, with bounded proof reuse.

    A validated buffer need only be Hermitian within tolerance. In particular,
    a zero-duration state call or a mixed measurement does not symmetrize it.
    Its normalized flag therefore cannot certify symmetric exact support.
    """
    if coordinates is None:
        return None
    key = "hermitian", coordinates
    known = _closures.get(key)
    if known is not None:
        return None if known is _UNKNOWN else known
    symmetric = coordinates | frozenset((j, i) for i, j in coordinates)
    result = symmetric if len(symmetric) <= HOST_COORDINATE_CAPACITY else None
    if result == coordinates:
        result = coordinates
    cost = max(1, len(coordinates) + (len(result) if result is not None else 0)) * HOST_COORDINATE_BYTES
    _closures.put(key, _UNKNOWN if result is None else result, cost)
    return result
