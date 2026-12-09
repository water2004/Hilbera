"""Complete local endpoint sections selected by physical configurations.

A section contains a local endpoint and the entire family of admissible
spectators. It is a coherent tensor subspace, never a list of alternative
placements or independent quantum channels. No construction-tree path enters
the mathematical selection.
"""

from dataclasses import dataclass
from functools import lru_cache

from .space_base import Space
from .spaces import common_contexts, factors, identities, intersection_space, tensor_product


@dataclass(frozen=True, slots=True)
class Section:
    local: Space
    spectator: Space

    @property
    def space(self):
        return tensor_product(self.local, self.spectator)


@lru_cache(maxsize=512)
def selected_section(local, space):
    """All complete local endpoints, with every compatible spectator at once."""
    spectator = common_contexts(local, space, identities(local))
    return None if spectator is None else Section(local, spectator)


@lru_cache(maxsize=512)
def section_layout(space, section):
    """One coherent support and its numerical local axes, after selection."""
    support = section.space
    leaves = factors(support)
    axes = tuple(leaves.index(factor) for factor in factors(section.local))
    return support, axes, section.spectator


@lru_cache(maxsize=512)
def map_sections(source, target, ambient_source, ambient_target):
    """Match exact active configurations and preserve identical spectators.

    A partially present composite endpoint is an error. Complete unmatched
    spectator contexts are outside this map's support; the ambient extension
    is zero there. Every matching context participates in the same amplitude.
    """
    active = identities(source) | identities(target)
    before = common_contexts(source, ambient_source, active)
    after = common_contexts(target, ambient_target, active)
    if before is None or after is None:
        return None
    spectator = intersection_space(before, after)
    return None if spectator is None else (Section(source, spectator), Section(target, spectator))
