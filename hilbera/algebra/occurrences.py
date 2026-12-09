"""Language views of complete native local endpoint sections."""

from .. import _core
from .spaces import wrap_space


class Section:
    __slots__ = ("_native",)

    def __init__(self, local, spectator):
        self._native = _core.NativeSection(local._native, spectator._native)

    @property
    def local(self):
        return wrap_space(self._native.local)

    @property
    def spectator(self):
        return wrap_space(self._native.spectator)

    @property
    def space(self):
        return wrap_space(self._native.space)

    def __hash__(self):
        return hash(self._native)

    def __eq__(self, other):
        return isinstance(other, Section) and self._native == other._native


def _section(native):
    if native is None:
        return None
    value = object.__new__(Section)
    value._native = native
    return value


def selected_section(local, space):
    return _section(_core.selected_section(local._native, space._native))


def section_layout(space, section):
    support, axes, spectator = _core.section_layout(space._native, section._native)
    return wrap_space(support), axes, wrap_space(spectator)


def map_sections(source, target, ambient_source, ambient_target):
    sections = _core.map_sections(source._native, target._native, ambient_source._native, ambient_target._native)
    return None if sections is None else tuple(_section(section) for section in sections)
