"""Python protocol for native physical spaces and the scalar tensor unit."""

from abc import ABC, abstractmethod
from .. import _core


class Space(ABC):
    __slots__ = ("__weakref__",)

    @property
    @abstractmethod
    def dim(self):
        raise NotImplementedError

    def inclusion(self, subspace):
        from .spaces import inclusion
        return inclusion(self, subspace)

    def __and__(self, other):
        if not isinstance(other, Space):
            return NotImplemented
        from .spaces import tensor_product
        return tensor_product(self, other)

    def __or__(self, other):
        if not isinstance(other, Space):
            return NotImplemented
        from .spaces import SumSpace
        return SumSpace(self, other)


class _UnitSpace(Space):
    __slots__ = ()
    _native = _core.MathSpace.unit()

    @property
    def dim(self):
        return 1

    def __hash__(self):
        return hash(self._native)

    def __repr__(self):
        return "UNIT"

    def __reduce__(self):
        return _unit, ()


def _unit():
    return UNIT


UNIT = _UnitSpace()
