"""Physical space protocol and the scalar tensor unit.

The unit is the complex scalar field, not a declared one-dimensional physical
system. Composite construction is lazy here so expression endpoints can use
UNIT without importing linear algebra or numerical code.
"""

from abc import ABC, abstractmethod


class Space(ABC):
    __slots__ = ()

    @property
    @abstractmethod
    def dim(self):
        raise NotImplementedError

    def inclusion(self, subspace):
        """Canonical inclusion of an explicitly identified configuration subspace."""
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

    @property
    def dim(self):
        return 1

    def __hash__(self):
        return hash(1)

    def __repr__(self):
        return "UNIT"

    def __reduce__(self):
        return _unit, ()


def _unit():
    return UNIT


UNIT = _UnitSpace()
