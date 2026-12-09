"""Native exact coefficient domain for mathematical proofs.

The objects own arbitrary precision integers in the core. Python only adapts
ordinary numbers and exposes the existing internal inspection protocol.
"""
from .. import _core

RationalComplex = _core.ExactComplex


class _ExactArithmetic:
    def __call__(self, value):
        return _core.exact_number(value)

    def constant(self, expression):
        return _core.exact_constant(expression._native)


exact = _ExactArithmetic()
