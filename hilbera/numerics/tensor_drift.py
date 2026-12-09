"""Python inspection views of native exact no-jump drift certificates."""
from .. import _core


def factorized_drift(space, groups, scalar):
    result = _core.factorized_drift(space._native,
        tuple(tuple((coefficient._native, action._native) for coefficient, action in group)
              for group in groups))
    return None if result is None else tuple((tuple(axes), entries) for axes, entries in result)


def factorized_modes(space, values, coherent=()):
    result = _core.factorized_modes(space._native, values, tuple(e._native for e in coherent))
    return None if result is None else tuple((tuple(axes), modes) for axes, modes in result)
