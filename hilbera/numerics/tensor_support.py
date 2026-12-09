"""Language views of native tensor-support certificates."""
from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.spaces import wrap_space


def _tensor_action(expr):
    axes, local = _core.tensor_action(expr._native)
    return tuple(axes), wrap_expression(local)


def local_terms(space, coherent_terms, collapse_terms):
    result = _core.local_terms(space._native, tuple(e._native for e in coherent_terms),
                              tuple(e._native for e in collapse_terms))
    if result is None:
        return None
    axes, local, coherent, channels = result
    return (tuple(axes), wrap_space(local), tuple(map(wrap_expression, coherent)),
            tuple(map(wrap_expression, channels)))


def support_components(supports):
    return tuple(map(tuple, _core.support_components(tuple(tuple(s) for s in supports))))


def independent_terms(space, coherent, collapse):
    result = _core.independent_terms(space._native, tuple(e._native for e in coherent),
                                    tuple(e._native for e in collapse))
    return tuple((tuple(axes), wrap_space(local), tuple(map(wrap_expression, h)),
                  tuple(map(wrap_expression, l)), tuple(ids)) for axes, local, h, l, ids in result)
