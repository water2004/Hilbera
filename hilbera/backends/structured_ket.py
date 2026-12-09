"""Language adapter to the shared native joint product trajectory loop."""

from ..algebra.expression import wrap_expression
from ..algebra.linear import from_node
from ..numerics.factor_states import _evolve


def try_factor_trajectory(state, prepared, segments, options, rng=None, *, observe=None):
    generator = prepared.generator
    native = _evolve(state._expression, True, False, generator.model, generator.exe,
                     segments, options, sampled=True, rng=rng, observe=observe)
    return None if native is None else from_node(wrap_expression(native))
