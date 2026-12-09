"""Language views of the native Lindblad analysis.

Native models own the groups, scalar modes, exact loss proofs and coordinate
assembly. These adapters expose them to optional Python solver integrations.
"""
from functools import cached_property

from .. import _core
from ..algebra.expression import wrap_expression
from ..algebra.linear import from_node



class LindbladStructure:
    def __init__(self, model, lower, *, _native=None):
        self.space, self.lower = model.space, lower
        self._native = _native if _native is not None else _core.LindbladAnalysis(
            model.space._native, tuple(e._native for e in model._coherent_terms),
            tuple(e._native for e in model._collapse_terms))

    def _scalar(self, native):
        return self.lower.scalar(wrap_expression(native))

    @cached_property
    def groups(self):
        return tuple(tuple((wrap_expression(c), wrap_expression(e)) for c, e in group)
                     for group in self._native.groups)

    @property
    def diagnostics(self):
        return self._native.diagnostics

    @property
    def timed(self):
        return self._native.timed

    @cached_property
    def modes(self):
        modes = self._native.modes(self._scalar)
        if modes is None:
            return (None,) * len(self.groups)
        return tuple({w: tuple((z, wrap_expression(e)) for z, e in terms)
                      for w, terms in group.items()} for group in modes)

    @cached_property
    def max_frequency(self):
        return self._native.max_frequency(self._scalar)

    @cached_property
    def drift_operators(self):
        terms = self._native.drift_operators(self._scalar)
        return None if terms is None else {w: from_node(wrap_expression(e)) for w, e in terms.items()}

    @cached_property
    def exact_drift_modes(self):
        return self._native.exact_drift_modes()

    def sparse_modes(self):
        return self._native.sparse_modes(self._scalar)

    def constant_sparse_drift(self):
        return self._native.constant_sparse_drift(self._scalar)

    @cached_property
    def verified_hamiltonian(self):
        return self._native.verified_hamiltonian(self.lower.exe.epsilon, self._scalar)


def density_generator_modes(groups, layout, silent):
    return _core.density_generator_modes(groups, layout.space.dim, layout.positions, tuple(silent))


def triangular_jordan_edge(entries):
    return _core.triangular_jordan_edge(entries)


def feed_forward_support(base, harmonics):
    result = _core.feed_forward_support(base, tuple(harmonics))
    return None if result is None else tuple(map(set, result))
