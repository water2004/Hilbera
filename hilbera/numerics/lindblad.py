"""Shared numerical analysis of a bound Hamiltonian and its collapse channels."""

from functools import cached_property

from scipy.sparse import csr_array

from .coordinates import Lowerer, sparse_max_abs
from .fourier import accumulate, operator_modes


def require_hermitian(matrix, adjoint=None):
    adjoint = matrix.conj().T if adjoint is None else adjoint
    if sparse_max_abs(matrix - adjoint) > 1e-12 * (1 + max(sparse_max_abs(matrix), sparse_max_abs(adjoint))):
        raise ValueError("the total Hamiltonian must be Hermitian")


class LindbladOperators:
    """Cache static coordinates and keep timed and Fourier channels in their original order."""

    def __init__(self, model):
        self.model = model
        self.lower = Lowerer()
        self.shape = (model.space.dim, model.space.dim)
        self.zero = csr_array(self.shape, dtype=complex)
        self.timed_h = tuple(expr for expr in model.coherent_terms if self.lower.timed(expr))
        self.static_h = sum((self.lower(expr) for expr in model.coherent_terms if not self.lower.timed(expr)), self.zero)
        if not self.timed_h:
            require_hermitian(self.static_h)
        self.static_collapse = tuple(None if self.lower.timed(expr) else self.lower(expr)
                                     for expr in model.collapse_terms)
        self.timed = bool(self.timed_h) or any(c is None for c in self.static_collapse)

    def hamiltonian(self, time):
        if not self.timed_h:
            return self.static_h
        return self.static_h + self.hamiltonian_increment(time)

    def hamiltonian_increment(self, time):
        extra = sum((self.lower(expr, time) for expr in self.timed_h), self.zero)
        require_hermitian(self.static_h + extra)
        return extra

    def collapse(self, index, time):
        static = self.static_collapse[index]
        return self.lower(self.model.collapse_terms[index], time) if static is None else static

    @cached_property
    def static_loss(self):
        return sum((c.conj().T @ c for c in self.static_collapse if c is not None), self.zero)

    def at(self, time):
        channels = tuple(self.collapse(i, time) for i in range(len(self.static_collapse)))
        extra_loss = (c.conj().T @ c for c, static in zip(channels, self.static_collapse, strict=True) if static is None)
        return self.hamiltonian(time), channels, sum(extra_loss, self.static_loss)

    @cached_property
    def modes(self):
        h = {0: self.static_h}
        for term in self.timed_h:
            modes = operator_modes(term, self.lower)
            if modes is None:
                return None
            for frequency, value in modes.items():
                accumulate(h, frequency, value)

        channels = []
        for term, static in zip(self.model.collapse_terms, self.static_collapse, strict=True):
            modes = operator_modes(term, self.lower) if static is None else {0: static}
            if modes is None:
                return None
            channels.append(modes)
        for frequency, value in h.items():
            require_hermitian(value, h.get(-frequency, self.zero).conj().T)
        return h, tuple(channels)
