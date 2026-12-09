"""Adapt the prepared generator and density flows to the native Backend contract."""

from functools import cached_property

from ..numerics.tensor_support import independent_terms, local_terms
from ..dynamics.model import Dynamics
from ..numerics.basis_order import ket_permutation
from ..numerics.execution import execution as select, uniform
from .native_generator import NativeGenerator, solver_options
from .structured_density import DensityFlow, LocalDensityFlow, ProductDensityFlow


class _Prepared:
    def __init__(self, model, exe):
        self.model, self.exe = model, exe
        action = local_terms(model.space, model._coherent_terms, model._collapse_terms)
        if action is None:
            self.axes, self._kernel = (), self.full
        else:
            self.axes, active, H, L = action
            self._kernel = NativeGenerator(Dynamics._from_terms(active, H, L), exe)
        self.components = self._independent()
        # Materialize the chosen numerical representation, not an endpoint.
        for kernel in ([item[1] for item in self.components] or [self._kernel]):
            _ = kernel.core

    def _independent(self):
        parts = independent_terms(self.model.space, self.model._coherent_terms, self.model._collapse_terms)
        kernels = [(axes, NativeGenerator(Dynamics._from_terms(space, H, L), self.exe), ids) for axes, space, H, L, ids in parts]
        try:
            valid = all(kernel.structure.verified_hamiltonian for _, kernel, _ in kernels)
        except ValueError as error:
            if "Hamiltonian must be Hermitian" not in str(error):
                raise
            # Imaginary multiples of the identity can cancel only in the
            # total Hamiltonian. Its usual check still applies in that case.
            valid = False
        return kernels if valid else ()

    @cached_property
    def full(self):
        return NativeGenerator(self.model, self.exe)

    def coherent(self, state, start, duration, *, rtol, atol, max_step):
        exe, space = self.exe, self.model.space
        for axes, kernel, _ in self.components or ((self.axes, self._kernel, ()),):
            structure = kernel.structure
            options = solver_options(exe, start, duration, rtol, atol, max_step,
                                     structure.max_frequency, timed=structure.timed)
            if not axes:
                state = kernel.core.coherent(state, options)
            else:
                first, last, d, rest = ket_permutation(exe, space, axes)
                grouped = exe.runtime.gather(state, first, d, rest)
                state = exe.runtime.gather(kernel.core.coherent(grouped, options), last, state.rows, 1)
        return state

    def once(self, state, start, duration, *, rng, mixed, rtol, atol, max_step):
        # One trajectory uses the declared channel list, never independent
        # stochastic trajectories of entangled factors.
        kernel, exe = (self.full if mixed else self._kernel), self.exe
        waiting = kernel.waiting(duration, mixed=mixed)
        # Prepared waiting uses the frequencies of H and sum(L^dagger L).
        # A phase present only in L is evaluated at the event, not integrated.
        max_frequency = 0 if waiting is not None else kernel.waiting_frequency
        options = solver_options(exe, start, duration, rtol, atol, max_step,
                                 max_frequency, timed=kernel.structure.timed)
        draw = None if rng is None else lambda: uniform(rng)
        if mixed or not self.axes:
            return kernel.core.once(state, options, mixed, draw, waiting)
        first, last, d, rest = ket_permutation(exe, self.model.space, self.axes)
        grouped = exe.runtime.gather(state, first, d, rest)
        result = kernel.core.once(grouped, options, False, draw, waiting)
        return exe.runtime.gather(result, last, state.rows, 1)

    def operator_flow(self, layout, silent):
        if self.components and not layout.restricted:
            return ProductDensityFlow(LocalDensityFlow(layout, kernel, axes,
                tuple(i for i, channel in enumerate(ids) if channel in silent))
                for axes, kernel, ids in self.components)
        if self.axes and not layout.restricted:
            return LocalDensityFlow(layout, self._kernel, self.axes, silent)
        return DensityFlow(self.full, layout, silent)


def prepare(model, *, execution=None):
    return _Prepared(model, execution or select("native"))
