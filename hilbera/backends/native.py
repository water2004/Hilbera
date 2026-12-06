"""Prepare structure once; run the same native solver on CPU and CUDA."""

from functools import cached_property, lru_cache
from math import inf, tau

from .._core import Generator, Instruction, Options, Term
from ..algebra.expression import expression_timed, scalar_is_real, scalar_programs
from ..algebra.linear import from_node
from ..algebra.placement import independent_terms, local_terms
from ..algebra.spaces import factors
from ..dynamics.model import Dynamics
from ..numerics.execution import execution as select, uniform
from ..numerics.fourier import mode_terms, operator_terms
from ..numerics.lowering import column_permutation, lowerer, permuted_indices
from ..numerics.operator_space import OperatorSpace, grouped_density, ungrouped_density
from .structured_density import prepare_structured


_OPCODES = dict(zip(("const", "time", "callback", "add", "mul", "div", "neg", "pow", "conj",
                     "exp", "sin", "cos", "sqrt", "log", "abs"), range(15), strict=True))


def _options(exe, start, stop, rtol, atol, max_step, max_frequency=0):
    default_rtol, default_atol = exe.tolerances
    rtol = default_rtol if rtol is None else rtol
    atol = default_atol if atol is None else atol
    if exe.fp32 and rtol < 8 * exe.epsilon:
        raise ValueError("rtol below the fp32 resolution; choose fp64 for this tolerance")
    step = inf if max_step is None else max_step
    if max_frequency:
        step = min(step, (tau / 8) / float(max_frequency))
    return Options(start, stop, rtol, atol, step)


def _lower_terms(model):
    # All coherent terms make a single H. Each dissipator keeps its own L.
    coherent = tuple(term for expr in model.coherent_terms for term in operator_terms(expr))
    return (coherent, *(operator_terms(expr) for expr in model.collapse_terms))


class _Kernel:
    def __init__(self, model, exe):
        self.model, self.exe = model, exe
        self.groups = _lower_terms(model)

    @cached_property
    def core(self):
        exe = self.exe
        lower = lowerer(exe)

        def get_scalar(expr):
            if not expression_timed(expr):
                return lower.scalar(expr)
            # Factor a contraction before it enters the scalar VM; each
            # constant bra-ket coordinate is evaluated only at preparation.
            return sum(lower.scalar(term) * from_node(coeff) for coeff, term in operator_terms(expr)).expression

        code, roots = scalar_programs((coeff for group in self.groups for coeff, _ in group), resolve=get_scalar)
        instructions, callbacks = [], []
        for name, operands, payload in code:
            if name == "callback":
                if exe.backend == "cuda":
                    raise ValueError("CUDA does not evaluate Python time callbacks; use symbolic t")
                arguments = len(callbacks), 0
                callbacks.append(payload)
                payload = 0j
            else:
                arguments = (*operands, 0, 0)[:2]
            instructions.append(Instruction(_OPCODES[name], *arguments, payload))
        roots = iter(roots)
        groups = [[Term(lower(expr), next(roots)) for _, expr in group] for group in self.groups]
        return Generator(exe.runtime, instructions, groups, callbacks, self.verified_hamiltonian)

    @cached_property
    def modes(self):
        lower = lowerer(self.exe)

        def constant_modes(expr):
            return None if expression_timed(expr) else {0: lower.scalar(expr)}

        return tuple(mode_terms(group, resolve=constant_modes) for group in self.groups)

    @cached_property
    def max_frequency(self):
        bands = []
        for i, modes in enumerate(self.modes):
            if modes:
                if i == 0:
                    bands.append(max(map(abs, modes)))
                else:
                    # A common phase on one entire channel cancels in L^dag L and D[L].
                    bands.append(max(modes) - min(modes))
        return max(bands, default=0)

    @cached_property
    def matrix_modes(self):
        if any(group is None for group in self.modes):
            return None
        return (self._matrix_h, *(self._assemble_modes(modes) for modes in self.modes[1:]))

    def _assemble_modes(self, modes):
        lower = lowerer(self.exe)
        return {w: lower.runtime.linear([lower(expr) for _, expr in terms], [z for z, _ in terms])
                for w, terms in modes.items()}

    @cached_property
    def _matrix_h(self):
        return None if self.modes[0] is None else self._assemble_modes(self.modes[0])

    def _matches_dual(self, a, b):
        r = self.exe.runtime
        defect = a if b is None else r.linear([a, r.transform(b, True, True)], [1, -1])
        return r.max_abs(defect) <= max(1e-12, 16 * self.exe.epsilon) * (1 + r.max_abs(a))

    @cached_property
    def verified_hamiltonian(self):
        if self._matrix_h is not None:
            if not all(self._matches_dual(a, self._matrix_h.get(-w)) for w, a in self._matrix_h.items()):
                raise ValueError("the total Hamiltonian must be Hermitian")
            return True
        # A real scalar times a Hermitian operator is Hermitian, including
        # nonperiodic envelopes. Group terms with the same coefficient first.
        lower = lowerer(self.exe)
        groups = {}
        for coefficient, term in self.groups[0]:
            if not expression_timed(coefficient):
                groups.setdefault(None, []).append((lower.scalar(coefficient), term))
            elif scalar_is_real(coefficient):
                groups.setdefault(coefficient, []).append((1, term))
            else:
                return False
        return all(self._matches_dual(a, a) for a in self._assemble_modes(groups).values())


class _DensityFlow:
    def __init__(self, kernel, layout, silent):
        self.kernel, self.layout, self.silent = kernel, layout, silent
        # Small static full layouts already have a native constant-generator path.
        self.linear = (prepare_structured(kernel, layout, silent)
                       if layout.blocks or kernel.max_frequency or layout.dim > 64 else None)
        if self.linear is None:
            _ = kernel.core

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        kernel = self.kernel
        options = _options(kernel.exe, start, start + duration, rtol, atol, max_step, kernel.max_frequency)
        if self.linear is not None:
            return self.linear.apply(coords, options)
        if self.layout.blocks:
            return kernel.core.density_projected(coords, options, self.layout._positions, self.silent)
        return kernel.core.density(coords, options, self.silent)

    def matrix(self, start, duration, **options):
        return self.apply(lowerer(self.kernel.exe).identity(self.layout.dim), start, duration, **options)


class _LocalDensityFlow:
    def __init__(self, layout, kernel, axes, silent):
        self.layout, self.axes, self.exe = layout, axes, kernel.exe
        self.local = _DensityFlow(kernel, OperatorSpace(kernel.model.space), silent)

    def apply(self, coords, start, duration, **options):
        exe, space, axes = self.exe, self.layout.space, self.axes
        grouped = grouped_density(exe, coords, space, axes)
        result = self.local.apply(grouped, start, duration, **options)
        return ungrouped_density(exe, result, space, axes, coords.cols)

    def matrix(self, start, duration, **options):
        return self.apply(lowerer(self.exe).identity(self.layout.dim), start, duration, **options)


class _ProductDensityFlow:
    def __init__(self, flows):
        self.flows = tuple(flows)

    def apply(self, coords, start, duration, **options):
        for flow in self.flows:
            coords = flow.apply(coords, start, duration, **options)
        return coords

    def matrix(self, start, duration, **options):
        first = self.flows[0]
        return self.apply(lowerer(first.exe).identity(first.layout.dim), start, duration, **options)


@lru_cache(maxsize=16)
def _ket_permutation(exe, space, axes, active):
    dims = tuple(s.dim for s in factors(space))
    spectators = tuple(i for i in range(len(dims)) if i not in axes)
    rest = space.dim // active
    basis = permuted_indices(dims, axes + spectators)
    return (*column_permutation(exe, tuple(basis[i * rest + j] for j in range(rest)
                                           for i in range(active)), 1), active, rest)


class _Prepared:
    def __init__(self, model, exe):
        self.model, self.exe = model, exe
        action = local_terms(model.space, model.coherent_terms, model.collapse_terms)
        if action is None:
            self.axes, self._kernel = (), self.full
        else:
            self.axes, active, H, L = action
            self._kernel = _Kernel(Dynamics(active, H, L), exe)
        self.components = self._independent()
        # Materialize the chosen numerical representation, not an endpoint.
        for kernel in ([item[1] for item in self.components] or [self._kernel]):
            _ = kernel.core

    def _independent(self):
        parts = independent_terms(self.model.space, self.model.coherent_terms, self.model.collapse_terms)
        kernels = [(axes, _Kernel(Dynamics(space, H, L), self.exe), ids) for axes, space, H, L, ids in parts]
        try:
            valid = all(kernel.verified_hamiltonian for _, kernel, _ in kernels)
        except ValueError as error:
            if "Hamiltonian must be Hermitian" not in str(error):
                raise
            # Imaginary multiples of the identity can cancel only in the
            # total Hamiltonian. Its usual check still applies in that case.
            valid = False
        return kernels if valid else ()

    @cached_property
    def full(self):
        return _Kernel(self.model, self.exe)

    def coherent(self, state, start, stop, *, rtol, atol, max_step):
        exe, space = self.exe, self.model.space
        for axes, kernel, _ in self.components or ((self.axes, self._kernel, ()),):
            options = _options(exe, start, stop, rtol, atol, max_step, kernel.max_frequency)
            if not axes:
                state = kernel.core.coherent(state, options)
            else:
                first, last, d, rest = _ket_permutation(exe, space, axes, kernel.model.space.dim)
                grouped = exe.runtime.gather(state, first, d, rest)
                state = exe.runtime.gather(kernel.core.coherent(grouped, options), last, state.rows, 1)
        return state

    def once(self, state, start, stop, *, rng, mixed, rtol, atol, max_step):
        # One trajectory uses the declared channel list, never independent
        # stochastic trajectories of entangled factors.
        kernel, exe = (self.full if mixed else self._kernel), self.exe
        options = _options(exe, start, stop, rtol, atol, max_step, kernel.max_frequency)
        draw = None if rng is None else lambda: uniform(rng)
        if mixed or not self.axes:
            return kernel.core.once(state, options, mixed, draw)
        first, last, d, rest = _ket_permutation(exe, self.model.space, self.axes, kernel.model.space.dim)
        grouped = exe.runtime.gather(state, first, d, rest)
        result = kernel.core.once(grouped, options, False, draw)
        return exe.runtime.gather(result, last, state.rows, 1)

    def operator_flow(self, layout, silent):
        if self.components and not layout.blocks:
            return _ProductDensityFlow(_LocalDensityFlow(layout, kernel, axes,
                tuple(i for i, channel in enumerate(ids) if channel in silent))
                for axes, kernel, ids in self.components)
        if self.axes and not layout.blocks:
            return _LocalDensityFlow(layout, self._kernel, self.axes, silent)
        return _DensityFlow(self.full, layout, silent)


def prepare(model, *, execution=None):
    return _Prepared(model, execution or select("native"))
