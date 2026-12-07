"""Prepare structure once; run the same native solver on CPU and CUDA."""

from functools import cached_property, reduce
from math import inf, tau
from operator import add

from .._core import Generator, Instruction, NoJumpFlow, OperatorAction, OperatorTerm, Options, ScalarOp
from ..algebra.expression import expression_timed, scalar_is_real, scalar_programs
from ..algebra.linear import dag, from_node
from ..algebra.placement import independent_terms, local_terms
from ..algebra.spaces import factors
from ..dynamics.backend import interior_bounds
from ..dynamics.model import Dynamics
from ..numerics.basis_order import ket_permutation
from ..numerics.execution import execution as select, uniform
from ..numerics.fourier import mode_terms, operator_terms, period
from ..numerics.lowering import lowerer, storage_owners
from ..numerics.operator_action import DENSE_DIM, native_actions, sparse_action
from ..numerics.operator_space import OperatorSpace, basis_batches, grouped_density, ungrouped_density
from ..numerics.sparse_coordinates import SPARSE_LIMIT, accumulate, sparse_reader
from ..numerics.tensor_drift import factorized_drift
from .structured_density import closed_unitary_blocks, prepare_structured


def _options(exe, start, duration, rtol, atol, max_step, max_frequency=0, *, timed=False):
    if timed and duration:
        interior_bounds(start, start + duration)
    default_rtol, default_atol = exe.tolerances
    rtol = default_rtol if rtol is None else rtol
    atol = default_atol if atol is None else atol
    if exe.fp32 and rtol < 8 * exe.epsilon:
        raise ValueError("rtol below the fp32 resolution; choose fp64 for this tolerance")
    step = inf if max_step is None else max_step
    if max_frequency:
        step = min(step, (tau / 8) / float(max_frequency))
    return Options(start, duration, rtol, atol, step)


def _lower_terms(model):
    # All coherent terms make a single H. Each dissipator keeps its own L.
    coherent = tuple(term for expr in model.coherent_terms for term in operator_terms(expr, split_above=DENSE_DIM))
    return (coherent, *(operator_terms(expr, split_above=DENSE_DIM) for expr in model.collapse_terms))


class _Kernel:
    def __init__(self, model, exe):
        self.model, self.exe = model, exe
        self.groups = _lower_terms(model)
        self.timed = any(expression_timed(coeff) for group in self.groups for coeff, _ in group)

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

        coefficients = [coeff for group in self.groups for coeff, _ in group]
        conjugates = [dag(from_node(coeff)).expression for coeff in coefficients]
        code, roots = scalar_programs(coefficients + conjugates, resolve=get_scalar)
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
            instructions.append(Instruction(getattr(ScalarOp, name), *arguments, payload))
        forward = iter(roots[:len(coefficients)])
        conjugate = iter(roots[len(coefficients):])
        prepare = native_actions(lower)
        groups = [[OperatorTerm(prepare(expr), next(forward), next(conjugate)) for _, expr in group]
                  for group in self.groups]
        return Generator(exe.runtime, instructions, groups, callbacks, self.verified_hamiltonian, self.static_drift)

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
    def mode_operators(self):
        if any(group is None for group in self.modes):
            return None
        return tuple({w: reduce(add, (z * from_node(term) for z, term in terms)) for w, terms in modes.items()}
                     for modes in self.modes)

    @cached_property
    def sparse_modes(self):
        if self.mode_operators is None or self.model.space.dim > 256:
            return None
        read = sparse_reader(lowerer(self.exe).scalar)
        groups = tuple({w: read(op.expression) for w, op in group.items()}
                       for group in (self.drift_operators, *self.mode_operators))
        return None if any(entries is None for group in groups for entries in group.values()) else groups

    @staticmethod
    def _coordinate_modes(modes, read):
        result = {}
        for frequency, terms in modes.items():
            entries = result[frequency] = {}
            for weight, expr in terms:
                values = read(expr)
                if values is None:
                    return None
                accumulate(entries, values, weight)
                if len(entries) > SPARSE_LIMIT:
                    return None
        return result

    @cached_property
    def drift_operators(self):
        if self.mode_operators is None:
            return None
        h, *channels = self.mode_operators
        drift = {w: -1j * op for w, op in h.items()}
        for channel in channels:
            for w, left in channel.items():
                for v, right in channel.items():
                    dw = w - v
                    loss = -0.5 * (dag(right) @ left)
                    drift[dw] = drift[dw] + loss if dw in drift else loss
        return drift

    @cached_property
    def drift_factors(self):
        if self.timed or self.exe.fp32:
            return ()
        axes = factors(self.model.space)
        if len(axes) < 2:
            return ()
        local = factorized_drift(self.model.space, self.groups, lowerer(self.exe).scalar)
        if not local or not all(NoJumpFlow.fits(axes[i].dim, 1) for i, _ in local):
            return ()
        return tuple((entries, *ket_permutation(self.exe, self.model.space, (i,))) for i, entries in local)

    @cached_property
    def static_drift(self):
        if self.drift_factors:
            actions = [OperatorAction(sparse_action(self.exe, n, n, entries, bound_norm=True), rest, gather, restore)
                       for entries, gather, restore, n, rest in self.drift_factors]
            return reduce(OperatorAction.add, actions)
        dim = self.model.space.dim
        if any(self.modes[0] or ()):
            return None
        if self.drift_operators is None:
            return None
        read = sparse_reader(lowerer(self.exe).scalar)
        constant = {}
        for w, op in self.drift_operators.items():
            values = read(op.expression)
            if values is None or (w and values):
                return None
            if not w:
                constant = values
        return sparse_action(self.exe, dim, dim, constant, bound_norm=True)

    @cached_property
    def waiting_flow(self):
        drift = self.drift_operators
        if drift is None or not NoJumpFlow.fits(self.model.space.dim, len(drift)):
            return None
        lower = lowerer(self.exe)
        modes = [(w, a) for w, op in drift.items()
                 if self.exe.runtime.max_abs(a := lower(op.expression))]
        return NoJumpFlow(self.exe.runtime, [(float(w), a) for w, a in modes], period(w for w, _ in modes))

    @cached_property
    def product_waiting(self):
        local = [(n, [entries.get((i, j), 0j) for j in range(n) for i in range(n)], gather, restore)
                 for entries, gather, restore, n, _ in self.drift_factors]
        return NoJumpFlow(self.exe.runtime, self.model.space.dim, local)

    @cached_property
    def amplitude_scale(self):
        if self._matrix_h:
            return max(self.exe.runtime.max_abs(h) for h in self._matrix_h.values())
        return 0

    def waiting(self, duration, *, mixed=False):
        if not mixed and self.drift_factors:
            return self.product_waiting
        if not NoJumpFlow.fits(self.model.space.dim, 1):
            return None
        if self.exe.backend == "cuda" and any(
            storage_owners(expr) for group in self.groups for _, expr in group
        ):
            return None
        if self.max_frequency:
            if duration * max(self.amplitude_scale, float(self.max_frequency)) < 24:
                return None
        elif self.exe.fp32 and not any(modes and any(modes) for modes in self.modes):
            # FP32 block-exponential roundoff in the survival root can spoil fast phases.
            return None
        return self.waiting_flow

    def _assemble_modes(self, modes):
        lower = lowerer(self.exe)
        return {w: lower.runtime.linear([lower(expr) for _, expr in terms], [z for z, _ in terms])
                for w, terms in modes.items()}

    @cached_property
    def _matrix_h(self):
        return (None if self.model.space.dim > DENSE_DIM or self.modes[0] is None
                else self._assemble_modes(self.modes[0]))

    def _matches_dual(self, a, b):
        r = self.exe.runtime
        defect = a if b is None else r.linear([a, r.transform(b, True, True)], [1, -1])
        return r.max_abs(defect) <= max(1e-12, 16 * self.exe.epsilon) * (1 + r.max_abs(a))

    def _sparse_hermitian(self, modes, partner):
        read = sparse_reader(lowerer(self.exe).scalar)
        by_support = {}
        for frequency, terms in modes.items():
            for scale, term in terms:
                local = local_terms(self.model.space, (term,), ())
                key = None
                if local is not None:
                    key, _, (term,), _ = local
                by_support.setdefault(key, {}).setdefault(frequency, []).append((scale, term))

        def matches(values):
            if values is None:
                return False
            tol = max(1e-12, 16 * self.exe.epsilon)
            for w, a in values.items():
                b = values.get(partner(w), {})
                for (i, j), value in a.items():
                    if abs(value - b.get((j, i), 0).conjugate()) > tol * (1 + abs(value)):
                        return False
                if any(abs(value) > tol * (1 + abs(value)) for (i, j), value in b.items() if (j, i) not in a):
                    return False
            return True

        if all(matches(self._coordinate_modes(part, read)) for part in by_support.values()):
            return True
        # Contributions with different supports can still cancel. Only
        # reject if the *total* bounded sparse operator fails the check.
        combined = self._coordinate_modes(modes, read)
        if combined is None:
            return False
        if not matches(combined):
            raise ValueError("the total Hamiltonian must be Hermitian")
        return True

    @cached_property
    def verified_hamiltonian(self):
        if self._matrix_h is not None:
            if not all(self._matches_dual(a, self._matrix_h.get(-w)) for w, a in self._matrix_h.items()):
                raise ValueError("the total Hamiltonian must be Hermitian")
            return True
        if self.modes[0] is not None:
            return self._sparse_hermitian(self.modes[0], lambda w: -w)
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
        if self.model.space.dim > DENSE_DIM:
            return self._sparse_hermitian(groups, lambda key: key)
        return all(self._matches_dual(a, a) for a in self._assemble_modes(groups).values())


class _DensityFlow:
    def __init__(self, kernel, layout, silent):
        self.kernel, self.layout, self.silent = kernel, layout, silent
        # Small static full layouts already have a native constant-generator path.
        timed_modes = any(modes and any(modes) for modes in kernel.modes)
        structured = (layout.blocks or timed_modes or layout.dim > 64) and kernel.verified_hamiltonian
        self.linear = prepare_structured(kernel, layout, silent) if structured else None
        # Only a completed coefficient pass has checked the entire layout,
        # not just the unitary sectors occupied by this input.
        self.closed = closed_unitary_blocks(kernel, layout) if self.linear is not None else None
        if self.linear is None:
            _ = kernel.core

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        kernel = self.kernel
        options = _options(kernel.exe, start, duration, rtol, atol, max_step, kernel.max_frequency, timed=kernel.timed)
        if self.closed is not None and (result := self.closed.apply(coords, options)) is not None:
            return result
        if self.linear is not None:
            return self.linear.apply(coords, options)
        if self.layout.blocks:
            return kernel.core.density_projected(coords, options, self.layout._positions, self.silent)
        return kernel.core.density(coords, options, self.silent)

    def matrix(self, start, duration, **options):
        if hasattr(self.linear, "matrix"):
            materialized = self.linear.matrix(_options(self.kernel.exe, start, duration,
                                                       timed=self.kernel.timed, **options))
            if materialized is not None:
                return materialized
        return _materialize(self, self.kernel.exe, self.layout, start, duration, options)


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
        return _materialize(self, self.exe, self.layout, start, duration, options)


class _ProductDensityFlow:
    def __init__(self, flows):
        self.flows = tuple(flows)

    def apply(self, coords, start, duration, **options):
        for flow in self.flows:
            coords = flow.apply(coords, start, duration, **options)
        return coords

    def matrix(self, start, duration, **options):
        first = self.flows[0]
        return _materialize(self, first.exe, first.layout, start, duration, options)


def _materialize(flow, exe, layout, start, duration, options):
    batch = basis_batches(exe, layout.dim, layout.space.dim**2)
    return exe.runtime.join_columns(layout.dim, [flow.apply(eye, start, duration, **options) for eye in batch])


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

    def coherent(self, state, start, duration, *, rtol, atol, max_step):
        exe, space = self.exe, self.model.space
        for axes, kernel, _ in self.components or ((self.axes, self._kernel, ()),):
            options = _options(exe, start, duration, rtol, atol, max_step, kernel.max_frequency, timed=kernel.timed)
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
        max_frequency = 0 if waiting is not None else kernel.max_frequency
        options = _options(exe, start, duration, rtol, atol, max_step, max_frequency, timed=kernel.timed)
        draw = None if rng is None else lambda: uniform(rng)
        if mixed or not self.axes:
            return kernel.core.once(state, options, mixed, draw, waiting)
        first, last, d, rest = ket_permutation(exe, self.model.space, self.axes)
        grouped = exe.runtime.gather(state, first, d, rest)
        result = kernel.core.once(grouped, options, False, draw, waiting)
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
