"""Lower a placed Lindblad generator to the shared native execution objects."""

from functools import cached_property, reduce
from math import inf, prod, tau

from .._core import Generator, Instruction, NoJumpFlow, OperatorAction, OperatorTerm, Options, ScalarOp
from ..algebra.expression import expression_timed, scalar_programs
from ..algebra.linear import dag, from_node
from ..algebra.spaces import factors
from ..dynamics.backend import interior_bounds
from ..numerics.basis_order import ket_permutation
from ..numerics.fourier import operator_terms, period
from ..numerics.lindblad_structure import LindbladStructure
from ..numerics.lowering import lowerer, storage_owners
from ..numerics.operator_action import native_actions, sparse_action
from ..numerics.sparse_coordinates import sparse_reader
from ..numerics.tensor_drift import factorized_drift


def solver_options(exe, start, duration, rtol, atol, max_step, max_frequency=0, *, timed=False):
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


class NativeGenerator:
    def __init__(self, model, exe):
        self.model, self.exe = model, exe
        self.structure = LindbladStructure(model, lowerer(exe))

    @cached_property
    def core(self):
        exe = self.exe
        structure = self.structure
        lower = structure.lower

        def get_scalar(expr):
            if not expression_timed(expr):
                return lower.scalar(expr)
            # Factor a contraction before it enters the scalar VM; each
            # constant bra-ket coordinate is evaluated only at preparation.
            return sum(lower.scalar(term) * from_node(coeff) for coeff, term in operator_terms(expr))._expression

        coefficients = [coeff for group in structure.groups for coeff, _ in group]
        conjugates = [dag(from_node(coeff))._expression for coeff in coefficients]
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
                  for group in structure.groups]
        return Generator(exe.runtime, instructions, groups, callbacks, structure.verified_hamiltonian, self.static_drift)

    @cached_property
    def drift_factors(self):
        if self.structure.timed or self.exe.fp32:
            return ()
        axes = factors(self.model.space)
        if len(axes) < 2:
            return ()
        local = factorized_drift(self.model.space, self.structure.groups, self.structure.lower.scalar)
        if not local or not all(NoJumpFlow.fits(prod(axes[i].dim for i in group), 1) for group, _ in local):
            return ()
        return tuple((entries, *ket_permutation(self.exe, self.model.space, group)) for group, entries in local)

    @cached_property
    def static_drift(self):
        if self.drift_factors:
            actions = [OperatorAction(sparse_action(self.exe, n, n, entries, drift=True), rest, gather, restore)
                       for entries, gather, restore, n, rest in self.drift_factors]
            return reduce(OperatorAction.add, actions)
        dim = self.model.space.dim
        constant = self.structure.constant_sparse_drift()
        return None if constant is None else sparse_action(self.exe, dim, dim, constant, drift=True)

    @cached_property
    def waiting_flow(self):
        drift = self.structure.drift_operators
        if drift is None or not NoJumpFlow.fits(self.model.space.dim, len(drift)):
            return None
        lower = self.structure.lower
        modes = [(w, a) for w, op in drift.items()
                 if self.exe.runtime.max_abs(a := lower(op._expression))]
        return NoJumpFlow(self.exe.runtime, [(float(w), a) for w, a in modes], period(w for w, _ in modes))

    @cached_property
    def product_waiting(self):
        local = [(n, [entries.get((i, j), 0j) for j in range(n) for i in range(n)], gather, restore)
                 for entries, gather, restore, n, _ in self.drift_factors]
        return NoJumpFlow(self.exe.runtime, self.model.space.dim, local)

    @cached_property
    def waiting_frequency(self):
        """Bound the band of the drift even when a dense wait is uneconomical."""
        if self.static_drift is not None:
            return 0
        bound = self.structure.max_frequency
        if not bound or self.structure.drift_operators is None:
            return bound
        # Exact sparse cancellation may remove the fastest cross terms of a
        # channel. An unknown representation retains its full symbolic band.
        modes = self.structure.drift_operators
        read = sparse_reader(self.structure.lower.scalar)
        for w in sorted(modes, key=abs, reverse=True):
            if not w:
                break
            values = read(modes[w]._expression)
            if values is None or values:
                return abs(w)
        return 0

    def waiting(self, duration, *, mixed=False):
        # The core already applies these rates directly to ket columns or
        # to both indices of a mixed state, including survival probes.
        if self.static_drift is not None and self.static_drift.diagonal:
            return None
        if self.drift_factors:
            return self.product_waiting
        if "waiting_flow" in self.__dict__:
            return self.waiting_flow
        if not NoJumpFlow.fits(self.model.space.dim, 1):
            return None
        # Block analysis can inspect bounded prepared coordinates on the host.
        # Do not select it for already device-resident symbolic leaves.
        if self.exe.backend == "cuda" and any(
            storage_owners(expr) for group in self.structure.groups for _, expr in group
        ):
            return None
        modes = self.structure.modes
        if any(group is None for group in modes):
            return None
        if self.structure.timed:
            # A dense drift requires one square product per pair of modes in
            # each channel. Compare with the six RHS evaluations per accepted
            # RK step and the phase-limited step count before paying for it.
            dim = self.model.space.dim
            rhs_terms = len(modes[0]) + 2 * sum(len(group) for group in modes[1:])
            products = sum(len(group)**2 for group in modes[1:])
            steps = max(1, duration * float(self.structure.max_frequency) / (tau / 8))
            columns = dim if mixed else 1
            if 6 * steps * columns * max(rhs_terms, 1) < dim * products:
                return None
        elif self.exe.fp32:
            # FP32 block-exponential roundoff in the survival root can spoil fast phases.
            return None
        return self.waiting_flow
