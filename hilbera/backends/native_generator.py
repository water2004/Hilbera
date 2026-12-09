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
from ..numerics.sparse_coordinates import number_bytes, sparse_reader
from ..numerics.tensor_drift import factorized_drift, factorized_modes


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


def scalar_code(coefficients, exe, lower):
    """Compile native scalar instructions once for ordinary and product actions."""
    def get_scalar(expr):
        if not expression_timed(expr):
            return lower.scalar(expr)
        return sum(lower.scalar(term) * from_node(coeff) for coeff, term in operator_terms(expr))._expression

    code, roots = scalar_programs(coefficients, resolve=get_scalar)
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
    return instructions, roots, callbacks


class NativeGenerator:
    def __init__(self, model, exe, *, positions=None, operators=None):
        self.model, self.exe = model, exe
        self.structure = LindbladStructure(model, lowerer(exe))
        # These are numerical coordinates of the original physical model.
        # They never become a smaller mathematical endpoint or channel list.
        self.positions, self._operators = positions, operators

    def restricted(self, positions):
        """Prepare one invariant Hilbert selection without changing its model.

        The caller supplies the whole-interval reachability closure. Check
        each fixed amplitude as well: every original L must send this K into
        K. Thus its restricted loss is exactly P L†L P, including channels
        which leave the input's *initial* or no-jump-only support.
        """
        if not positions or len(positions) >= self.model.space.dim:
            return None
        verified = self.structure.verified_hamiltonian
        index = {position: i for i, position in enumerate(positions)}
        read = sparse_reader(self.structure.lower.scalar)
        operators = {}
        for group_index, group in enumerate(self.structure.groups):
            for _, expression in group:
                if expression in operators:
                    continue
                entries = read(expression)
                if entries is None:
                    return None
                if not verified and group_index == 0 and any(
                    value and (row not in index or col not in index) for (row, col), value in entries.items()
                ):
                    # Without an all-time Hermitian proof, the reduced check
                    # is equivalent to the ambient check only if H is zero
                    # outside K. Never conceal an unchecked spectator block.
                    return None
                selected = {}
                for (row, col), value in entries.items():
                    if col in index:
                        if row not in index and value:
                            return None
                        if row in index:
                            selected[index[row], index[col]] = value
                operators[expression] = sparse_action(self.exe, len(positions), len(positions), selected)
        result = NativeGenerator(self.model, self.exe, positions=positions, operators=operators)
        # Reuse the mathematical proof and scalar decomposition, not a second
        # support analysis over invented subspace identities.
        result.structure = self.structure
        return result

    @cached_property
    def core(self):
        exe = self.exe
        structure = self.structure
        lower = structure.lower

        coefficients = [coeff for group in structure.groups for coeff, _ in group]
        conjugates = [dag(from_node(coeff))._expression for coeff in coefficients]
        instructions, roots, callbacks = scalar_code(coefficients + conjugates, exe, lower)
        forward = iter(roots[:len(coefficients)])
        conjugate = iter(roots[len(coefficients):])
        prepare = native_actions(lower) if self._operators is None else self._operators.__getitem__
        groups = [[OperatorTerm(prepare(expr), next(forward), next(conjugate)) for _, expr in group]
                  for group in structure.groups]
        return Generator(exe.runtime, instructions, groups, callbacks, structure.verified_hamiltonian, self.static_drift)

    @cached_property
    def factor_modes(self):
        if self.positions is not None or self.exe.fp32:
            return ()
        axes = factors(self.model.space)
        if len(axes) < 2:
            return ()
        local = None
        if not self.structure.timed:
            constant = factorized_drift(self.model.space, self.structure.groups, self.structure.lower.scalar)
            if constant:
                local = tuple((group, {0: entries}) for group, entries in constant)
        if not local:
            local = factorized_modes(self.model.space, self.structure.drift_operators,
                                     self.structure.lower.scalar, self.model._coherent_terms)
        if not local or not all(NoJumpFlow.fits(prod(axes[i].dim for i in group), len(modes))
                                for group, modes in local):
            return ()
        return local

    @cached_property
    def drift_factors(self):
        return tuple((modes, *ket_permutation(self.exe, self.model.space, group))
                     for group, modes in self.factor_modes)

    @cached_property
    def static_drift(self):
        if self.drift_factors and all(not any(modes) for modes, *_ in self.drift_factors):
            actions = [OperatorAction(sparse_action(self.exe, n, n, modes.get(0, {}), drift=True), rest, gather, restore)
                       for modes, gather, restore, n, rest in self.drift_factors]
            return reduce(OperatorAction.add, actions)
        dim = self.model.space.dim
        constant = self.structure.constant_sparse_drift()
        if constant is not None and self.positions is not None:
            index = {position: i for i, position in enumerate(self.positions)}
            constant = {(index[i], index[j]): value for (i, j), value in constant.items()
                        if i in index and j in index}
            dim = len(index)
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
    def local_waiting(self):
        runtime = self.exe.runtime
        local = []
        for modes, gather, restore, n, _ in self.drift_factors:
            arrays = [(float(w), runtime.upload(n, n, number_bytes(entries.get((i, j), 0j)
                       for j in range(n) for i in range(n)))) for w, entries in modes.items()]
            local.append((NoJumpFlow(runtime, arrays, period(modes)), gather, restore))
        return tuple(local)

    @cached_property
    def product_waiting(self):
        return NoJumpFlow(self.exe.runtime, self.model.space.dim, self.local_waiting)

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
        if self.positions is not None:
            # The existing Generator already applies the compact constant
            # drift, or integrates its original scalar program when timed.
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
