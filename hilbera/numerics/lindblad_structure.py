"""Analyze a placed Lindblad model without choosing how to propagate it."""

from collections import defaultdict
from functools import cached_property, reduce
from operator import add

from ..algebra.expression import expression_timed, scalar_is_real
from ..algebra.linear import dag, from_node
from ..algebra.placement import local_terms
from ..algebra.spaces import TensorSpace
from .fourier import coefficient_matrices, mode_terms, operator_terms
from .sparse_coordinates import HOST_COORDINATE_BYTES, HOST_COORDINATE_CAPACITY, accumulate, sparse_reader


class LindbladStructure:
    def __init__(self, model, lower):
        self.space, self.lower = model.space, lower
        split = isinstance(self.space, TensorSpace)
        # Coherent contributions sum to one H. Each collapse group stays one L.
        h = tuple(term for expr in model.coherent_terms
                  for term in operator_terms(expr, separate_summands=split))
        self.groups = (h, *(operator_terms(expr, separate_summands=split)
                            for expr in model.collapse_terms))
        self.timed = any(expression_timed(coeff) for group in self.groups for coeff, _ in group)

    @cached_property
    def modes(self):
        def constant_modes(expr):
            return None if expression_timed(expr) else {0: self.lower.scalar(expr)}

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
        if self.mode_operators is None:
            return None
        read = sparse_reader(self.lower.scalar)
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
                if len(entries) > HOST_COORDINATE_CAPACITY:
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

    def constant_sparse_drift(self):
        """Prove that the amplitude drift has only its zero-frequency mode."""
        if any(self.modes[0] or ()) or self.drift_operators is None:
            return None
        read = sparse_reader(self.lower.scalar)
        constant = {}
        for w, op in self.drift_operators.items():
            values = read(op.expression)
            if values is None or (w and values):
                return None
            if not w:
                constant = values
        return constant

    @cached_property
    def hamiltonian_matrices(self):
        modes = self.modes[0]
        if modes is None or not self._dense_validation(modes):
            return None
        return coefficient_matrices(modes, self.lower)

    def _dense_validation(self, modes):
        scalar_bytes = 8 if self.lower.exe.fp32 else 16
        size = self.space.dim**2 * scalar_bytes
        # Only combine native dense matrices or very small non-tensor sums.
        # Sparse/lifted Hilbert checks can instead run on their true support.
        if not isinstance(self.space, TensorSpace) and size <= 4096:
            return True
        return ((len(modes) + 3) * size <= 8 * 2**20 and
                all(term.operation in ("array", "buffer") for terms in modes.values() for _, term in terms))

    def _matches_dual(self, a, b):
        r = self.lower.runtime
        defect = a if b is None else r.linear([a, r.transform(b, True, True)], [1, -1])
        return r.max_abs(defect) <= max(1e-12, 16 * self.lower.exe.epsilon) * (1 + r.max_abs(a))

    def _sparse_hermitian(self, modes, partner, *, independent=True):
        read = sparse_reader(self.lower.scalar)
        by_support = {}
        for frequency, terms in modes.items():
            for scale, term in terms:
                local = local_terms(self.space, (term,), ())
                key = None
                if local is not None:
                    key, _, (term,), _ = local
                by_support.setdefault(key, {}).setdefault(frequency, []).append((scale, term))

        def matches(values):
            if values is None:
                return False
            tol = max(1e-12, 16 * self.lower.exe.epsilon)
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
            if independent:
                raise ValueError("the total Hamiltonian must be Hermitian")
            # Different real time functions may cancel. Check the total H(t)
            # in the native evaluator if coefficient-wise proof failed.
            return False
        return True

    @cached_property
    def verified_hamiltonian(self):
        matrices = self.hamiltonian_matrices
        if matrices is not None:
            if not all(self._matches_dual(a, matrices.get(-w)) for w, a in matrices.items()):
                raise ValueError("the total Hamiltonian must be Hermitian")
            return True
        if self.modes[0] is not None:
            return self._sparse_hermitian(self.modes[0], lambda w: -w)
        # A real scalar times a Hermitian operator is Hermitian, including
        # nonperiodic envelopes. Group terms with the same coefficient first.
        lower = self.lower
        groups = {}
        for coefficient, term in self.groups[0]:
            if not expression_timed(coefficient):
                groups.setdefault(None, []).append((lower.scalar(coefficient), term))
            elif scalar_is_real(coefficient):
                groups.setdefault(coefficient, []).append((1, term))
            else:
                return False
        if not self._dense_validation(groups):
            return self._sparse_hermitian(groups, lambda key: key, independent=False)
        return all(self._matches_dual(a, a) for a in coefficient_matrices(groups, lower).values())


# Peak host workspace for explicit coefficient dictionaries, their CSR upload
# lists and sort scratch. On 64-bit CPython a pair, two integer keys, a
# complex number and a dict slot alone take about 180 bytes. Charge 256 to
# include conversion scratch. No unmerged multiplication is charged as storage.
_DENSITY_PREPARATION_BYTES = 128 * 2**20


def density_generator_modes(structure, layout, silent):
    """Assemble retained density columns, checking exact off-layout leakage."""
    dim = layout.space.dim
    groups = structure.sparse_modes
    if groups is None:
        return None
    drift, _, *channels = groups
    active_channels = [group for i, group in enumerate(channels) if i not in silent]
    if not layout.blocks:
        # Applying L rho L† as two Hilbert-space products costs about 2d*nnz(L)
        # multiply-adds. A single mode's Kronecker action touches nnz(L)**2
        # coordinates. Compare the largest such term against the *whole*
        # factored RHS. This estimates work, never leakage or stored nnz.
        factored_work = 2 * dim * (sum(map(len, drift.values())) +
                                   sum(len(a) for group in active_channels for a in group.values()))
        if any(len(a)**2 > factored_work for group in active_channels for a in group.values()):
            return None

    # Row pointers have to exist even for a zero row. A blocked layout also
    # needs the full-to-packed index. Reject this preparation before allocating.
    index_bytes = layout.dim * (96 if layout.blocks else 8)
    capacity = (_DENSITY_PREPARATION_BYTES - index_bytes) // HOST_COORDINATE_BYTES
    if capacity < 0:
        return None
    positions = layout._positions
    compressed = {x: i for i, x in enumerate(positions)} if layout.blocks else None

    def columns(entries, conjugate=False):
        result = defaultdict(list)
        for (row, col), z in entries.items():
            result[col].append((row, z.conjugate() if conjugate else z))
        return result

    # Compute exact frequency sums and differences once per mode pair. Using
    # Fraction arithmetic for every nonzero product dominated sparse assembly.
    terms = defaultdict(lambda: ([], [], []))
    for w, entries in drift.items():
        terms[w][0].append(columns(entries))
        terms[-w][1].append(columns(entries, conjugate=True))
    for group in active_channels:
        left = {w: columns(a) for w, a in group.items()}
        right = {v: columns(a, conjugate=True) for v, a in group.items()}
        for w, a in left.items():
            for v, b in right.items():
                terms[w-v][2].append((a, b))

    result, stored = {}, 0
    for w, (left, right, recycling) in terms.items():
        entries = {}
        for col, position in enumerate(positions):
            j, i = divmod(position, dim)
            column = defaultdict(complex)
            for a in left:
                for row, z in a.get(i, ()):
                    column[row + j*dim] += z
            for b in right:
                for row, z in b.get(j, ()):
                    column[i + row*dim] += z
            for a, b in recycling:
                targets = b.get(j, ())
                for row, c in a.get(i, ()):
                    for other, d in targets:
                        column[row + other*dim] += c * d
            for row, z in column.items():
                if z:
                    if compressed is not None:
                        if row not in compressed:
                            raise ValueError("density coordinate layout is not invariant: generator leakage")
                        row = compressed[row]
                    entries[row, col] = z
            if stored + len(entries) > capacity:
                return None
        if entries:
            result[w] = entries
            stored += len(entries)
    return result


def _closure(edges, seed):
    reached = set(seed)
    frontier = list(reached)
    while frontier:
        unseen = edges[frontier.pop()] - reached
        reached.update(unseen)
        frontier.extend(unseen)
    return reached


def feed_forward_support(base, harmonics):
    """Find disjoint input and output closures of the harmonic couplings."""
    forward, reverse = defaultdict(set), defaultdict(set)
    for row, col in base:
        forward[col].add(row)
        reverse[row].add(col)
    outputs = _closure(forward, (row for entries in harmonics for row, _ in entries))
    inputs = _closure(reverse, (col for entries in harmonics for _, col in entries))
    return (inputs, outputs) if inputs and outputs and not inputs & outputs else None
