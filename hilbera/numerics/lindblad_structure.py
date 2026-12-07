"""Analyze a placed Lindblad model without choosing how to propagate it."""

from collections import defaultdict
from functools import cached_property, reduce
from operator import add

from ..algebra.expression import expression_timed, scalar_is_real
from ..algebra.linear import dag, from_node
from ..algebra.placement import local_terms
from .fourier import coefficient_matrices, mode_terms, operator_terms
from .sparse_coordinates import SPARSE_LIMIT, accumulate, sparse_reader


class LindbladStructure:
    def __init__(self, model, lower, *, operator_dense_limit):
        self.space, self.lower = model.space, lower
        self.operator_dense_limit = operator_dense_limit
        # Coherent contributions sum to one H. Each collapse group stays one L.
        h = tuple(term for expr in model.coherent_terms
                  for term in operator_terms(expr, split_above=operator_dense_limit))
        self.groups = (h, *(operator_terms(expr, split_above=operator_dense_limit)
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
        return (None if self.space.dim > self.operator_dense_limit or self.modes[0] is None
                else coefficient_matrices(self.modes[0], self.lower))

    def _matches_dual(self, a, b):
        r = self.lower.runtime
        defect = a if b is None else r.linear([a, r.transform(b, True, True)], [1, -1])
        return r.max_abs(defect) <= max(1e-12, 16 * self.lower.exe.epsilon) * (1 + r.max_abs(a))

    def _sparse_hermitian(self, modes, partner):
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
            raise ValueError("the total Hamiltonian must be Hermitian")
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
        if self.space.dim > self.operator_dense_limit:
            return self._sparse_hermitian(groups, lambda key: key)
        return all(self._matches_dual(a, a) for a in coefficient_matrices(groups, lower).values())


def density_generator_modes(structure, layout, silent):
    """Assemble retained density columns, checking exact off-layout leakage."""
    dim = layout.space.dim
    groups = structure.sparse_modes
    if groups is None:
        return None
    drift, _, *channels = groups
    positions = layout._positions if layout.blocks else range(dim**2)
    compressed = {x: i for i, x in enumerate(positions)} if layout.blocks else None

    def columns(modes):
        result = [[] for _ in range(dim)]
        for w, entries in modes.items():
            for (row, col), z in entries.items():
                result[col].append((w, row, z))
        return result

    drift = columns(drift)
    recycling = [columns(group) for i, group in enumerate(channels) if i not in silent]
    result, stored = {}, 0
    # Accumulate all contributions to one retained input |i><j| before
    # checking leakage or charging storage. Never expand discarded inputs.
    for col, position in enumerate(positions):
        i, j = position % dim, position // dim
        column = defaultdict(complex)
        for w, row, z in drift[i]:
            column[w, row + j*dim] += z
        for w, row, z in drift[j]:
            column[-w, i + row*dim] += z.conjugate()
        for group in recycling:
            for w, row, c in group[i]:
                for v, other, d in group[j]:
                    column[w-v, row + other*dim] += c * d.conjugate()
        for (w, row), value in column.items():
            if value:
                if compressed is not None:
                    if row not in compressed:
                        raise ValueError("density coordinate layout is not invariant: generator leakage")
                    row = compressed[row]
                result.setdefault(w, {})[row, col] = value
                stored += 1
        if stored > SPARSE_LIMIT:
            return None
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
