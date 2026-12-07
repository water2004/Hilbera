"""Prepare bounded sparse generators from provable Fourier structure."""

from collections import OrderedDict, defaultdict
from cmath import exp
from functools import lru_cache
from math import sin

from ..numerics.fourier import period
from ..numerics.lowering import lowerer
from ..numerics.sparse_coordinates import SPARSE_LIMIT, csr_entries, number_bytes


_materialized_feed = OrderedDict()
_constant_endpoints = OrderedDict()
_CONSTANT_ENDPOINT_BYTES = 256 * 2**20


def _coefficients(kernel, layout, silent):
    dim = layout.space.dim
    groups = kernel.sparse_modes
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


def _upload(exe, size, values):
    return exe.runtime.upload(size, 1, number_bytes(values))


def _dense(exe, size, entries):
    r = exe.runtime
    if not entries:
        return r.full(size, size, 0)
    positions = r.indices([row + col * size for row, col in entries])
    return r.place([_upload(exe, len(entries), entries.values())], [positions], size * size, 1).view(size, size)


def _closure(edges, seed):
    reached = set(seed)
    frontier = list(reached)
    while frontier:
        unseen = edges[frontier.pop()] - reached
        reached.update(unseen)
        frontier.extend(unseen)
    return reached


def _feed_forward(exe, size, modes):
    from .._core import LinearFlow

    base = modes.get(0, {})
    forward, reverse = defaultdict(set), defaultdict(set)
    for row, col in base:
        forward[col].add(row)
        reverse[row].add(col)
    harmonic = [(w, entries) for w, entries in modes.items() if w]
    outputs = _closure(forward, (row for _, entries in harmonic for row, _ in entries))
    inputs = _closure(reverse, (col for _, entries in harmonic for _, col in entries))
    if not outputs or not inputs or outputs & inputs:
        return None
    targets, sources = sorted(outputs), sorted(inputs)
    inner = len(targets) + len(sources)
    # The caller has requested a dense endpoint. Keep the extra augmented
    # matrices bounded by two endpoints, using their actual support sizes.
    if len(harmonic) * inner**2 > 2 * size**2:
        return None
    index = {coordinate: i for i, coordinate in enumerate(targets + sources)}
    diagonal_blocks = {(index[row], index[col]): z for (row, col), z in base.items()
                       if (row in outputs and col in outputs) or (row in inputs and col in inputs)}
    feed = []
    for w, entries in harmonic:
        block = diagonal_blocks | {(index[row], index[col]): z for (row, col), z in entries.items()}
        # The upper off-diagonal block of exp(dt * block) integrates
        # exp((dt-s) A_out) B exp(s (A_in + i*w)), with absolute phase at start.
        diagonals = [block.get((i, i), 0j) + (1j * float(w) if i >= len(targets) else 0) for i in range(inner)]
        center = min(z.imag for z in diagonals) / 2 + max(z.imag for z in diagonals) / 2
        block.update({(i, i): z - 1j * center for i, z in enumerate(diagonals)})
        feed.append((float(w), center, _dense(exe, inner, block)))
    return LinearFlow(exe.runtime, _dense(exe, size, base), feed, sources, targets)


class DiagonalFlow:
    def __init__(self, exe, size, modes):
        self.exe = exe
        self.modes = tuple((float(w), _upload(exe, size, (entries.get((i, i), 0j) for i in range(size))))
                           for w, entries in modes.items())

    def apply(self, coords, options):
        start, duration = options.start, options.stop - options.start
        if not self.modes or not duration:
            return coords
        r = self.exe.runtime
        if len(self.modes) == 1 and self.modes[0][0] == 0:
            return r.diagonal_exp(self.modes[0][1], coords, duration)
        factors = []
        for w, _ in self.modes:
            half = w * (duration / 2)
            factors.append(duration if half == 0 else duration * exp(1j * w * start) * exp(1j * half) * sin(half) / half)
        rates = r.linear([a for _, a in self.modes], factors)
        return r.diagonal_exp(rates, coords, 1)


class _ClosedUnitaryBlocks:
    def __init__(self, exe, indices, blocks, size):
        self.exe, self.indices, self.blocks, self.size = exe, indices, blocks, size

    @lru_cache(maxsize=12)
    def _endpoints(self, duration):
        from .._core import OperatorAction

        return [OperatorAction(self.exe.runtime.expm(generator, duration)) for _, generator in self.blocks]

    def apply(self, coords, options):
        if coords.cols != 1:
            return None
        r = self.exe.runtime
        if self.indices is not None:
            ix, count = self.indices
            if r.max_abs(r.gather(coords, ix, count, 1)) != 0:
                return None
        blocks, positions = [], []
        operators = self._endpoints(options.stop - options.start)
        for (first, direction), op in zip(self.blocks, operators, strict=True):
            n = direction.rows
            blocks.append(r.kraus([op], coords.view(n, n, first)))
            positions.append(r.indices(range(first, first + n**2)))
        return r.place(blocks, positions, self.size, 1)


def closed_unitary_blocks(kernel, layout):
    """Extract exactly closed, undamped sectors of a constant Hamiltonian.

    Only use them when the input has no weight or coherence on the other
    coordinates. Outgoing collapse columns and Hamiltonian couplings must
    be zero on the entire sector, not just on the current state.
    """
    if not layout.blocks or layout.space.dim > 256:
        return None
    groups = kernel.sparse_modes
    if groups is None:
        return None
    _, h, *channels = groups
    if any(h.keys() - {0}):
        return None
    r = kernel.exe.runtime
    H = h.get(0, {})
    losses = {j for channel in channels for terms in channel.values() for _, j in terms}
    start = first = 0
    other, blocks = [], []
    for sector in layout.blocks:
        n = sector.dim
        inside = range(start, start + n)
        isolated = all(i in inside for i, j in H if j in inside)
        if isolated and not losses.intersection(inside):
            G = _upload(kernel.exe, n**2, (-1j * H.get((i, j), 0j) for j in inside for i in inside)).view(n, n)
            blocks.append((first, G))
        else:
            other.extend(range(first, first + n**2))
        start += n
        first += n**2
    if not blocks:
        return None
    indices = (r.indices(other), len(other)) if other else None
    return _ClosedUnitaryBlocks(kernel.exe, indices, blocks, layout.dim)


class _SparsePlan:
    def __init__(self, exe, layout, operators, static_norm, modes):
        from .._core import SparseFlow

        self.exe, self.layout = exe, layout
        self.flow = SparseFlow(exe.runtime, operators)
        self.static = operators[0][1] if static_norm is not None else None
        self.static_norm = static_norm
        self.modes = modes if any(modes) else None

    def apply(self, coords, options):
        if (feed := _materialized_feed.get(self)) is not None:
            return feed.apply(coords, options)
        if (entry := self._constant_endpoint(options)) is not None:
            return self.exe.runtime.matmul(entry, coords)
        if (result := self.spectral_action(coords, options)) is not None:
            return result
        return self.flow.apply(coords, options)

    def _constant_endpoint(self, options):
        if (entry := _constant_endpoints.get(self)) is not None:
            duration, rtol, matrix, _ = entry
            if duration == options.stop - options.start and rtol <= options.rtol:
                _constant_endpoints.move_to_end(self)
                return matrix
        return None

    def spectral_action(self, coords, options):
        if self.static is None or self.layout.dim > self.exe.runtime.eigenbasis_limit:
            return None
        duration = options.stop - options.start
        if duration * self.static_norm < 128:
            return None
        return _spectrum(self).apply(coords, duration, options.rtol)

    def matrix(self, options):
        if self.modes is not None:
            if self not in _materialized_feed:
                prepared = _feed_forward(self.exe, self.layout.dim, self.modes)
                if len(_materialized_feed) >= 2:
                    _materialized_feed.popitem(last=False)
                _materialized_feed[self] = prepared
            _materialized_feed.move_to_end(self)
            feed = _materialized_feed.get(self)
            return None if feed is None else feed.matrix(options)
        if self.static is None:
            return None
        if (entry := self._constant_endpoint(options)) is not None:
            return entry
        r = self.exe.runtime
        # A *requested* full superoperator gets a dense exponential instead
        # of integrating thousands of basis columns with a sparse stepper.
        basis = lowerer(self.exe).identity(self.layout.dim)
        duration = options.stop - options.start
        result = self.spectral_action(basis, options)
        if result is None:
            result = r.expm(r.spmm(self.static, basis), duration)
        # Retain at most one explicitly requested endpoint per generator.
        # A state-only application never pays to construct a dense matrix.
        size = self.layout.dim**2 * (8 if self.exe.fp32 else 16)
        if size <= _CONSTANT_ENDPOINT_BYTES:
            _constant_endpoints.pop(self, None)
            used = sum(entry[3] for entry in _constant_endpoints.values())
            while used + size > _CONSTANT_ENDPOINT_BYTES:
                used -= _constant_endpoints.popitem(last=False)[1][3]
            _constant_endpoints[self] = duration, options.rtol, result, size
        return result


@lru_cache(maxsize=2)
def _spectrum(plan):
    from .._core import SpectralDensity

    return SpectralDensity(plan.exe.runtime, plan.static, plan.layout.space.dim)


def prepare_structured(kernel, layout, silent):
    """Pick a bounded dense, diagonal, or CSR representation of known modes."""
    from .._core import LinearFlow

    if layout.space.dim > 256 or not all(group is not None for group in kernel.modes):
        return None
    modes = _coefficients(kernel, layout, silent)
    if modes is None:
        return None
    size, exe = layout.dim, kernel.exe
    if all(row == col for entries in modes.values() for row, col in entries):
        return DiagonalFlow(exe, size, modes)
    r = exe.runtime
    if size <= 96:
        zero = 0j
        matrices = [(float(w), _upload(exe, size**2, (entries.get((row, col), zero)
                     for col in range(size) for row in range(size))).view(size, size))
                    for w, entries in modes.items()]
        return LinearFlow(r, matrices, period(modes))

    static_norm = None
    if modes.keys() == {0}:
        column_norms = [0.] * size
        for (_, col), value in modes[0].items():
            column_norms[col] += abs(value)
        static_norm = max(column_norms)
    operators = [(float(w), r.sparse(size, size, *csr_entries(size, entries))) for w, entries in modes.items()]
    return _SparsePlan(exe, layout, operators, static_norm, modes)
