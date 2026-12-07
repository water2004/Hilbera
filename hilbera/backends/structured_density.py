"""Prepare bounded sparse generators from provable Fourier structure."""

from cmath import exp
from functools import lru_cache
from math import sin

from ..numerics.fourier import period
from ..numerics.lowering import lowerer
from ..numerics.sparse_coordinates import csr_entries, number_bytes


_ENTRY_BUDGET = 350_000


def _coefficients(kernel, layout, silent):
    dim = layout.space.dim
    groups = kernel.sparse_modes
    if groups is None:
        return None
    drift, _, *channels = groups
    axes = set(layout._positions) if layout.blocks else None
    modes = {}
    used = 0

    def reserve(count):
        nonlocal used
        used += count
        return used <= _ENTRY_BUDGET

    def add(out, row, col, value):
        if axes is None or col in axes:
            out[row, col] = out.get((row, col), 0j) + value

    # G rho + rho G^dagger and the original channel-wise recycling terms.
    for w, entries in drift.items():
        if not reserve(2 * dim * len(entries)):
            return None
        left, right = modes.setdefault(w, {}), modes.setdefault(-w, {})
        for (row, col), value in entries.items():
            for i in range(0, dim**2, dim):
                add(left, row + i, col + i, value)
            for i in range(dim):
                add(right, i + row * dim, i + col * dim, value.conjugate())
    for i, group in enumerate(channels):
        if i in silent:
            continue
        terms = tuple(group.items())
        for w, left in terms:
            for v, right in terms:
                if not reserve(len(left) * len(right)):
                    return None
                out = modes.setdefault(w - v, {})
                for (row, col), c in left.items():
                    for (p, q), d in right.items():
                        add(out, row + p * dim, col + q * dim, c * d.conjugate())

    result = {}
    compressed = {x: i for i, x in enumerate(layout._positions)} if axes is not None else None
    for w, values in modes.items():
        present = {}
        for (row, col), value in values.items():
            if not value:
                continue
            if compressed is None:
                present[row, col] = value
            elif row in axes:
                present[compressed[row], compressed[col]] = value
            else:
                raise ValueError("density coordinate layout is not invariant: generator leakage")
        if present:
            result[w] = present
    return result


def _upload(exe, size, values):
    return exe.runtime.upload(size, 1, number_bytes(values))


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
    def __init__(self, exe, layout, operators, static_norm):
        from .._core import SparseFlow

        self.exe, self.layout = exe, layout
        self.flow = SparseFlow(exe.runtime, operators)
        self.static = operators[0][1] if static_norm is not None else None
        self.static_norm = static_norm

    def apply(self, coords, options):
        if (result := self.spectral_action(coords, options)) is not None:
            return result
        return self.flow.apply(coords, options)

    def spectral_action(self, coords, options):
        if self.static is None or self.layout.dim > self.exe.runtime.eigenbasis_limit:
            return None
        duration = options.stop - options.start
        if duration * self.static_norm < 128:
            return None
        return _spectrum(self).apply(coords, duration, options.rtol)

    def matrix(self, options):
        if self.static is None:
            return None
        r = self.exe.runtime
        # A *requested* full superoperator gets a dense exponential instead
        # of integrating thousands of basis columns with a sparse stepper.
        basis = lowerer(self.exe).identity(self.layout.dim)
        if (result := self.spectral_action(basis, options)) is not None:
            return result
        generator = r.spmm(self.static, basis)
        return r.expm(generator, options.stop - options.start)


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
    return _SparsePlan(exe, layout, operators, static_norm)
