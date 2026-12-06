"""Prepare bounded sparse generators from provable Fourier structure."""

from array import array
from cmath import exp
from functools import lru_cache
from math import sin

from ..numerics.fourier import period
from ..numerics.lowering import lowerer, storage_owners


_ENTRY_BUDGET = 350_000


def _entries(exe, value):
    # Only immutable coefficients are inspected at preparation, never a state.
    data = array("f" if exe.fp32 else "d")
    data.frombytes(exe.runtime.download(value))
    return [(i % value.rows, i // value.rows, complex(re, im))
            for i, (re, im) in enumerate(zip(data[::2], data[1::2], strict=True)) if re or im]


def _coefficients(kernel, layout, silent):
    dim = layout.space.dim
    groups = kernel.matrix_modes
    if groups is None:
        return None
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
    for w, g in kernel.amplitude_modes.items():
        entries = _entries(kernel.exe, g)
        if not reserve(2 * dim * len(entries)):
            return None
        left, right = modes.setdefault(w, {}), modes.setdefault(-w, {})
        for row, col, value in entries:
            for i in range(0, dim**2, dim):
                add(left, row + i, col + i, value)
            for i in range(dim):
                add(right, i + row * dim, i + col * dim, value.conjugate())
    for i, group in enumerate(groups[1:]):
        if i in silent:
            continue
        terms = tuple((w, _entries(kernel.exe, c)) for w, c in group.items())
        for w, left in terms:
            for v, right in terms:
                if not reserve(len(left) * len(right)):
                    return None
                out = modes.setdefault(w - v, {})
                for row, col, c in left:
                    for p, q, d in right:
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
    weights = array("d")
    for value in values:
        z = complex(value)
        weights.extend((z.real, z.imag))
    return exe.runtime.upload(size, 1, weights.tobytes())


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
        return [self.exe.runtime.expm(generator, duration) for _, generator in self.blocks]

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
    groups = kernel.matrix_modes
    if groups is None:
        return None
    h, *channels = groups
    if any(h.keys() - {0}):
        return None
    d, r = layout.space.dim, kernel.exe.runtime
    H = h.get(0)
    losses = [a for mode in channels for a in mode.values()]
    start = first = 0
    other, blocks = [], []
    for sector in layout.blocks:
        n = sector.dim
        inside = range(start, start + n)
        outside = [i for i in range(d) if i not in inside]
        cross = r.indices([i + j * d for j in inside for i in outside])
        columns = r.indices([i + j * d for j in inside for i in range(d)])
        isolated = H is None or r.max_abs(r.gather(H, cross, len(outside) * n, 1)) == 0
        if isolated and all(r.max_abs(r.gather(L, columns, d * n, 1)) == 0 for L in losses):
            ix = r.indices([i + j * d for j in inside for i in inside])
            G = r.full(n, n, 0) if H is None else r.linear([r.gather(H, ix, n, n)], [-1j])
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
    def __init__(self, exe, size, operators):
        from .._core import SparseFlow

        self.exe, self.size = exe, size
        self.flow = SparseFlow(exe.runtime, operators)
        self.static = operators[0][1:] if len(operators) == 1 and operators[0][0] == 0 else None

    def apply(self, coords, options):
        if (result := self.spectral_action(coords, options)) is not None:
            return result
        return self.flow.apply(coords, options)

    def spectral_action(self, coords, options):
        if self.static is None or self.size > self.exe.runtime.eigenbasis_limit:
            return None
        duration = options.stop - options.start
        if duration * self.static[1] < 128:
            return None
        return _spectrum(self).apply(coords, duration, options.rtol)

    def matrix(self, options):
        if self.static is None:
            return None
        r = self.exe.runtime
        # A *requested* full superoperator gets a dense exponential instead
        # of integrating thousands of basis columns with a sparse stepper.
        basis = lowerer(self.exe).identity(self.size)
        if (result := self.spectral_action(basis, options)) is not None:
            return result
        generator = r.spmm(self.static[0], basis)
        return r.expm(generator, options.stop - options.start)


@lru_cache(maxsize=2)
def _spectrum(plan):
    from .._core import SpectralDensity

    return SpectralDensity(plan.exe.runtime, plan.static[0])


def prepare_structured(kernel, layout, silent):
    """Pick a bounded dense, diagonal, or CSR representation of known modes."""
    from .._core import LinearFlow

    if layout.space.dim > 256 or not all(group is not None for group in kernel.modes):
        return None
    if kernel.exe.backend == "cuda" and any(storage_owners(expr) for group in kernel.groups for _, expr in group):
        # A user-provided numerical operator may have been computed on device.
        # Choose the matrix-free action instead of reading it back for sparsity.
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

    operators = []
    for w, entries in modes.items():
        column_norms = [0.] * size
        counts = [0] * size
        columns, values = [], []
        for (row, col), value in sorted(entries.items()):
            counts[row] += 1
            column_norms[col] += abs(value)
            columns.append(col)
            values.append(value)
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        operators.append((float(w), r.sparse(size, size, offsets, columns, values), max(column_norms)))
    return _SparsePlan(exe, size, operators)
