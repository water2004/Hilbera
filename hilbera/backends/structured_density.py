"""Select and reuse native density propagators for full and blocked layouts."""

from cmath import exp
from functools import cache
from math import sin

from ..numerics.fourier import period
from ..numerics.lindblad_structure import density_generator_modes, feed_forward_support
from ..numerics.lowering import lowerer
from ..numerics.operator_space import OperatorSpace, basis_batches, grouped_density, ungrouped_density
from ..numerics.retention import ByteLRU
from ..numerics.sparse_coordinates import csr_entries, number_bytes
from .native_generator import solver_options


@cache
def _spectra(exe):
    # Two dense eigenvector matrices plus eigenvalues and residual norms.
    return ByteLRU(256 * 2**20, 128)


@cache
def _endpoints(exe):
    return ByteLRU(256 * 2**20, 128)


def _constant_endpoint(exe, key, options):
    entry = _endpoints(exe).get(key)
    if entry is not None:
        duration, rtol, matrix = entry
        if duration == options.duration and rtol <= options.rtol:
            return matrix
    return None


def _retain_constant(exe, key, options, matrix):
    size = matrix.rows * matrix.cols * (8 if exe.fp32 else 16)
    _endpoints(exe).put(key, (options.duration, options.rtol, matrix), size)
    return matrix


def _upload(exe, size, values):
    return exe.runtime.upload(size, 1, number_bytes(values))


def _dense(exe, size, entries):
    r = exe.runtime
    if not entries:
        return r.full(size, size, 0)
    positions = r.indices([row + col * size for row, col in entries])
    return r.place([_upload(exe, len(entries), entries.values())], [positions], size * size, 1).view(size, size)


def _feed_forward(exe, size, modes):
    from .._core import LinearFlow

    base = modes.get(0, {})
    harmonic = [(w, entries) for w, entries in modes.items() if w]
    support = feed_forward_support(base, [entries for _, entries in harmonic])
    if support is None:
        return None
    inputs, outputs = support
    sources, targets = sorted(inputs), sorted(outputs)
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


class _DiagonalDensityFlow:
    def __init__(self, exe, size, modes):
        self.exe = exe
        self.modes = tuple((float(w), _upload(exe, size, (entries.get((i, i), 0j) for i in range(size))))
                           for w, entries in modes.items())

    def apply(self, coords, options):
        start, duration = options.start, options.duration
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
        self.last_duration, self.last_operators = None, None

    def _endpoints(self, duration):
        from .._core import OperatorAction

        if self.last_duration != duration:
            self.last_operators = [OperatorAction(self.exe.runtime.expm(generator, duration))
                                   for _, generator in self.blocks]
            self.last_duration = duration
        return self.last_operators

    def apply(self, coords, options):
        if coords.cols != 1:
            return None
        r = self.exe.runtime
        if self.indices is not None:
            ix, count = self.indices
            if r.max_abs(r.gather(coords, ix, count, 1)) != 0:
                return None
        blocks, positions = [], []
        operators = self._endpoints(options.duration)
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
    if not layout.blocks:
        return None
    groups = kernel.structure.sparse_modes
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


class _SparseDensityFlow:
    def __init__(self, exe, layout, operators, static_norm, modes):
        from .._core import SparseFlow

        self.exe, self.layout = exe, layout
        # Coordinate analysis computes an induced one-norm before upload.
        # Allow for rounding into the selected complex storage precision.
        bound = float("inf") if static_norm is None else static_norm * (1 + 2 * exe.epsilon)
        self.flow = SparseFlow(exe.runtime, operators, bound)
        self.static = operators[0][1] if static_norm is not None else None
        self.static_norm = bound
        self.entries = len(modes.get(0, ()))
        self.modes = modes if any(modes) else None
        self.key = object()  # retaining an endpoint must not retain the whole generator
        self.accumulated_work = 0.
        self.feed_checked = False
        self.feed = None

    def apply(self, coords, options):
        if self.feed is not None:
            return self.feed.apply(coords, options)
        if (entry := _constant_endpoint(self.exe, self.key, options)) is not None:
            return self.exe.runtime.matmul(entry, coords)
        if (result := self.spectral_action(coords, options)) is not None:
            return result
        return self.flow.apply(coords, options)

    def spectral_action(self, coords, options, *, explicit=False):
        size = self.layout.dim
        if self.static is None or size > self.exe.runtime.eigenbasis_limit:
            return None
        bases = _spectra(self.exe)
        basis = bases.get(self.key)
        if basis is None:
            if explicit:
                # Direct scaling/squaring already produces the requested matrix.
                return None
            # An unshifted polynomial needs work proportional to ||tA|| for a
            # broad band. Count sparse products vs. two dense basis transforms
            # per RHS, and amortize cubic eigensystem setup across calls.
            direct = coords.cols * max(1., options.duration * self.static_norm) * (self.entries + 2 * size)
            saving = direct - 2 * size**2 * coords.cols
            if saving <= 0:
                return None
            self.accumulated_work += saving
            if self.accumulated_work < size**3:
                return None
            from .._core import SpectralDensity

            self.accumulated_work = 0.
            basis = SpectralDensity(self.exe.runtime, self.static, self.layout.space.dim)
            bases.put(self.key, basis, basis.storage_bytes)
        return basis.apply(coords, options.duration, options.rtol, explicit)

    def matrix(self, options):
        if self.modes is not None:
            if not self.feed_checked:
                self.feed = _feed_forward(self.exe, self.layout.dim, self.modes)
                self.feed_checked = True
            return None if self.feed is None else self.feed.matrix(options)
        if self.static is None:
            return None
        if (entry := _constant_endpoint(self.exe, self.key, options)) is not None:
            return entry
        r = self.exe.runtime
        basis = lowerer(self.exe).identity(self.layout.dim)
        result = self.spectral_action(basis, options, explicit=True)
        if result is None:
            result = r.expm(r.spmm(self.static, basis), options.duration)
        return _retain_constant(self.exe, self.key, options, result)


def prepare_structured(kernel, layout, silent):
    """Pick a bounded dense, diagonal, or CSR representation of known modes."""
    from .._core import LinearFlow

    if any(group is None for group in kernel.structure.modes):
        return None
    modes = density_generator_modes(kernel.structure, layout, silent)
    if modes is None:
        return None
    size, exe = layout.dim, kernel.exe
    if all(row == col for entries in modes.values() for row, col in entries):
        return _DiagonalDensityFlow(exe, size, modes)
    r = exe.runtime
    item_bytes = 8 if exe.fp32 else 16
    nnz = sum(map(len, modes.values()))
    csr_bytes = (item_bytes + 8) * nnz + 8 * (size + 1) * len(modes)
    dense_bytes = item_bytes * size**2 * len(modes)
    # At one page or less, occupancy saves little and a small dense BLAS
    # kernel avoids sparse indexing overhead. Otherwise compare actual payloads.
    if dense_bytes <= max(4096, csr_bytes):
        matrices = [(float(w), _dense(exe, size, entries)) for w, entries in modes.items()]
        return LinearFlow(r, matrices, period(modes))

    static_norm = None
    if modes.keys() == {0}:
        column_norms = [0.] * size
        for (_, col), value in modes[0].items():
            column_norms[col] += abs(value)
        static_norm = max(column_norms)
    operators = [(float(w), r.sparse(size, size, *csr_entries(size, entries))) for w, entries in modes.items()]
    return _SparseDensityFlow(exe, layout, operators, static_norm, modes)


class DensityFlow:
    def __init__(self, kernel, layout, silent):
        self.kernel, self.layout, self.silent = kernel, layout, silent
        self.endpoint_key = object()
        structure = kernel.structure
        self.linear = prepare_structured(kernel, layout, silent) if structure.verified_hamiltonian else None
        # Only a completed coefficient pass has checked the entire layout,
        # not just the unitary sectors occupied by this input.
        self.closed = closed_unitary_blocks(kernel, layout) if self.linear is not None else None
        if self.linear is None:
            _ = kernel.core

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        kernel = self.kernel
        structure = kernel.structure
        options = solver_options(kernel.exe, start, duration, rtol, atol, max_step,
                                 structure.max_frequency, timed=structure.timed)
        if self.closed is not None and (result := self.closed.apply(coords, options)) is not None:
            return result
        if self.linear is not None:
            return self.linear.apply(coords, options)
        if self.layout.blocks:
            return kernel.core.density_projected(coords, options, self.layout._positions, self.silent)
        if not structure.timed and (matrix := _constant_endpoint(kernel.exe, self.endpoint_key, options)) is not None:
            return kernel.exe.runtime.matmul(matrix, coords)
        return kernel.core.density(coords, options, self.silent)

    def matrix(self, start, duration, **options):
        if hasattr(self.linear, "matrix"):
            materialized = self.linear.matrix(solver_options(
                self.kernel.exe, start, duration, timed=self.kernel.structure.timed, **options))
            if materialized is not None:
                return materialized
        if self.linear is None and not self.layout.blocks and not self.kernel.structure.timed:
            exe = self.kernel.exe
            native = solver_options(exe, start, duration, **options)
            cached = _constant_endpoint(exe, self.endpoint_key, native)
            if cached is not None:
                return cached
            # Compare exponentiating the requested full matrix to advancing
            # batches with the factored Hilbert action. Only retain a direct
            # exponential for later arbitrary RHS (column-wise atol differs).
            matrix = self.kernel.core.density_matrix(native, self.silent)
            if matrix is not None:
                return _retain_constant(exe, self.endpoint_key, native, matrix)
        return _materialize(self, self.kernel.exe, self.layout, start, duration, options)


class LocalDensityFlow:
    def __init__(self, layout, kernel, axes, silent):
        self.layout, self.axes, self.exe = layout, axes, kernel.exe
        self.local = DensityFlow(kernel, OperatorSpace(kernel.model.space), silent)

    def apply(self, coords, start, duration, **options):
        exe, space, axes = self.exe, self.layout.space, self.axes
        grouped = grouped_density(exe, coords, space, axes)
        result = self.local.apply(grouped, start, duration, **options)
        return ungrouped_density(exe, result, space, axes, coords.cols)

    def matrix(self, start, duration, **options):
        return _materialize(self, self.exe, self.layout, start, duration, options)


class ProductDensityFlow:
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
