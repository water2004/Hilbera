"""Reuse native density propagators on full or proved effective coordinates."""

from array import array
from cmath import exp
from functools import cache
from math import ceil, inf, isfinite, log10, sin, tau
from sys import float_info
from threading import Lock
from weakref import ref

from ..algebra.expression import Expression
from ..dynamics.model import Dynamics
from ..numerics.execution import cpu_threads
from ..numerics.effective_space import effective_coordinates, invariant_coordinates
from ..numerics.fourier import period
from ..numerics.lindblad_structure import density_generator_modes, feed_forward_support, triangular_jordan_edge
from ..numerics.density_coordinates import (
    DensityCoordinates, RestrictedDensityBatch, basis_batches, grouped_density, pack_columns,
    ungrouped_density, unpack,
)
from ..numerics.retention import ByteLRU
from ..numerics.sparse_coordinates import csr_entries, number_bytes
from .native_generator import NativeGenerator, solver_options


_UNPREPARED = object()


@cache
def _spectra(exe):
    # Two dense eigenvector matrices plus eigenvalues and residual norms.
    return ByteLRU(256 * 2**20, 128)


@cache
def _spectrum_setup_lock(exe):
    return Lock()


@cache
def _endpoints(exe):
    return ByteLRU(256 * 2**20, 128)


def _constant_key(model, layout, silent):
    # Expression nodes are immutable and compare by identity. Weak keys keep
    # uploaded inputs and closed-over model data out of the retention budget.
    return (layout.space, layout.positions, tuple(map(ref, model._coherent_terms)),
            tuple(map(ref, model._collapse_terms)), tuple(silent))


def _retain_for_model(pool, key, value, nbytes):
    coherent, collapse = key[2:4]
    owners = tuple(term() for group in (coherent, collapse) for term in group)
    if all(term is not None for term in owners):
        pool.put(key, value, nbytes, owners=owners)


def _constant_endpoint(exe, key, options):
    entry = _endpoints(exe).get(key)
    if entry is not None:
        duration, rtol, matrix = entry
        if duration == options.duration and rtol <= options.rtol:
            return matrix
    return None


def _retain_constant(exe, key, options, matrix):
    size = matrix.rows * matrix.cols * (8 if exe.fp32 else 16)
    _retain_for_model(_endpoints(exe), key, (options.duration, options.rtol, matrix), size)
    return matrix


def _upload(exe, size, values):
    return exe.runtime.upload(size, 1, number_bytes(values))


def _dense(exe, size, entries):
    r = exe.runtime
    if not entries:
        return r.full(size, size, 0)
    positions = r.indices([row + col * size for row, col in entries])
    return r.place([_upload(exe, len(entries), entries.values())], [positions], size * size, 1).view(size, size)


def _feed_forward(exe, size, modes, support=None):
    from .._core import LinearFlow

    base = modes.get(0, {})
    harmonic = [(w, entries) for w, entries in modes.items() if w]
    if support is None:
        support = feed_forward_support(base, [entries for _, entries in harmonic])
    if support is None:
        return None
    inputs, outputs = support
    sources, targets = sorted(inputs), sorted(outputs)
    inner = len(targets) + len(sources)
    # Explicit requests can also spend up to two output matrices on
    # augmented modes. State-only preparation checks its workspace below.
    item_bytes = 8 if exe.fp32 else 16
    if len(harmonic) * inner**2 > max(8 * 2**20 // item_bytes, 2 * size**2):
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
        # Frequencies use double arithmetic even on FP32. A finite RHS can
        # have a carrier whose augmentation is unrepresentable in state storage.
        limit = float.fromhex("0x1.fffffep+127") if exe.fp32 else float_info.max
        if not isfinite(center) or any(not abs(z.imag - center) <= limit for z in diagonals):
            return None
        block.update({(i, i): z - 1j * center for i, z in enumerate(diagonals)})
        feed.append((float(w), center, _dense(exe, inner, block)))
    return LinearFlow(exe.runtime, _dense(exe, size, base), feed, sources, targets)


class _DiagonalDensityFlow:
    def __init__(self, exe, size, rates):
        self.exe, self.size = exe, size
        self.modes = tuple(rates)

    @classmethod
    def from_drift(cls, exe, d, drift):
        size = d*d
        frequencies = drift.keys() | {-w for w in drift}
        if len(frequencies) * size * (8 if exe.fp32 else 16) > 128 * 2**20:
            return None
        rates = []
        ones = None if exe.fp32 else exe.runtime.full(d, 1, 1)
        for w in sorted(frequencies):
            left, right = drift.get(w, {}), drift.get(-w, {})
            a = [left.get((i, i), 0j) for i in range(d)]
            b = [right.get((j, j), 0j).conjugate() for j in range(d)]
            # Cancel common frequencies before conversion to the state precision.
            if exe.fp32:
                values = _upload(exe, size, (x+y for y in b for x in a))
            else:
                r = exe.runtime
                values = r.linear([r.kron(ones, _upload(exe, d, a)), r.kron(_upload(exe, d, b), ones)], [1, 1])
            rates.append((float(w), values))
        return cls(exe, size, rates)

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

    def matrix(self, options):
        r, n = self.exe.runtime, self.size
        weights = self.apply(r.full(n, 1, 1), options)
        diagonal = r.indices(range(0, n*n, n+1))
        return r.place([weights], [diagonal], n, n)


def _amplitude_kernel(kernel, groups):
    """Choose a Hilbert-space origin that preserves observable level spacings."""
    space, exe = kernel.model.space, kernel.exe
    d, h = space.dim, groups[1].get(0, {})
    energies = sorted({h.get((i, i), 0j).real for i in range(d)})
    lo, hi = energies[0], energies[-1]
    center = lo / 2 + hi / 2

    def distinct_energies(origin):
        # Only collisions between distinct levels indicate lost splittings.
        # Ordinary FP32 rounding of a representable gap is expected.
        stored = array("f" if exe.fp32 else "d", (v-origin for v in energies))
        return all(map(isfinite, stored)) and all(a != b for a, b in zip(stored, stored[1:]))

    # On a density, adding a real scalar times identity to H cancels
    # exactly. Avoid even the roundoff in restoring that phase if it dominates.
    if abs(center) <= 2 * max(hi-center, center-lo) and (not exe.fp32 or distinct_energies(0)):
        return kernel
    if not distinct_energies(center):
        return None
    shifted = h.copy()
    for i in range(d):
        value = shifted.get((i, i), 0j) - center
        if value:
            shifted[i, i] = value
        else:
            shifted.pop((i, i), None)
    offsets, columns, values = csr_entries(d, shifted)
    expression = Expression("csr", (tuple(values), tuple(columns), tuple(offsets), (d, d)), space, space)
    model = Dynamics._from_terms(space, (expression,), kernel.model._collapse_terms)
    return NativeGenerator(model, exe)


class _ClosedUnitaryBlocks:
    def __init__(self, exe, indices, blocks, size):
        self.exe, self.indices, self.blocks, self.size = exe, indices, blocks, size
        self.last = (None, None)

    def _endpoints(self, duration):
        from .._core import OperatorAction

        previous, operators = self.last
        if previous != duration:
            operators = [OperatorAction(self.exe.runtime.expm(generator, duration)) for _, generator in self.blocks]
            self.last = duration, operators
        return operators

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
        for (ix, direction), op in zip(self.blocks, operators, strict=True):
            n = direction.rows
            blocks.append(r.kraus([op], r.gather(coords, ix, n, n)))
            positions.append(ix)
        return r.place(blocks, positions, self.size, 1)


def closed_unitary_blocks(kernel, layout, groups):
    """Extract exactly closed, undamped sectors of a constant Hamiltonian.

    Only use them when the input has no weight or coherence on the other
    coordinates. Outgoing collapse columns and Hamiltonian couplings must
    be zero on the entire sector, not just on the current state.
    """
    if not layout.restricted or layout._block_rows is None:
        return None
    _, h, *channels = groups
    if any(h.keys() - {0}):
        return None
    r = kernel.exe.runtime
    H = h.get(0, {})
    if not H:
        return None
    owners = {row: block for block, rows in enumerate(layout._block_rows) for row in rows}
    damped = {owners[j] for channel in channels for terms in channel.values() for _, j in terms if j in owners}
    coupled = {owners[j] for i, j in H if j in owners and owners.get(i) != owners[j]}
    compressed = {position: i for i, position in enumerate(layout._positions)}
    other, blocks = [], []
    for k, inside in enumerate(layout._block_rows):
        n = len(inside)
        positions = [compressed[i + layout.space.dim * j] for j in inside for i in inside]
        if k not in damped and k not in coupled:
            G = _upload(kernel.exe, n**2, (-1j * H.get((i, j), 0j) for j in inside for i in inside)).view(n, n)
            blocks.append((r.indices(positions), G))
        else:
            other.extend(positions)
    if not blocks:
        return None
    indices = (r.indices(other), len(other)) if other else None
    return _ClosedUnitaryBlocks(kernel.exe, indices, blocks, layout.dim)


class _SparseDensityFlow:
    def __init__(self, exe, layout, flow, fastest, spectral_mode, key, prepare_feed, feed_work):
        self.exe, self.layout = exe, layout
        self.flow, self.fastest = flow, fastest
        self.spectral_mode = spectral_mode
        self.prepare_feed = prepare_feed
        self.feed_work = feed_work
        self.key = key
        self.spectral_credit = 0.
        self.feed = None

    def apply(self, coords, options):
        # This many RHS columns and phase-limited RK steps would pay for
        # the proven augmented exponentials even at a single endpoint.
        prepare = self.prepare_feed
        if prepare is not None and coords.cols * options.duration * self.fastest / (tau / 8) > self.feed_work:
            self.feed = prepare()
            self.prepare_feed = None
        if self.feed is not None:
            return self.feed.apply(coords, options)
        if (entry := _constant_endpoint(self.exe, self.key, options)) is not None:
            return self.exe.runtime.matmul(entry, coords)
        basis = self._spectral_basis(options, coords.cols)
        if basis is not None:
            result = basis.apply(coords, options.duration, options.rtol)
            if result is not None:
                return result
        return self.flow.apply(coords, options)

    def _spectral_basis(self, options, columns, *, matrix=False):
        if self.spectral_mode is None or not options.duration or not columns:
            return None
        bases = _spectra(self.exe)
        cached = bases.get(self.key)
        if cached is not None:
            # An unsuccessful decomposition is also cached. A valid basis
            # can fail the certificate for one RHS/tolerance and pass another.
            return cached
        n = self.layout.dim
        # Price streaming CSR work separately from square BLAS products. One
        # dense complex multiply-add reuses its operands inside a tile; use a
        # conservative eightfold throughput advantage for a blocked product.
        # Only discount the blocked part for additional CPU BLAS workers.
        workers = cpu_threads() if self.exe.device is None else 1
        square_product = n**3 / (8 * workers)
        # QR/eigenvectors are not a sequence of equally efficient GEMMs.
        # Charge a cubic term for them, then inverse/validation dense passes.
        setup = n**3 + 2 * square_product
        if matrix:
            streamed, products = self.flow.matrix_work(options)
            direct = streamed + products * square_product
            spectral = square_product + n**2  # V times the row-scaled inverse
        else:
            direct = columns * self.flow.action_work(options)
            spectral = columns * (2 * n**2 + n)  # inverse, phases, reconstruction
        if direct <= spectral:
            return None
        # Count this request in full. Repeated cheaper requests can also pay
        # back preparation, without an exploratory integration of a stiff RHS.
        self.spectral_credit += (direct - spectral) / setup
        if self.spectral_credit < 1:
            return None
        from .._core import SpectralDensity

        # A CPU coefficient callback may already hold this Runtime's native
        # recursive mutex. Never wait for a Python lock held by an eigensolver
        # waiting for that same Runtime. The direct action can reenter it.
        setup_lock = _spectrum_setup_lock(self.exe)
        if not setup_lock.acquire(blocking=False):
            return None
        try:
            self.spectral_credit = 0.
            basis = bases.get(self.key)
            if basis is None:
                basis = SpectralDensity(self.exe.runtime, self.spectral_mode, self.layout.space.dim)
                _retain_for_model(bases, self.key, basis, basis.storage_bytes)
            return basis
        finally:
            setup_lock.release()

    def matrix(self, options):
        if self.fastest:
            prepare = self.prepare_feed
            if prepare is not None:
                self.feed = prepare()
                self.prepare_feed = None
            return None if self.feed is None else self.feed.matrix(options)
        if (entry := _constant_endpoint(self.exe, self.key, options)) is not None:
            return entry
        basis = self._spectral_basis(options, self.layout.dim, matrix=True)
        result = basis.matrix(options.duration, options.rtol) if basis is not None else None
        if result is None:
            result = self.flow.matrix(options)
        return None if result is None else _retain_constant(self.exe, self.key, options, result)


def prepare_structured(kernel, layout, silent, groups, *, modes=_UNPREPARED):
    """Pick a bounded dense, diagonal, or CSR representation of known modes."""
    from .._core import LinearFlow, SparseFlow

    size, exe = layout.dim, kernel.exe
    r = exe.runtime
    drift, _, *channels = groups
    if not layout.restricted and all(i in silent or not channel for i, channel in enumerate(channels)):
        # Each full, unrecycled density evolves as U rho U†. If G is
        # diagonal, the packed (i,j) mode rate is G_i(w) + conj(G_j(-w)).
        # Otherwise its constant action can work on Hilbert matrices directly.
        if all(i == j for entries in drift.values() for i, j in entries):
            return _DiagonalDensityFlow.from_drift(exe, layout.space.dim, drift)
    if modes is _UNPREPARED:
        modes = density_generator_modes(groups, layout, silent)
    if modes is None:
        return None
    if all(row == col for entries in modes.values() for row, col in entries):
        rates = [(float(w), _upload(exe, size, (entries.get((i, i), 0j) for i in range(size))))
                 for w, entries in modes.items()]
        return _DiagonalDensityFlow(exe, size, rates)
    item_bytes = 8 if exe.fp32 else 16
    nnz = sum(map(len, modes.values()))
    csr_bytes = (item_bytes + 8) * nnz + 8 * (size + 1) * len(modes)
    dense_bytes = item_bytes * size**2 * len(modes)
    # At one page or less, occupancy saves little and a small dense BLAS
    # kernel avoids sparse indexing overhead. Otherwise compare actual payloads.
    if dense_bytes <= max(4096, csr_bytes):
        matrices = [(float(w), _dense(exe, size, entries)) for w, entries in modes.items()]
        return LinearFlow(r, matrices, period(modes))

    spectral_mode = None
    if modes.keys() == {0}:
        entries = modes[0]
        flow = SparseFlow(r, size, *csr_entries(size, entries))
        # The native eigensolvers accept FP64. The assembled dictionary
        # holds those same coefficients, with all duplicate terms combined.
        if size <= r.eigenbasis_limit and (exe.fp32 or not triangular_jordan_edge(entries)):
            spectral_mode = flow.constant_mode
    else:
        operators = [(float(w), r.sparse(size, size, *csr_entries(size, entries))) for w, entries in modes.items()]
        flow = SparseFlow(r, operators, period=period(modes))
    feed_work, support = inf, None
    harmonic = [entries for w, entries in modes.items() if w]
    # A state-only feed may need a bounded dense base and augmented blocks.
    # RK stages stream the CSR entries plus the state and stage vectors.
    if harmonic and 8 * size**2 * item_bytes <= 8 * 2**20:
        support = feed_forward_support(modes.get(0, {}), harmonic)
        if support is not None:
            inner = sum(map(len, support))
            squares = 8 * size**2 + (len(harmonic) + 7) * inner**2
            if squares * item_bytes <= 8 * 2**20:
                feed_work = (size**3 + len(harmonic) * inner**3) / (nnz + 3 * size)


    def prepare_feed():
        # Only the support proof survives assembly. Recover coefficients
        # once for an explicit endpoint or a sufficiently long state action.
        hilbert = kernel.structure.sparse_modes()
        recovered = None if hilbert is None else density_generator_modes(hilbert, layout, silent)
        return None if recovered is None else _feed_forward(exe, size, recovered, support)

    return _SparseDensityFlow(exe, layout, flow, max(map(abs, modes)), spectral_mode,
                              _constant_key(kernel.model, layout, silent), prepare_feed if harmonic else None, feed_work)


class DensityFlow:
    def __init__(self, kernel, layout, silent, *, groups=_UNPREPARED, modes=_UNPREPARED):
        self.kernel, self.layout, self.silent = kernel, layout, silent
        self.endpoint_key = _constant_key(kernel.model, layout, silent)
        structure = kernel.structure
        if groups is _UNPREPARED:
            groups = structure.sparse_modes() if structure.verified_hamiltonian else None
        self.unrecycled = len(silent) == len(kernel.model._collapse_terms)
        self.static_endpoint = not structure.timed or (
            self.unrecycled and groups is not None and not any(groups[0]))
        amplitude = (self.unrecycled and not layout.restricted and groups is not None and not any(groups[0])
                     and not any(groups[1]) and any(i != j for entries in groups[0].values() for i, j in entries))
        hilbert = _amplitude_kernel(kernel, groups) if amplitude else None
        if hilbert is not None:
            self.kernel = hilbert
            self.linear = None
        else:
            self.linear = prepare_structured(kernel, layout, silent, groups, modes=modes) if groups is not None else None
            # If multiple energy bands collide under FP32 conversion, prefer
            # the host-computed density differences while they fit. Otherwise
            # preserve the matrix-free Hilbert fallback at the chosen precision.
        # Only a completed coefficient pass has checked the entire layout,
        # not just the unitary sectors occupied by this input.
        self.closed = (closed_unitary_blocks(kernel, layout, groups)
                       if self.linear is not None and not isinstance(self.linear, _DiagonalDensityFlow) else None)
        if self.linear is None:
            self.invariant = invariant_coordinates(kernel.model, layout, silent)
            _ = self.kernel.core

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        kernel = self.kernel
        structure = kernel.structure
        options = solver_options(kernel.exe, start, duration, rtol, atol, max_step,
                                 structure.max_frequency, timed=structure.timed)
        if self.closed is not None and (result := self.closed.apply(coords, options)) is not None:
            return result
        if self.linear is not None:
            return self.linear.apply(coords, options)
        if self.layout.restricted:
            return kernel.core.density_projected(coords, options, self.layout._positions, self.silent, self.invariant)
        if self.static_endpoint and not self.unrecycled:
            matrix = _constant_endpoint(kernel.exe, self.endpoint_key, options)
            if matrix is not None:
                return kernel.exe.runtime.matmul(matrix, coords)
        return kernel.core.density(coords, options, self.silent)

    def matrix(self, start, duration, **options):
        if hasattr(self.linear, "matrix"):
            materialized = self.linear.matrix(solver_options(
                self.kernel.exe, start, duration, timed=self.kernel.structure.timed, **options))
            if materialized is not None:
                return materialized
        if self.linear is None and not self.layout.restricted and self.static_endpoint:
            exe = self.kernel.exe
            native = solver_options(exe, start, duration, **options)
            if not self.unrecycled:
                cached = _constant_endpoint(exe, self.endpoint_key, native)
                if cached is not None:
                    return cached
            # Compare exponentiating the requested full matrix to advancing
            # batches with the factored Hilbert action. Only retain a direct
            # exponential for later arbitrary RHS (column-wise atol differs).
            matrix = self.kernel.core.density_matrix(native, self.silent)
            if matrix is not None:
                # The unrecycled state uses only the d-by-d amplitude. Its
                # Kronecker matrix belongs to the explicit request that needs it.
                return matrix if self.unrecycled else _retain_constant(exe, self.endpoint_key, native, matrix)
        return _materialize(self, self.kernel.exe, self.layout, start, duration, options)


class LocalDensityFlow:
    def __init__(self, layout, kernel, axes, silent, *, batch=None, groups=_UNPREPARED, modes=_UNPREPARED):
        self.layout, self.axes, self.exe = layout, axes, kernel.exe
        self.batch = batch
        coordinates = DensityCoordinates(kernel.model.space) if batch is None else batch.local
        self.local = DensityFlow(kernel, coordinates, silent, groups=groups, modes=modes)

    def apply(self, coords, start, duration, **options):
        exe, space, axes = self.exe, self.layout.space, self.axes
        grouped = (grouped_density(exe, coords, space, axes) if self.batch is None
                   else self.batch.group(exe, coords))
        result = self.local.apply(grouped, start, duration, **options)
        return (ungrouped_density(exe, result, space, axes, coords.cols) if self.batch is None
                else self.batch.restore(exe, result, coords.cols))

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


def _density_work(groups, coordinates, silent, modes):
    """Count coordinate actions without preparing a second propagator.

    Counts are deliberately conservative: they select an exact executor,
    never certify a zero or an error tolerance. Unknown scalar callbacks
    retain the ordinary local action, with no sampled-time structure proof.
    """
    n = coordinates.dim
    if modes is not None:
        counts, magnitudes = [0] * n, [0.] * n
        diagonal = True
        for entries in modes.values():
            for (row, col), value in entries.items():
                counts[col] += 1
                magnitudes[col] += abs(value)
                diagonal &= row == col
        return dict(size=n, entries=sum(counts), columns=counts, norm=max(magnitudes, default=0.),
                    frequency=float(max(map(abs, modes), default=0)), diagonal=diagonal, timed=any(modes))
    if groups is None:
        return dict(size=n, entries=n * max(1, coordinates.space.dim), columns=None,
                    norm=1., frequency=0., diagonal=False, timed=True)
    drift, _, *channels = groups
    d = coordinates.space.dim
    nnz = 2 * d * sum(map(len, drift.values()))
    norm = 0.
    diagonal = True
    for mode in drift.values():
        sums = {}
        for (row, col), value in mode.items():
            sums[col] = sums.get(col, 0.) + abs(value)
            diagonal &= row == col
        norm += 2 * max(sums.values(), default=0.)
    for index, group in enumerate(channels):
        if index in silent:
            continue
        nnz += sum(map(len, group.values()))**2
        rows, columns = {}, {}
        for entries in group.values():
            for (row, col), value in entries.items():
                rows[row] = rows.get(row, 0.) + abs(value)
                columns[col] = columns.get(col, 0.) + abs(value)
                diagonal &= row == col
        norm += max(rows.values(), default=0.) * max(columns.values(), default=0.)
    return dict(size=n, entries=nnz, columns=None, norm=norm,
                frequency=float(max((abs(w) for group in groups for w in group), default=0.)),
                diagonal=diagonal, timed=any(w for group in groups for w in group))


def _action_cost(work, columns, duration, rtol, *, prepared, repeated, fp32):
    """Price setup, streamed actions, and reusable bounded dense endpoints.

    The existing native solvers still choose and check their actual Taylor,
    Krylov, Fourier or spectral algorithms. This inexpensive upper-level
    comparison asks which *problem* to pass to those same solvers.
    """
    n, nnz = work["size"], work["entries"]
    setup = 0 if prepared else 16 * (nnz + n)
    if work["diagonal"]:
        return setup + 3 * n * columns
    # A Taylor/RK stage streams the action and a small number of state
    # arrays. Coefficient norms and phase-limited steps matter independently
    # of the count of retained coordinates.
    degree = max(2., -log10(max(rtol, 1e-16)))
    stages = degree * max(1., duration * work["norm"], duration * work["frequency"] * 8 / tau)
    direct = stages * (nnz + 3 * n) * columns
    item_bytes = 8 if fp32 else 16
    dense_bytes = n * n * item_bytes
    # Use the same tiny/dense and exponential-workspace budgets as the
    # existing preparation. Do not promise a dense endpoint for a sparse
    # problem that the solver would keep matrix free.
    if (not work["timed"] and 8 * dense_bytes <= 8 * 2**20 and
            dense_bytes <= max(4096, (item_bytes + 8) * nnz + 8 * (n + 1))):
        products = 0 if repeated else 3 + ceil(log10(1 + duration * work["norm"]))
        direct = min(direct, products * n**3 / 8 + n * n * columns)
    return setup + direct


class _TensorDensityChoice:
    """One coordinate contract, three exact uses of the existing flows."""

    def __init__(self, layout, specifications, full, silent):
        self.layout, self.specifications, self.full = layout, specifications, full
        self.silent = silent
        self.exe = specifications[0][1].exe
        self._flows, self._last = {}, {}
        self.selected = None
        self.costs = {}
        # If every local cover is the original full tensor batch, a second
        # implementation of that same problem cannot save arithmetic/storage.
        self.compact = any(spec[4].size < layout.space.dim**2 for spec in specifications)
        local_work = [spec[7] for spec in specifications]
        nnz = sum(sum(work["columns"][slot % batch.local.dim] for slot in batch.slots)
                  if work["columns"] is not None else work["entries"] * layout.dim / max(1, work["size"])
                  for (*_, batch, groups, modes, work, full_work) in specifications)
        self.global_work = dict(size=layout.dim, entries=nnz, columns=None,
                                norm=sum(work["norm"] for work in local_work),
                                frequency=max(work["frequency"] for work in local_work),
                                timed=any(work["timed"] for work in local_work),
                                diagonal=all(work["diagonal"] for work in local_work))

    def _cost(self, name, columns, duration, rtol, endpoint):
        prepared = name in self._flows
        repeated = prepared and self._last.get(name) == endpoint
        kwargs = dict(prepared=prepared, repeated=repeated, fp32=self.exe.fp32)
        if name == "restricted":
            return _action_cost(self.global_work, columns, duration, rtol, **kwargs)
        cost = 0.
        full_size = self.layout.space.dim**2
        for _, _, _, _, batch, _, _, work, full_work in self.specifications:
            if name == "tensor-restricted":
                count, selected = batch.columns * columns, work
                # Complete covers only reorder; incomplete covers also zero
                # fill their rectangular workspace before scattering input.
                traffic = 0 if batch.identity else 2 * batch.size if batch.complete else batch.size + 2 * self.layout.dim
            else:
                count, selected = full_size // full_work["size"] * columns, full_work
                traffic = 2 * full_size
            cost += _action_cost(selected, count, duration, rtol, **kwargs) + traffic * columns
        if name == "tensor-full":
            cost += (full_size + 2 * self.layout.dim) * columns
        return cost

    def _prepare(self, name):
        if name in self._flows:
            return self._flows[name]
        if name == "restricted":
            result = DensityFlow(self.full(), self.layout, self.silent)
        else:
            layout = self.layout if name == "tensor-restricted" else DensityCoordinates(self.layout.space)
            flows = []
            for axes, kernel, silent, _, batch, groups, modes, _, _ in self.specifications:
                compact = name == "tensor-restricted"
                flows.append(LocalDensityFlow(layout, kernel, axes, silent,
                    batch=batch if compact else None, groups=groups,
                    modes=modes if compact or not batch.local.restricted else _UNPREPARED))
            result = flows[0] if len(flows) == 1 else ProductDensityFlow(flows)
        self._flows[name] = result
        return result

    @property
    def propagation_dimensions(self):
        if self.selected in (None, "restricted"):
            return (self.layout.dim,)
        return tuple(spec[4].local.dim if self.selected == "tensor-restricted" else spec[1].model.space.dim**2
                     for spec in self.specifications)

    def apply(self, coords, start, duration, **options):
        rtol = self.exe.tolerances[0] if options.get("rtol") is None else options["rtol"]
        endpoint = (start, duration, rtol, options.get("atol"), options.get("max_step"))
        candidates = ("restricted", "tensor-restricted", "tensor-full") if self.compact else ("restricted", "tensor-full")
        self.costs = {name: self._cost(name, coords.cols, duration, rtol, endpoint) for name in candidates}
        self.selected = min(self.costs, key=self.costs.get)
        flow = self._prepare(self.selected)
        if self.selected == "tensor-full":
            full = unpack(self.layout, coords, self.exe).view(self.layout.space.dim**2, coords.cols)
            result = pack_columns(self.layout, flow.apply(full, start, duration, **options), self.exe)
        else:
            result = flow.apply(coords, start, duration, **options)
        self._last[self.selected] = endpoint
        return result

    def matrix(self, start, duration, **options):
        return _materialize(self, self.exe, self.layout, start, duration, options)


def tensor_density_flow(layout, components, full, silent):
    """Combine tensor locality with invariant coordinates when it pays.

    Each component is (axes, kernel, original channel indices). Local slice
    proofs use the same bounded closure cache as the joint input analysis.
    The full mathematical map and its original channel indexing are unchanged.
    """
    if not layout.restricted:
        flows = [LocalDensityFlow(layout, kernel, axes,
                 tuple(i for i, channel in enumerate(ids) if channel in silent))
                 for axes, kernel, ids in components]
        return flows[0] if len(flows) == 1 else ProductDensityFlow(flows)
    item_bytes = 8 if components[0][1].exe.fp32 else 16
    # A page-sized joint dense problem is already inexpensive. Building
    # per-spectator Python sets cannot reduce its preparation footprint.
    if not layout.dim or layout.dim**2 * item_bytes <= 4096:
        return DensityFlow(full(), layout, silent)
    specifications = []
    for axes, kernel, ids in components:
        selected = tuple(i for i, channel in enumerate(ids) if channel in silent)
        analyzed = RestrictedDensityBatch.analyze(layout, axes, kernel.model.space)
        if analyzed is None:
            return DensityFlow(full(), layout, silent)
        batch, patterns = analyzed
        d = kernel.model.space.dim
        for positions in patterns:
            if len(positions) == d*d:
                continue
            support = frozenset((i % d, i // d) for i in positions)
            closed = effective_coordinates(kernel.model, silent=selected, support=support)
            if not closed.restricted or closed.support != support:
                # A joint cancellation does not prove that its individual
                # local factors preserve this selection. Use the general flow.
                return DensityFlow(full(), layout, silent)
        groups = kernel.structure.sparse_modes() if kernel.structure.verified_hamiltonian else None
        modes = None if groups is None else density_generator_modes(groups, batch.local, selected)
        work = _density_work(groups, batch.local, selected, modes)
        full_work = _density_work(groups, DensityCoordinates(kernel.model.space), selected,
                                  modes if not batch.local.restricted else None)
        specifications.append((axes, kernel, selected, ids, batch, groups, modes, work, full_work))
    return _TensorDensityChoice(layout, specifications, full, silent)


def _materialize(flow, exe, layout, start, duration, options):
    batch = basis_batches(exe, layout.dim, layout.space.dim**2)
    return exe.runtime.join_columns(layout.dim, [flow.apply(eye, start, duration, **options) for eye in batch])
