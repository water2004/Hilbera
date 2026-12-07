"""Select and reuse native density propagators for full and blocked layouts."""

from array import array
from cmath import exp
from functools import cache
from math import inf, isfinite, sin, tau
from sys import float_info
from weakref import ref

from ..algebra.expression import Expression
from ..dynamics.model import Dynamics
from ..numerics.fourier import period
from ..numerics.lindblad_structure import density_generator_modes, feed_forward_support
from ..numerics.operator_space import OperatorSpace, basis_batches, grouped_density, ungrouped_density
from ..numerics.retention import ByteLRU
from ..numerics.sparse_coordinates import csr_entries, number_bytes
from .native_generator import NativeGenerator, solver_options


@cache
def _spectra(exe):
    # Two dense eigenvector matrices plus eigenvalues and residual norms.
    return ByteLRU(256 * 2**20, 128)


@cache
def _endpoints(exe):
    return ByteLRU(256 * 2**20, 128)


def _constant_key(model, layout, silent):
    # Expression nodes are immutable and compare by identity. Weak keys keep
    # uploaded inputs and closed-over model data out of the retention budget.
    return (layout.space, layout.blocks, tuple(map(ref, model.coherent_terms)),
            tuple(map(ref, model.collapse_terms)), tuple(silent))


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
    model = Dynamics(space, (expression,), kernel.model.collapse_terms)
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
        for (first, direction), op in zip(self.blocks, operators, strict=True):
            n = direction.rows
            blocks.append(r.kraus([op], coords.view(n, n, first)))
            positions.append(r.indices(range(first, first + n**2)))
        return r.place(blocks, positions, self.size, 1)


def closed_unitary_blocks(kernel, layout, groups):
    """Extract exactly closed, undamped sectors of a constant Hamiltonian.

    Only use them when the input has no weight or coherence on the other
    coordinates. Outgoing collapse columns and Hamiltonian couplings must
    be zero on the entire sector, not just on the current state.
    """
    if not layout.blocks:
        return None
    _, h, *channels = groups
    if any(h.keys() - {0}):
        return None
    r = kernel.exe.runtime
    H = h.get(0, {})
    if not H:
        return None
    owners = [block for block, sector in enumerate(layout.blocks) for _ in range(sector.dim)]
    damped = {owners[j] for channel in channels for terms in channel.values() for _, j in terms}
    coupled = {owners[j] for i, j in H if owners[i] != owners[j]}
    start = first = 0
    other, blocks = [], []
    for k, sector in enumerate(layout.blocks):
        n = sector.dim
        inside = range(start, start + n)
        if k not in damped and k not in coupled:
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
    def __init__(self, exe, layout, operators, static_norm, key, prepare_feed, period, feed_work):
        from .._core import SparseFlow

        self.exe, self.layout = exe, layout
        # Coordinate analysis computes an induced one-norm before upload.
        # Allow for rounding into the selected complex storage precision.
        bound = float("inf") if static_norm is None else static_norm * (1 + 2 * exe.epsilon)
        self.flow = SparseFlow(exe.runtime, operators, bound, period)
        self.static = operators[0][1] if static_norm is not None else None
        self.prepare_feed = prepare_feed
        self.feed_work = feed_work
        self.fastest = max(abs(w) for w, _ in operators)
        self.key = key
        self.accumulated_work = 0.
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
        if (result := self.spectral_action(coords, options)) is not None:
            return result
        return self.flow.apply(coords, options)

    def spectral_action(self, coords, options):
        size = self.layout.dim
        if self.static is None or size > self.exe.runtime.eigenbasis_limit:
            return None
        bases = _spectra(self.exe)
        basis = bases.get(self.key)
        if basis is None:
            # Price the same degree and scaling used by the native action.
            # Defer optional setup until a repeated use establishes reuse.
            # Repeated RHSs can amortize cubic setup and two basis transforms.
            saving = coords.cols * (self.flow.action_work(options) - 2 * size**2)
            if saving <= 0:
                return None
            previous_work = self.accumulated_work
            self.accumulated_work += saving
            if previous_work == 0. or self.accumulated_work < size**3:
                return None
            from .._core import SpectralDensity

            self.accumulated_work = 0.
            basis = SpectralDensity(self.exe.runtime, self.static, self.layout.space.dim)
            _retain_for_model(bases, self.key, basis, basis.storage_bytes)
        return basis.apply(coords, options.duration, options.rtol)

    def matrix(self, options):
        if self.static is None:
            prepare = self.prepare_feed
            if prepare is not None:
                self.feed = prepare()
                self.prepare_feed = None
            return None if self.feed is None else self.feed.matrix(options)
        if (entry := _constant_endpoint(self.exe, self.key, options)) is not None:
            return entry
        basis = _spectra(self.exe).get(self.key)
        result = basis.matrix(options.duration, options.rtol) if basis is not None else None
        if result is None:
            result = self.flow.matrix(options)
        return None if result is None else _retain_constant(self.exe, self.key, options, result)


def prepare_structured(kernel, layout, silent, groups):
    """Pick a bounded dense, diagonal, or CSR representation of known modes."""
    from .._core import LinearFlow

    size, exe = layout.dim, kernel.exe
    r = exe.runtime
    drift, _, *channels = groups
    if not layout.blocks and all(i in silent or not channel for i, channel in enumerate(channels)):
        # Each full, unrecycled density evolves as U rho U†. If G is
        # diagonal, the packed (i,j) mode rate is G_i(w) + conj(G_j(-w)).
        # Otherwise its constant action can work on Hilbert matrices directly.
        if all(i == j for entries in drift.values() for i, j in entries):
            return _DiagonalDensityFlow.from_drift(exe, layout.space.dim, drift)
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

    static_norm = None
    if modes.keys() == {0}:
        column_norms = [0.] * size
        for (_, col), value in modes[0].items():
            column_norms[col] += abs(value)
        static_norm = max(column_norms)
    operators = [(float(w), r.sparse(size, size, *csr_entries(size, entries))) for w, entries in modes.items()]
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

    return _SparseDensityFlow(exe, layout, operators, static_norm, _constant_key(kernel.model, layout, silent),
                              prepare_feed if static_norm is None else None, period(modes), feed_work)


class DensityFlow:
    def __init__(self, kernel, layout, silent):
        self.kernel, self.layout, self.silent = kernel, layout, silent
        self.endpoint_key = _constant_key(kernel.model, layout, silent)
        structure = kernel.structure
        groups = structure.sparse_modes() if structure.verified_hamiltonian else None
        self.unrecycled = len(silent) == len(kernel.model.collapse_terms)
        self.static_endpoint = not structure.timed or (
            self.unrecycled and groups is not None and not any(groups[0]))
        amplitude = (self.unrecycled and not layout.blocks and groups is not None and not any(groups[0])
                     and not any(groups[1]) and any(i != j for entries in groups[0].values() for i, j in entries))
        hilbert = _amplitude_kernel(kernel, groups) if amplitude else None
        if hilbert is not None:
            self.kernel = hilbert
            self.linear = None
        else:
            self.linear = prepare_structured(kernel, layout, silent, groups) if groups is not None else None
            # If multiple energy bands collide under FP32 conversion, prefer
            # the host-computed density differences while they fit. Otherwise
            # preserve the matrix-free Hilbert fallback at the chosen precision.
        # Only a completed coefficient pass has checked the entire layout,
        # not just the unitary sectors occupied by this input.
        self.closed = (closed_unitary_blocks(kernel, layout, groups)
                       if self.linear is not None and not isinstance(self.linear, _DiagonalDensityFlow) else None)
        if self.linear is None:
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
        if self.layout.blocks:
            return kernel.core.density_projected(coords, options, self.layout._positions, self.silent)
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
        if self.linear is None and not self.layout.blocks and self.static_endpoint:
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
