"""Select and reuse native density propagators for full and blocked layouts."""

from collections import OrderedDict
from cmath import exp
from functools import lru_cache
from math import sin

from ..numerics.fourier import period
from ..numerics.lindblad_structure import density_generator_modes, feed_forward_support
from ..numerics.lowering import lowerer
from ..numerics.operator_space import OperatorSpace, basis_batches, grouped_density, ungrouped_density
from ..numerics.sparse_coordinates import csr_entries, number_bytes
from .native_generator import solver_options


_SPECTRAL_WORK_THRESHOLD = 128

# Explicit matrix users can retain feed preparations and constant endpoints.
# Keep these independent of the smaller cache of spectral bases.
_FEED_CACHE_SIZE = 2
_CONSTANT_ENDPOINT_BYTES = 256 * 2**20
_feed_plans = OrderedDict()
_constant_matrices = OrderedDict()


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
        self.flow = SparseFlow(exe.runtime, operators)
        self.static = operators[0][1] if static_norm is not None else None
        self.static_norm = static_norm
        self.modes = modes if any(modes) else None

    def apply(self, coords, options):
        if (feed := _feed_plans.get(self)) is not None:
            return feed.apply(coords, options)
        if (entry := self._constant_endpoint(options)) is not None:
            return self.exe.runtime.matmul(entry, coords)
        if (result := self.spectral_action(coords, options)) is not None:
            return result
        return self.flow.apply(coords, options)

    def _constant_endpoint(self, options):
        if (entry := _constant_matrices.get(self)) is not None:
            duration, rtol, matrix, _ = entry
            if duration == options.duration and rtol <= options.rtol:
                _constant_matrices.move_to_end(self)
                return matrix
        return None

    def spectral_action(self, coords, options):
        if self.static is None or self.layout.dim > self.exe.runtime.eigenbasis_limit:
            return None
        duration = options.duration
        if duration * self.static_norm < _SPECTRAL_WORK_THRESHOLD:
            return None
        return _spectral_basis(self).apply(coords, duration, options.rtol)

    def matrix(self, options):
        if self.modes is not None:
            if self not in _feed_plans:
                prepared = _feed_forward(self.exe, self.layout.dim, self.modes)
                if len(_feed_plans) >= _FEED_CACHE_SIZE:
                    _feed_plans.popitem(last=False)
                _feed_plans[self] = prepared
            _feed_plans.move_to_end(self)
            feed = _feed_plans.get(self)
            return None if feed is None else feed.matrix(options)
        if self.static is None:
            return None
        if (entry := self._constant_endpoint(options)) is not None:
            return entry
        r = self.exe.runtime
        # A *requested* full superoperator gets a dense exponential instead
        # of integrating thousands of basis columns with a sparse stepper.
        basis = lowerer(self.exe).identity(self.layout.dim)
        duration = options.duration
        result = self.spectral_action(basis, options)
        if result is None:
            result = r.expm(r.spmm(self.static, basis), duration)
        # Retain at most one explicitly requested endpoint per generator.
        # A state-only application never pays to construct a dense matrix.
        size = self.layout.dim**2 * (8 if self.exe.fp32 else 16)
        if size <= _CONSTANT_ENDPOINT_BYTES:
            _constant_matrices.pop(self, None)
            used = sum(entry[3] for entry in _constant_matrices.values())
            while used + size > _CONSTANT_ENDPOINT_BYTES:
                used -= _constant_matrices.popitem(last=False)[1][3]
            _constant_matrices[self] = duration, options.rtol, result, size
        return result


@lru_cache(maxsize=2)
def _spectral_basis(plan):
    from .._core import SpectralDensity

    return SpectralDensity(plan.exe.runtime, plan.static, plan.layout.space.dim)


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
        return kernel.core.density(coords, options, self.silent)

    def matrix(self, start, duration, **options):
        if hasattr(self.linear, "matrix"):
            materialized = self.linear.matrix(solver_options(
                self.kernel.exe, start, duration, timed=self.kernel.structure.timed, **options))
            if materialized is not None:
                return materialized
        if self.linear is None and not self.layout.blocks and self.kernel.model.space.dim:
            # The requested output already has d**4 entries. Form a static
            # Liouvillian on its Runtime instead of integrating d**2 columns.
            native = solver_options(self.kernel.exe, start, duration, timed=self.kernel.structure.timed, **options)
            matrix = self.kernel.core.density_matrix(native, self.silent)
            if matrix is not None:
                return matrix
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
