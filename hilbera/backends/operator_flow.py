"""Deterministic Liouville-space flows on selected density coordinates."""

from collections import OrderedDict
from functools import cached_property
from math import isfinite, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import LinAlgError, eig, expm, inv
from scipy.sparse import csr_array, eye_array, kron
from scipy.sparse.linalg import expm_multiply

from ..dynamics.backend import interior_bounds
from ..numerics.coordinates import sparse_max_abs
from ..numerics.fourier import accumulate, phase
from ..numerics.operator_space import kraus_action, matrix_from_action


_CHECK_TOL = 1e-12
_CACHE_BYTES = 128 * 1024**2
_CACHE_ENTRIES = 16
_SPARSE_BUDGET = 500_000


def _block(matrix, rows, columns):
    return matrix[rows, :][:, columns]


def _reachable(edges, seeds):
    seen = np.zeros(edges.shape[0], dtype=bool)
    seen[seeds] = True
    todo = list(np.flatnonzero(seen))
    while todo:
        node = todo.pop()
        for neighbor in edges.indices[edges.indptr[node]:edges.indptr[node + 1]]:
            if not seen[neighbor]:
                seen[neighbor] = True
                todo.append(neighbor)
    return seen


def _sparse_size_bound(dimension, modes, recycled):
    """Conservative count of entries built before summing Fourier terms."""
    h, channels = modes
    count = 2 * dimension * sum(value.nnz for value in h.values())
    for channel, recycle in zip(channels, recycled, strict=True):
        counts = tuple(value.nnz for value in channel.values())
        count += sum(counts)**2 if recycle else 0
        if count > _SPARSE_BUDGET:
            break
        loss = sum(min(dimension**2, left * right) for left in counts for right in counts)
        # Tighten the bound using the actual support of C^dag C, still on Hilbert space.
        if loss and count + 2 * dimension * loss > _SPARSE_BUDGET:
            loss = sum((right.conj().T @ left).nnz for left in channel.values() for right in channel.values())
        count += 2 * dimension * loss
        if count > _SPARSE_BUDGET:
            break
    return count


class OperatorFlow:
    """Propagate column-stacked density coordinates in the order of ``indices``.

    ``silent`` contains indices in the declared collapse decomposition.
    Their loss is retained, but their recycling is omitted. Returned maps and
    states are not normalized. ``apply`` also accepts a batch of column vectors.
    """

    def __init__(self, operators, indices, silent=()):
        dim = operators.model.space.dim
        if indices is None:
            self._indices, self._outside = None, None
            self._ordered_full, self._size = True, dim**2
        else:
            indices = np.asarray(indices if isinstance(indices, np.ndarray) else tuple(indices))
            if (indices.ndim != 1 or indices.size == 0 or indices.dtype.kind not in "iu"
                    or np.any(indices >= dim**2) or np.any(indices < 0)
                    or np.unique(indices).size != indices.size):
                raise ValueError("indices must be distinct full density coordinates")
            self._indices = indices.astype(np.intp, copy=True)
            self._outside = np.setdiff1d(np.arange(dim**2), self._indices)
            self._ordered_full = not self._outside.size and np.all(self._indices == np.arange(dim**2))
            self._size = indices.size
        self._operators = operators
        self._cache = OrderedDict()
        self._cache_bytes = 0

        count = len(operators.static_collapse)
        if any(type(i) is not int or not 0 <= i < count for i in silent):
            raise ValueError("silent indices must identify collapse terms of the model")
        self._recycle = tuple(i not in silent for i in range(count))

        modes = operators.modes
        # Block invariance needs a coordinate generator; large full problems can
        # apply the commutator and channels without their Kronecker matrices.
        self._direct = self._ordered_full and (
            modes is None or (dim > 16 and _sparse_size_bound(dim, modes, self._recycle) > _SPARSE_BUDGET)
        )
        self._harmonics = {}
        self._feeds = None
        self._base = None
        if self._direct:
            return
        self._identity = eye_array(dim, dtype=complex, format="csr")
        if modes is None:
            # An arbitrary callback may cancel another term's leakage or
            # non-Hermiticity. Check the complete generator at evaluation time.
            self._prepare_callbacks()
        else:
            modes = self._generator_modes(*modes)
            self._base = modes.pop(0.0, csr_array((self._size, self._size), dtype=complex))
            self._harmonics = {w: g for w, g in modes.items() if g.nnz}
            if self._harmonics:
                self._feeds = self._feed_blocks()
            diagonal = self._base.diagonal()
            self._diagonal = diagonal if self._base.nnz == np.count_nonzero(diagonal) else None

    def _compress(self, generator):
        generator = csr_array(generator)
        if not np.isfinite(generator.data).all():
            raise ValueError("the density generator must be finite")
        if self._ordered_full:
            compressed = generator
        else:
            columns = generator[:, self._indices]
            if self._outside.size and sparse_max_abs(columns[self._outside, :]) > _CHECK_TOL:
                raise ValueError("density coordinate layout is not invariant: generator leakage")
            compressed = columns[self._indices, :]
        compressed.eliminate_zeros()
        return compressed

    def _commutator(self, h):
        return -1j * (kron(self._identity, h, format="csr") - kron(h.T, self._identity, format="csr"))

    def _dissipation(self, left, right_adjoint, recycle):
        # left @ rho @ right_adjoint, with the matching loss from C^dag C.
        loss = right_adjoint @ left
        value = -0.5 * (kron(self._identity, loss, format="csr")
                        + kron(loss.T, self._identity, format="csr"))
        if recycle:
            value += kron(right_adjoint.T, left, format="csr")
        return value

    def _generator_modes(self, h_modes, channels):
        generator = {}
        for frequency, h in h_modes.items():
            accumulate(generator, frequency, self._commutator(h))
        for modes, recycle in zip(channels, self._recycle, strict=True):
            for left_frequency, left in modes.items():
                for right_frequency, right in modes.items():
                    accumulate(generator, left_frequency - right_frequency,
                               self._dissipation(left, right.conj().T, recycle))
        return {frequency: self._compress(g) for frequency, g in generator.items()}

    def _prepare_callbacks(self):
        self._static_generator = self._commutator(self._operators.static_h)
        for c, recycle in zip(self._operators.static_collapse, self._recycle, strict=True):
            if c is not None:
                self._static_generator += self._dissipation(c, c.conj().T, recycle)

    def _callback_generator(self, time):
        generator = self._static_generator
        if self._operators.timed_h:
            generator = generator + self._commutator(self._operators.hamiltonian_increment(time))
        for i, (static, recycle) in enumerate(zip(self._operators.static_collapse, self._recycle, strict=True)):
            if static is None:
                c = self._operators.collapse(i, time)
                generator = generator + self._dissipation(c, c.conj().T, recycle)
        return self._compress(generator)

    def _direct_action(self, coordinates, time):
        h, channels, loss = self._operators.at(time)
        g = -1j * h - 0.5 * loss
        recycled = tuple(c for c, recycle in zip(channels, self._recycle, strict=True) if recycle)

        def action(column):
            rho = column.reshape(h.shape, order="F")
            out = g @ rho + (g.conj() @ rho.T).T + kraus_action(recycled, rho)
            return out.ravel(order="F")

        if coordinates.ndim == 1:
            return action(coordinates)
        return np.column_stack([action(column) for column in coordinates.T])

    def _feed_blocks(self):
        rows, cols = zip(*(g.nonzero() for g in self._harmonics.values()), strict=True)
        # Close targets forward and sources backward under the static graph.
        # If they meet, static evolution can feed a harmonic output back in.
        target = _reachable(self._base.T.tocsr(), np.concatenate(rows))
        source = _reachable(self._base, np.concatenate(cols))
        if np.any(target & source):
            return None
        target, source = np.flatnonzero(target), np.flatnonzero(source)
        a = _block(self._base, target, target)
        d = _block(self._base, source, source)
        return target, source, a, d

    def _cached(self, key):
        value = self._cache.get(key)
        if value is not None:
            self._cache.move_to_end(key)
        return value

    def _remember(self, key, value):
        value.flags.writeable = False
        if value.nbytes <= _CACHE_BYTES:
            while (self._cache_bytes + value.nbytes > _CACHE_BYTES
                   or len(self._cache) >= _CACHE_ENTRIES):
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
            self._cache[key] = value
            self._cache_bytes += value.nbytes
        return value

    def _base_matrix(self, duration):
        key = ("base", duration)
        value = self._cached(key)
        if value is None:
            if self._diagonal is not None:
                value = np.diag(np.exp(duration * self._diagonal))
            else:
                generator = self._base.toarray()
                generator *= duration
                value = expm(generator)
            self._remember(key, value)
        return value

    def _base_apply(self, coords, duration):
        cached = self._cached(("base", duration))
        if cached is not None:
            return cached @ coords
        if self._diagonal is not None:
            decay = np.exp(duration * self._diagonal)
            return decay * coords if coords.ndim == 1 else decay[:, None] * coords
        scaled = duration * self._base
        if self._size > 256 and np.max(np.asarray(abs(scaled).sum(axis=0))) <= 32:
            return expm_multiply(scaled, coords)
        if self._spectrum is not None:
            values, vectors, inverse = self._spectrum
            factors = np.exp(duration * values)
            return vectors @ ((factors if coords.ndim == 1 else factors[:, None]) * (inverse @ coords))
        if self._size > 2048:
            return expm_multiply(scaled, coords)
        return self._base_matrix(duration) @ coords

    @cached_property
    def _spectrum(self):
        # Reuse a well-conditioned spectral basis for long waits with many
        # different durations. Fall back for defective or large generators.
        if self._size > 2048:
            return None
        values, vectors = eig(self._base.toarray())
        try:
            inverse = inv(vectors)
        except LinAlgError:
            return None
        condition = np.linalg.norm(vectors, 1) * np.linalg.norm(inverse, 1)
        return (values, vectors, inverse) if condition < 1e6 else None

    def _transfers(self, start, duration):
        target, source, a, d = self._feeds
        split, size = target.size, target.size + source.size
        for frequency, g in self._harmonics.items():
            key = ("feed", frequency, duration)
            transfer = self._cached(key)
            if transfer is None:
                # The upper right block integrates the forcing with elapsed-time
                # phase, even when the shifted source and target spectra coincide.
                generator = np.zeros((size, size), dtype=complex)
                generator[:split, :split] = a.toarray()
                generator[:split, split:] = _block(g, target, source).toarray()
                generator[split:, split:] = d.toarray()
                generator *= duration
                diagonal = np.arange(split, size)
                generator[diagonal, diagonal] += 1j * (frequency * duration)
                transfer = expm(generator)[:split, split:].copy()
                self._remember(key, transfer)
            yield target, source, phase(frequency, start), transfer

    def _integrate(self, coords, start, duration, rtol, atol, max_step):
        stop = start + duration
        left, right = interior_bounds(start, stop)
        shape = coords.shape
        if self._harmonics:
            # Avoid stepping over a full oscillation even if sampled slopes
            # would happen to be similar at the solver's trial points.
            max_step = min(max_step, (tau / 8) / max(map(abs, self._harmonics)))
        elif self._direct and self._operators.modes is not None:
            h, channels = self._operators.modes
            fastest_h = max(map(abs, h), default=0)
            fastest_l = max((max(m) - min(m) for m in channels), default=0)
            if fastest := max(fastest_h, fastest_l):
                max_step = min(max_step, (tau / 8) / fastest)

        def rhs(elapsed, flat):
            time = float(min(max(start + elapsed, left), right))
            value = flat.reshape(shape)
            if self._direct:
                return self._direct_action(value, time).ravel()
            if self._base is None:
                return (self._callback_generator(time) @ value).ravel()
            out = self._base @ value
            for frequency, g in self._harmonics.items():
                out += phase(frequency, time) * (g @ value)
            return out.ravel()

        result = solve_ivp(rhs, (0, duration), coords.ravel(), method="DOP853", t_eval=[duration],
                           rtol=rtol, atol=atol, max_step=max_step)
        if not result.success:
            raise RuntimeError(f"operator evolution failed: {result.message}")
        return result.y[:, -1].reshape(shape)

    @staticmethod
    def _options(start, duration, rtol, atol, max_step):
        start, duration = float(start), float(duration)
        max_step = np.inf if max_step is None else float(max_step)
        if (not isfinite(start) or not isfinite(duration) or duration < 0 or not isfinite(start + duration)
                or (duration and start + duration <= start)):
            raise ValueError("start and duration must give a finite, forward interval")
        if not (isfinite(rtol) and rtol > 0 and isfinite(atol) and atol > 0 and max_step > 0):
            raise ValueError("solver tolerances and max_step must be positive")
        return start, duration, (rtol, atol, max_step)

    @property
    def _exact(self):
        return self._base is not None and (not self._harmonics or self._feeds is not None)

    def matrix(self, start, duration, *, rtol, atol, max_step):
        """Return the dense endpoint map on the selected coordinates (read-only)."""
        start, duration, options = self._options(start, duration, rtol, atol, max_step)
        if duration == 0:
            value = np.eye(self._size, dtype=complex)
            value.flags.writeable = False
            return value
        if self._exact:
            value = self._base_matrix(duration)
            if not self._harmonics:
                return value
            value = value.copy()
            for target, source, phase, transfer in self._transfers(start, duration):
                value[np.ix_(target, source)] += phase * transfer
            value.flags.writeable = False
            return value

        key = ("ivp", start, duration, *options)
        cached = self._cached(key)
        if cached is not None:
            return cached
        value = matrix_from_action(lambda coords: self._integrate(coords, start, duration, *options), self._size)
        return self._remember(key, value)

    def apply(self, coords, start, duration, *, rtol, atol, max_step):
        """Return the endpoint of one vector or a batch of column vectors."""
        start, duration, options = self._options(start, duration, rtol, atol, max_step)
        coords = np.asarray(coords, dtype=complex)
        if coords.ndim not in (1, 2) or coords.shape[0] != self._size:
            raise ValueError("coords must have one row per selected density coordinate")
        if duration == 0 or not coords.size:
            return coords.copy()
        if self._exact:
            result = self._base_apply(coords, duration)
            if self._harmonics:
                for target, source, phase, transfer in self._transfers(start, duration):
                    result[target] += phase * (transfer @ coords[source])
            return result
        cached = self._cached(("ivp", start, duration, *options))
        return cached @ coords if cached is not None else self._integrate(coords, start, duration, *options)
