"""Deterministic Liouville-space flows on selected density coordinates."""

from collections import OrderedDict
from functools import cached_property
from math import isfinite, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import LinAlgError, eig, expm, inv
from scipy.sparse import csr_array, eye_array, kron
from scipy.sparse.linalg import expm_multiply

from ..dynamics.model import Dynamics
from ..numerics.coordinates import Lowerer
from ..numerics.fourier import operator_modes


_CHECK_TOL = 1e-12
_CACHE_BYTES = 128 * 1024**2
_CACHE_ENTRIES = 16


def _accumulate(modes, frequency, matrix):
    modes[frequency] = modes[frequency] + matrix if frequency in modes else matrix


def _max_abs(matrix):
    return np.max(np.abs(matrix.data), initial=0.0)


def _require_hermitian(a, adjoint):
    if _max_abs(a - adjoint) > _CHECK_TOL * (1 + max(_max_abs(a), _max_abs(adjoint))):
        raise ValueError("the total Hamiltonian must be Hermitian")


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


def _phase(frequency, time):
    return np.exp(1j * ((frequency * time) % tau))


class OperatorFlow:
    """Propagate column-stacked density coordinates in the order of ``indices``.

    ``silent`` contains collapse expressions from the model, matched by identity.
    Their loss is retained, but their recycling is omitted. Returned maps and
    states are not normalized. ``apply`` also accepts a batch of column vectors.
    """

    def __init__(self, model: Dynamics, indices, silent=()):
        dim = model.space.dim
        indices = np.asarray(indices if isinstance(indices, np.ndarray) else tuple(indices))
        if (indices.ndim != 1 or indices.size == 0 or indices.dtype.kind not in "iu"
                or np.any(indices >= dim**2) or np.any(indices < 0)
                or np.unique(indices).size != indices.size):
            raise ValueError("indices must be distinct full density coordinates")
        self._indices = indices.astype(np.intp, copy=True)
        self._outside = np.setdiff1d(np.arange(dim**2), self._indices)
        self._ordered_full = not self._outside.size and np.all(self._indices == np.arange(dim**2))
        self._size = indices.size
        self._identity = eye_array(dim, dtype=complex, format="csr")
        self._lower = Lowerer()
        self._cache = OrderedDict()
        self._cache_bytes = 0

        silent = tuple(silent)
        if any(not any(expr is collapse for collapse in model.collapse_terms) for expr in silent):
            raise ValueError("silent expressions must be collapse terms of the model")
        self._coherent = model.coherent_terms
        self._channels = tuple((expr, not any(expr is item for item in silent))
                               for expr in model.collapse_terms)

        modes = self._generator_modes()
        self._harmonics = {}
        self._feeds = None
        if modes is None:
            # An arbitrary callback may cancel another term's leakage or
            # non-Hermiticity. Check the complete generator at evaluation time.
            self._prepare_callbacks()
            self._base = None
        else:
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
            if self._outside.size and _max_abs(columns[self._outside, :]) > _CHECK_TOL:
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

    def _generator_modes(self):
        h_modes = {}
        for expr in self._coherent:
            modes = operator_modes(expr, self._lower)
            if modes is None:
                return None
            for frequency, h in modes.items():
                _accumulate(h_modes, frequency, h)
        channels = []
        for expr, recycle in self._channels:
            modes = operator_modes(expr, self._lower)
            if modes is None:
                return None
            channels.append((modes, recycle))

        zero = csr_array(self._identity.shape, dtype=complex)
        generator = {}
        for frequency, h in h_modes.items():
            _require_hermitian(h, h_modes.get(-frequency, zero).conj().T)
            _accumulate(generator, frequency, self._commutator(h))
        for modes, recycle in channels:
            for left_frequency, left in modes.items():
                for right_frequency, right in modes.items():
                    _accumulate(generator, left_frequency - right_frequency,
                                self._dissipation(left, right.conj().T, recycle))
        return {frequency: self._compress(g) for frequency, g in generator.items()}

    def _prepare_callbacks(self):
        zero = csr_array(self._identity.shape, dtype=complex)
        self._timed_h = tuple(expr for expr in self._coherent if self._lower.timed(expr))
        self._static_h = sum((self._lower(expr) for expr in self._coherent
                             if not self._lower.timed(expr)), zero)
        if not self._timed_h:
            _require_hermitian(self._static_h, self._static_h.conj().T)
        self._timed_channels = tuple((expr, recycle) for expr, recycle in self._channels
                                     if self._lower.timed(expr))
        self._static_generator = self._commutator(self._static_h)
        for expr, recycle in self._channels:
            if not self._lower.timed(expr):
                c = self._lower(expr)
                self._static_generator += self._dissipation(c, c.conj().T, recycle)

    def _callback_generator(self, time):
        generator = self._static_generator
        if self._timed_h:
            extra = sum(self._lower(expr, time) for expr in self._timed_h)
            h = self._static_h + extra
            _require_hermitian(h, h.conj().T)
            generator = generator + self._commutator(extra)
        for expr, recycle in self._timed_channels:
            c = self._lower(expr, time)
            generator = generator + self._dissipation(c, c.conj().T, recycle)
        return self._compress(generator)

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
            yield target, source, _phase(frequency, start), transfer

    def _integrate(self, coords, start, duration, rtol, atol, max_step):
        stop = start + duration
        left, right = np.nextafter(start, stop), np.nextafter(stop, start)
        shape = coords.shape
        if self._harmonics:
            # Avoid stepping over a full oscillation even if sampled slopes
            # would happen to be similar at the solver's trial points.
            max_step = min(max_step, (tau / 8) / max(map(abs, self._harmonics)))

        def rhs(elapsed, flat):
            time = start + elapsed
            if left <= right:
                time = float(min(max(time, left), right))
            value = flat.reshape(shape)
            if self._base is None:
                return (self._callback_generator(time) @ value).ravel()
            out = self._base @ value
            for frequency, g in self._harmonics.items():
                out += _phase(frequency, time) * (g @ value)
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
        if not isfinite(start) or not isfinite(duration) or duration < 0 or not isfinite(start + duration):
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
        value = np.empty((self._size, self._size), dtype=complex)
        # Bound the solver workspace rather than integrating N^2 variables at once.
        batch = max(1, 8192 // self._size)
        for first in range(0, self._size, batch):
            last = min(first + batch, self._size)
            basis = np.zeros((self._size, last - first), dtype=complex)
            basis[np.arange(first, last), np.arange(last - first)] = 1
            value[:, first:last] = self._integrate(basis, start, duration, *options)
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
