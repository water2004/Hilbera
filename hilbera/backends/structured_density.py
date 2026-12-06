"""Prepare bounded sparse generators from provable Fourier structure."""

from array import array
from cmath import exp
from math import sin

from ..numerics.fourier import period


_ENTRY_BUDGET = 350_000


def _entries(exe, value):
    # Only immutable coefficients are inspected at preparation, never a state.
    data = array("f" if exe.fp32 else "d")
    data.frombytes(exe.runtime.download(value))
    return [(i % value.rows, i // value.rows, complex(re, im))
            for i, (re, im) in enumerate(zip(data[::2], data[1::2], strict=True)) if re or im]


def _coefficients(kernel, layout, silent):
    dim = layout.space.dim
    r = kernel.exe.runtime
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

    def drift(w, entries, left, right):
        if not reserve(2 * dim * len(entries)):
            return False
        out = modes.setdefault(w, {})
        for row, col, value in entries:
            for i in range(0, dim**2, dim):
                add(out, row + i, col + i, left * value)
            for i in range(dim):
                add(out, i + col * dim, i + row * dim, right * value)
        return True

    for w, h in groups[0].items():
        if not drift(w, _entries(kernel.exe, h), -1j, 1j):
            return None
    for i, group in enumerate(groups[1:]):
        terms = tuple((w, c, _entries(kernel.exe, c)) for w, c in group.items())
        for w, a, left in terms:
            for v, b, right in terms:
                frequency = w - v
                if i not in silent and not reserve(len(left) * len(right)):
                    return None
                loss = r.matmul(b, a, True, False)
                if not drift(frequency, _entries(kernel.exe, loss), -0.5, -0.5):
                    return None
                if i not in silent:
                    out = modes[frequency]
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
            elif abs(value) > max(1e-12, 16 * kernel.exe.epsilon * min(1, abs(value))):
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
        factors = [duration if w == 0 else exp(1j * w * (start + duration / 2)) * (2 * sin(w * duration / 2) / w)
                   for w, _ in self.modes]
        rates = r.linear([a for _, a in self.modes], factors)
        return r.diagonal_exp(rates, coords, 1)


def prepare_structured(kernel, layout, silent):
    """Pick a bounded dense, diagonal, or CSR representation of known modes."""
    from .._core import LinearFlow, SparseFlow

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
    return SparseFlow(r, operators)
