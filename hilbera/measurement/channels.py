"""Numerical preparation and layout checks shared by Kraus operations."""

from functools import reduce
from math import isqrt
from operator import add

from ..algebra.linear import dag
from ..numerics.operator_action import native_actions
from ..numerics.sparse_coordinates import sparse_reader


def trace_preserving(operators, lower, dim, tolerance):
    """Check the Gram sum when it has bounded host coordinates."""
    gram = reduce(add, (dag(k) @ k for k in operators))
    entries = sparse_reader(lower.scalar)(gram._expression)
    if entries is None:
        return None
    return (all(abs(entries.get((i, i), 0) - 1) <= tolerance for i in range(dim)) and
            all(abs(z) <= tolerance for (i, j), z in entries.items() if i != j))


def _block_ranges(layout):
    # Mathematical sectors need not be adjacent in canonical Hilbert coordinates.
    return layout._block_rows if layout.blocks else (range(layout.space.dim),)


def _cross_leaks(runtime, pairs):
    left, right = pairs[0]
    left_width = min(left.rows, isqrt(8192))
    right_width = 8192 // left_width
    for i in range(0, left.rows, left_width):
        rows = min(left_width, left.rows - i)
        for j in range(0, right.rows, right_width):
            cols = min(right_width, right.rows - j)
            total = None
            # Separate products before adding so exactly opposite channels
            # can cancel without an asymmetric fused multiplication.
            for start in range(0, len(pairs), 16):
                terms = [] if total is None else [total]
                for a, b in pairs[start:start + 16]:
                    terms.append(runtime.matmul(a.view(rows, 1, i), b.view(cols, 1, j), False, True))
                total = terms[0] if len(terms) == 1 else runtime.linear(terms, [1] * len(terms))
            if runtime.max_abs(total) != 0:
                return True
    return False


def prepare_kraus(lower, operators, *, source=None, target=None):
    """Prepare a Kraus group, proving a requested blocked output first."""
    prepare = native_actions(lower, columns=operators[0].source.dim)
    actions = tuple(prepare(k._expression) for k in operators)
    if target is not None and target.blocks:
        _check_blocks(source, target, operators, actions, lower)
    return actions


def _check_blocks(source, target, operators, actions, lower):
    source_blocks, target_blocks = tuple(_block_ranges(source)), tuple(_block_ranges(target))
    read = sparse_reader(lower.scalar)
    # A Kraus operator supported on one output block for each input block
    # cannot generate off-block coherences in the first place.
    if all(_single_target(read(k._expression), source_blocks, target_blocks) for k in operators):
        return
    r, input_dim, output_dim = lower.runtime, source.space.dim, target.space.dim
    for columns in source_blocks:
        indices = r.indices([j * input_dim + i for j, i in enumerate(columns)])
        basis = r.place([r.full(len(columns), 1, 1)], [indices], input_dim, len(columns))
        previous = []
        for rows in target_blocks:
            indices = r.indices([row + output_dim * j for j in range(len(columns)) for row in rows])
            width = len(rows) * len(columns)
            active = {}
            for j, k in enumerate(actions):
                block = r.gather(k.apply(r, basis), indices, width, 1)
                if r.max_abs(block) != 0:
                    active[j] = block
            for other in previous:
                pairs = [(a, other[j]) for j, a in active.items() if j in other]
                if pairs and _cross_leaks(r, pairs):
                    raise ValueError("Kraus map produces off-block entries in the target layout")
            if active:
                previous.append(active)


def _single_target(entries, source_blocks, target_blocks):
    if entries is None:
        return False
    target_of = {i: block for block, rows in enumerate(target_blocks) for i in rows}
    return all(len({target_of[i] for i, j in entries if j in columns}) <= 1 for columns in source_blocks)
