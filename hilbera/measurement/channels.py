"""Numerical preparation shared by Kraus operations."""

from functools import reduce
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



def prepare_kraus(lower, operators):
    """Prepare full mathematical Kraus amplitudes through the shared lowerer."""
    prepare = native_actions(lower, columns=operators[0].source.dim)
    return tuple(prepare(k._expression) for k in operators)
