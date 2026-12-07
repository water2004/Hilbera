"""Prepare native actions without expanding spectator identities."""

from functools import cache

from ..algebra.expression import is_endomorphism
from ..algebra.placement import local_terms
from ..algebra.spaces import factors
from ..numerics.lowering import _device_sparse, _number_bytes, lowerer
from ..numerics.operator_space import ket_permutation
from ..numerics.sparse_coordinates import adjoint, csr_entries, sparse_reader


DENSE_DIM = 96


def sparse_action(exe, dim, entries):
    from .._core import OperatorAction

    runtime = exe.runtime
    forward = runtime.sparse(dim, dim, *csr_entries(dim, entries))
    reverse = runtime.sparse(dim, dim, *csr_entries(dim, adjoint(entries)))
    if all(i == j for i, j in entries):
        rates = runtime.upload(dim, 1, _number_bytes(entries.get((i, i), 0) for i in range(dim)))
        return OperatorAction(forward, reverse, rates)
    return OperatorAction(forward, reverse)


def native_actions(exe):
    from .._core import OperatorAction

    lower = lowerer(exe)
    entries = sparse_reader(lower.scalar)

    @cache
    def prepare(expr):
        d = expr.source.dim
        if expr.operation == "csr":
            data = entries(expr)
            if data is not None and all(i == j for i, j in data):
                return sparse_action(exe, d, data)
            return OperatorAction(_device_sparse(exe, expr, False), _device_sparse(exe, expr, True))
        if d <= DENSE_DIM or expr.operation in ("array", "buffer"):
            return OperatorAction(lower(expr))

        local = local_terms(expr.source, (expr,), ())
        if local is not None:
            axes, _, (inner,), _ = local
            count = len(factors(expr.source))
            if axes == tuple(range(count - len(axes), count)):
                return OperatorAction(prepare(inner), d // inner.source.dim)
            gather, restore, _, rest = ket_permutation(exe, expr.source, axes)
            return OperatorAction(prepare(inner), rest, gather, restore)

        match expr.operation, expr.args:
            case "tensor", (left, right) if is_endomorphism(left) and is_endomorphism(right):
                return OperatorAction(prepare(left), prepare(right))
            case "compose", (left, right) if is_endomorphism(left) and is_endomorphism(right):
                coordinates = entries(expr)
                if coordinates is None:
                    return OperatorAction.compose(prepare(left), prepare(right))
            case _:
                coordinates = entries(expr)

        if coordinates is not None:
            if d <= 384 and 4 * len(coordinates) > d * d:
                return OperatorAction(lower(expr))
            return sparse_action(exe, d, coordinates)
        if d <= 384:
            return OperatorAction(lower(expr))
        raise ValueError("operator has no bounded numerical action; retain its tensor or sparse structure")

    return prepare
