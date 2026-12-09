"""Explicit Python views of native canonical numerical coordinates."""
from .. import _core
from ..algebra.spaces import UNIT


def shape(expr):
    return expr.target.dim, expr.source.dim


def permuted_indices(dims, order):
    return _core.basis_permuted_indices(dims, order)


def invert_indices(indices):
    return _core.basis_inverse_indices(indices)


def column_permutation(exe, indices, count):
    return _core.basis_column_permutation(exe.runtime, indices, count)


def tensor_geometry(space, axes):
    return _core.basis_tensor_geometry(space._native, axes)


def ket_permutation(exe, space, axes):
    return _core.basis_ket_permutation(exe.runtime, space._native, axes)


def combination_indices(left, right, direct_sum=False):
    return _core.basis_combination_indices(left._native, right._native, direct_sum)


def combination_permutations(expr):
    left, right = expr.args
    direct_sum = expr.operation != "tensor"
    rows = None if expr.target is UNIT else combination_indices(left.target, right.target, direct_sum)
    columns = None if expr.source is UNIT else combination_indices(left.source, right.source, direct_sum)
    return rows, columns
