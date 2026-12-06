"""Use declared finite harmonics, without inferring frequencies from samples."""

from fractions import Fraction
from math import tau
from operator import matmul

import numpy as np
from scipy.sparse import block_diag, csr_array, hstack, kron, vstack

from ..algebra.placement import resolve_ambient
from .coordinates import lift_coordinates


def accumulate(modes, frequency, value):
    modes[frequency] = modes[frequency] + value if frequency in modes else value


def product_modes(a, b, operation):
    result = {}
    for w_a, value_a in a.items():
        for w_b, value_b in b.items():
            accumulate(result, w_a + w_b, operation(value_a, value_b))
    return result


def adjoint_modes(modes):
    return {-frequency: coefficient.conj().T for frequency, coefficient in modes.items()}


def phase(frequency, time):
    return np.exp(1j * ((frequency * time) % tau))


def evaluate_modes(modes, time):
    return sum(phase(frequency, time) * value for frequency, value in modes.items())


def _join_modes(a, b, left, right, operation):
    zero_a = csr_array((1 if left.target is None else left.target.dim,
                        1 if left.source is None else left.source.dim), dtype=complex)
    zero_b = csr_array((1 if right.target is None else right.target.dim,
                        1 if right.source is None else right.source.dim), dtype=complex)
    return {w: operation((a.get(w, zero_a), b.get(w, zero_b)), format="csr") for w in a.keys() | b.keys()}


def operator_modes(expression, lower):
    """Lower an exact Fourier polynomial, or return None for arbitrary time dependence."""
    cache = {}

    def visit(expr):
        if expr not in cache:
            cache[expr] = decompose(expr)
        return cache[expr]

    def decompose(expr):
        if not lower.timed(expr):
            return {0: lower(expr)}
        match expr.operation, expr.args:
            case "harmonic", (omega,):
                # Preserve the declared float exactly so frequency sums are associative.
                return {Fraction(omega): csr_array([[1.0 + 0j]])}
            case "lift", (local, axes):
                modes = visit(local)
                if modes is not None:
                    return {w: lift_coordinates(a, expr.source, axes) for w, a in modes.items()}
            case "dag", (operand,):
                modes = visit(operand)
                return None if modes is None else adjoint_modes(modes)
            case "add", (left, right):
                a, b = visit(left), visit(right)
                if a is not None and b is not None:
                    result = dict(a)
                    for omega, value in b.items():
                        accumulate(result, omega, value)
                    return result
            case mode, (left, right) if mode in ("compose", "scale", "tensor"):
                a, b = visit(left), visit(right)
                if a is not None and b is not None:
                    if mode == "compose":
                        return product_modes(a, b, matmul)
                    if mode == "scale":
                        return product_modes(a, b, lambda x, y: x[0, 0] * y)
                    return product_modes(a, b, lambda x, y: kron(x, y, format="csr"))
            case mode, (left, right) if mode in ("sum", "stack_kets", "stack_bras"):
                a, b = visit(left), visit(right)
                if a is not None and b is not None:
                    operation = {"sum": block_diag, "stack_kets": vstack, "stack_bras": hstack}[mode]
                    return _join_modes(a, b, left, right, operation)
            case "power", (operand, exponent):
                base = visit(operand)
                if base is not None:
                    result = None
                    while exponent:
                        if exponent % 2:
                            result = base if result is None else product_modes(result, base, matmul)
                        exponent //= 2
                        if exponent:
                            base = product_modes(base, base, matmul)
                    return result
            case "reciprocal", (operand,):
                modes = visit(operand)
                if modes is not None:
                    nonzero = [(w, complex(a[0, 0])) for w, a in modes.items() if a[0, 0] != 0]
                    if not nonzero:
                        raise ZeroDivisionError("complex division by zero")
                    if len(nonzero) == 1:
                        omega, value = nonzero[0]
                        return {-omega: csr_array([[1 / value]])}
        return None

    return visit(resolve_ambient(expression))
