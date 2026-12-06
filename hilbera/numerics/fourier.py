"""Use declared finite harmonics, without inferring frequencies from samples."""

from math import tau

import numpy as np
from scipy.sparse import csr_array, kron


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


def evaluate_modes(modes, time):
    return sum((np.exp(1j * ((frequency * time) % tau)) * value for frequency, value in modes.items()))


def operator_modes(expression, lower):
    """Lower an exact Fourier polynomial, or return None for arbitrary time dependence."""
    cache = {}

    def visit(expr):
        if expr not in cache:
            cache[expr] = decompose(expr)
        return cache[expr]

    def decompose(expr):
        if not lower.timed(expr):
            return {0.0: lower(expr)}
        match expr.operation, expr.args:
            case "harmonic", (omega,):
                return {omega: csr_array([[1.0 + 0j]])}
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
                        return product_modes(a, b, lambda x, y: x @ y)
                    if mode == "scale":
                        return product_modes(a, b, lambda x, y: x[0, 0] * y)
                    return product_modes(a, b, lambda x, y: kron(x, y, format="csr"))
            case "reciprocal", (operand,):
                modes = visit(operand)
                if modes is not None and len(modes) == 1:
                    omega, value = next(iter(modes.items()))
                    return {-omega: csr_array([[1 / complex(value[0, 0])]])}
        return None

    return visit(expression)
