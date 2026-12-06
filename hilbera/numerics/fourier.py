"""Factor timed operators into scalar coefficients and constant operators."""

from fractions import Fraction
from functools import cache
from math import gcd, inf, lcm, tau

from ..algebra.expression import Expression, expression_timed, scalar_modes
from ..algebra.linear import dag, from_node
from ..algebra.placement import resolve_ambient


_ONE = Expression("scalar", (1 + 0j,), None, None)


def _zero(term):
    return Expression("zero", (), term.source, term.target)


def operator_terms(expression):
    """Return (scalar expression, constant linear expression) pairs.

    Multiplication distributes without changing operator order. A direct sum
    distributes into zero-extended terms, not tensor identity extensions.
    """
    timed = {}

    @cache
    def visit(expr):
        if not expression_timed(expr, memo=timed):
            return ((_ONE, expr),)
        match expr.operation, expr.args:
            case "add", (a, b):
                return visit(a) + visit(b)
            case "scale", (coefficient, term):
                return tuple((product(coefficient, c), op) for c, op in visit(term))
            case "dag", (term,):
                return tuple((dag(from_node(c)).expression, dag(from_node(op)).expression)
                             for c, op in visit(term))
            case "compose" | "tensor", (a, b):
                return combine(visit(a), visit(b), expr)
            case "lift", (a, axes):
                return tuple((c, Expression("lift", (op, axes), expr.source, expr.target)) for c, op in visit(a))
            case "sum" | "stack_kets" | "stack_bras", (a, b):
                return tuple((c, Expression(expr.operation, pair, expr.source, expr.target))
                             for operand, first in ((a, True), (b, False)) for c, term in visit(operand)
                             for pair in ((term, _zero(b)) if first else (_zero(a), term),))
            case "power", (a, exponent):
                result, terms = None, visit(a)
                product_node = Expression("compose", (), expr.source, expr.target)
                while exponent:
                    if exponent & 1:
                        result = terms if result is None else combine(result, terms, product_node)
                    exponent >>= 1
                    if exponent:
                        terms = combine(terms, terms, product_node)
                return result
        raise ValueError(f"cannot separate time dependence of {expr.operation!r}")

    def product(a, b):
        if a is _ONE:
            return b
        if b is _ONE:
            return a
        return Expression("mul", (a, b), None, None)

    def combine(a, b, expr):
        return tuple((product(ca, cb), Expression(expr.operation, (left, right), expr.source, expr.target))
                     for ca, left in a for cb, right in b)

    return visit(resolve_ambient(expression))


def mode_terms(terms, *, resolve=None):
    """The exact frequencies and constant terms; never sample an unknown function."""
    by_frequency = {}
    for coefficient, operator in terms:
        modes = scalar_modes(coefficient, resolve=resolve)
        if modes is None:
            return None
        for frequency, weight in modes.items():
            if weight:
                by_frequency.setdefault(frequency, []).append((weight, operator))
    return by_frequency


def operator_modes(expression, lower):
    """Lower finite Fourier coefficients without selecting a matrix representation."""
    def coordinate_modes(expr):
        if not expression_timed(expr):
            return {Fraction(0): lower.scalar(expr)}
        return None

    modes = mode_terms(operator_terms(expression), resolve=coordinate_modes)
    return None if modes is None else {
        frequency: lower.runtime.linear([lower(op) for _, op in terms], [c for c, _ in terms])
        for frequency, terms in modes.items()
    }


def period(frequencies):
    nonzero = [abs(Fraction(w)) for w in frequencies if w]
    if not nonzero:
        return inf
    denominator = lcm(*(w.denominator for w in nonzero))
    numerator = gcd(*(w.numerator * (denominator // w.denominator) for w in nonzero))
    fundamental = float(Fraction(numerator, denominator))
    return tau / fundamental if fundamental else inf
