"""Factor timed operators into scalar coefficients and constant operators."""

from fractions import Fraction
from functools import cache
from math import gcd, inf, lcm, tau

from ..algebra.space_base import UNIT
from ..algebra.expression import Expression, expression_timed, scalar_modes
from ..algebra.linear import dag, from_node
from ..algebra.placement import resolve_ambient


_ONE = Expression("scalar", (1 + 0j,), UNIT, UNIT)


def _zero(term):
    return Expression("zero", (), term.source, term.target)


def operator_terms(expression, *, separate_summands=False, separate_time=True):
    """Return (scalar expression, constant linear expression) pairs.

    Multiplication distributes without changing operator order. A direct sum
    distributes into zero-extended terms, not tensor identity extensions.
    For tensor-support analysis, separate_time=False keeps products intact.
    """
    timed, scalar_order = {}, {}

    @cache
    def visit(expr):
        # Keep an explicit scalar in the coefficient program. Even a constant
        # weight would otherwise hide a dense matrix or a local action.
        if expr.operation == "scale":
            coefficient, term = expr.args
            return tuple((product(coefficient, c), op) for c, op in visit(term))
        split = separate_summands and expr.operation in ("add", "dag", "lift")
        if not split and (not separate_time or not expression_timed(expr, memo=timed)):
            return ((_ONE, expr),)
        match expr.operation, expr.args:
            case "add", (a, b):
                terms = (*visit(a), *visit(b))
                # Distinct local supports in the same channel are separate
                # linear actions, even when their scalar coefficients agree.
                return shared_actions(terms) if split else grouped(terms)
            case "dag", (term,):
                return tuple((_ONE if c is _ONE else adjoint(c), adjoint(op)) for c, op in visit(term))
            case "compose" | "tensor", (a, b):
                return combine(visit(a), visit(b), expr)
            case "lift", (a, axes):
                return tuple((c, lift(op, axes, expr.source)) for c, op in visit(a))
            case "sum" | "stack_kets" | "stack_bras", (a, b):
                left = [(c, Expression(expr.operation, (term, _zero(b)), expr.source, expr.target))
                        for c, term in visit(a)]
                right = [(c, Expression(expr.operation, (_zero(a), term), expr.source, expr.target))
                         for c, term in visit(b)]
                return grouped(left + right)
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

    @cache
    def adjoint(node):
        return dag(from_node(node))._expression

    @cache
    def lift(op, axes, space):
        return Expression("lift", (op, axes), space, space)

    def shared_actions(terms):
        # The same bound amplitude can occur through many paths in an additive
        # DAG. Accumulate its coefficient once; different sites have different
        # operator nodes, even when their matrices happen to coincide.
        weights = {}
        for coefficient, op in terms:
            if op in weights:
                coefficient = Expression("add", (weights[op], coefficient), UNIT, UNIT)
            weights[op] = coefficient
        return tuple((c, op) for op, c in weights.items())

    @cache
    def factors(node):
        if node is _ONE:
            return ()
        if node.operation == "mul":
            return factors(node.args[0]) + factors(node.args[1])
        scalar_order.setdefault(node, len(scalar_order))
        return (node,)

    @cache
    def multiplication(operands):
        if not operands:
            return _ONE
        if len(operands) == 1:
            return operands[0]
        i = len(operands) // 2
        return Expression("mul", (multiplication(operands[:i]), multiplication(operands[i:])), UNIT, UNIT)

    def product(a, b):
        # Scalars commute. Combine identical coefficient products, keeping
        # the order of the noncommuting matrix factors in each contribution.
        return multiplication(tuple(sorted(factors(a) + factors(b), key=scalar_order.__getitem__)))

    def grouped(terms):
        by_scalar = {}
        for coefficient, matrix in terms:
            if coefficient in by_scalar:
                matrix = Expression("add", (by_scalar[coefficient], matrix), matrix.source, matrix.target)
            by_scalar[coefficient] = matrix
        return tuple(by_scalar.items())

    def combine(a, b, expr):
        return grouped((product(ca, cb), Expression(expr.operation, (left, right), expr.source, expr.target))
                       for ca, left in a for cb, right in b)

    return visit(resolve_ambient(expression))


def linear_summands(expression):
    """Split coherent terms by additive structure without distributing products."""
    for c, op in operator_terms(expression, separate_summands=True, separate_time=False):
        yield op if c is _ONE else Expression("scale", (c, op), op.source, op.target)


def mode_terms(terms, *, resolve=None, arithmetic=None):
    """The exact frequencies and constant terms; never sample an unknown function."""
    by_frequency = {}
    for coefficient, operator in terms:
        modes = scalar_modes(coefficient, resolve=resolve, arithmetic=arithmetic)
        if modes is None:
            return None
        for frequency, weight in modes.items():
            if weight:
                by_frequency.setdefault(frequency, []).append((weight, operator))
    return by_frequency


def coefficient_matrices(modes, lower):
    """Assemble each matrix coefficient from its constant operator terms."""
    return {frequency: lower.runtime.linear([lower(op) for _, op in terms], [c for c, _ in terms])
            for frequency, terms in modes.items()}


def operator_modes(expression, lower):
    """Lower the finite Fourier coefficients of an operator expression."""
    def coordinate_modes(expr):
        if not expression_timed(expr):
            return {Fraction(0): lower.scalar(expr)}
        return None

    modes = mode_terms(operator_terms(expression), resolve=coordinate_modes)
    return None if modes is None else coefficient_matrices(modes, lower)


def period(frequencies):
    nonzero = [abs(Fraction(w)) for w in frequencies if w]
    if not nonzero:
        return inf
    denominator = lcm(*(w.denominator for w in nonzero))
    numerator = gcd(*(w.numerator * (denominator // w.denominator) for w in nonzero))
    fundamental = float(Fraction(numerator, denominator))
    return tau / fundamental if fundamental else inf
