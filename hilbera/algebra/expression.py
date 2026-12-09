"""Immutable typed expression nodes."""

from __future__ import annotations

import cmath
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction
from functools import cache
from math import isfinite
from numbers import Number, Real
from operator import add, mul, neg, pow, truediv
from struct import pack
from threading import Lock
from typing import TYPE_CHECKING

from .space_base import UNIT

if TYPE_CHECKING:
    from .spaces import Space


class _Ambient(Enum):
    REQUIRED = "tensor context required"


OPEN = _Ambient.REQUIRED
_symbol_lock = Lock()


@dataclass(frozen=True, slots=True)
class _Operand:
    # Declarations use this token without retaining previous numerical storage.
    symbol: object = field(default_factory=object)
    occurrence: tuple | None = None


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Expression:
    """UNIT is the scalar tensor unit; OPEN means that a mathematical context is missing."""

    operation: str
    args: tuple
    source: Space | _Ambient
    target: Space | _Ambient
    # A concrete map can supply its own endpoints for context-free inspection.
    # Open expressions never acquire an endpoint from an unfinished subtree.
    scoped: bool = False
    _operand: _Operand | None = field(default=None, repr=False, kw_only=True)

    @property
    def operand(self):
        """Stable symbol for this amplitude, allocated only for binding or selection."""
        if self._operand is None:
            with _symbol_lock:
                if self._operand is None:
                    object.__setattr__(self, "_operand", _Operand())
        return self._operand

    def as_placement(self, original, occurrence):
        alias = _Operand(original.operand.symbol, occurrence)
        return replace(self, scoped=True, _operand=alias)

    def with_scope(self):
        if self.source is OPEN:
            raise ValueError("an open expression has no endpoints to declare")
        return self if self.scoped else replace(self, scoped=True)

    def __setstate__(self, state):
        # Symbolic models predate endpoint hints. Earlier open nodes stored
        # an inherited flag, whose operand scopes are still in the graph.
        operation, args, source, target, *hint = state
        for name, value in (("operation", operation), ("args", args), ("source", source),
                            ("target", target), ("scoped", source is not OPEN and bool(hint and hint[0])),
                            ("_operand", hint[1] if len(hint) > 1 else None)):
            object.__setattr__(self, name, value)


def is_endomorphism(expr: Expression) -> bool:
    return expr.source is not OPEN and expr.source == expr.target


ScalarCallback = Callable[[float], Number]
ScalarInstruction = tuple[str, tuple[int, ...], complex | ScalarCallback]
ScalarModes = dict[Fraction, complex]


class UnsupportedScalarExpression(ValueError):
    """A scalar that cannot be compiled without a coordinate resolver."""


def expression_timed(expr: Expression, *, memo: dict[Expression, bool] | None = None) -> bool:
    """Test structural time dependence, without evaluating any expression."""
    if memo is None:
        memo = {}
    if expr not in memo:
        if expr.operation == "zero" or (expr.operation == "power" and expr.args[1] == 0):
            memo[expr] = False
        else:
            memo[expr] = expr.operation in ("time", "harmonic") or any(
                expression_timed(arg, memo=memo) for arg in expr.args if isinstance(arg, Expression)
            )
    return memo[expr]


def expression_has_callback(expr: Expression) -> bool:
    """Identify input whose values can change without a new expression."""
    seen, pending = set(), [expr]
    while pending:
        node = pending.pop()
        if node in seen or node.operation == "zero" or (node.operation == "power" and node.args[1] == 0):
            continue
        seen.add(node)
        if node.operation == "time" and node.args:
            return True
        pending.extend(arg for arg in node.args if isinstance(arg, Expression))
    return False


def number(value) -> complex:
    if not isinstance(value, Number) or isinstance(value, bool):
        raise TypeError("a scalar coefficient must be numeric")
    value = complex(value)
    if not (isfinite(value.real) and isfinite(value.imag)):
        raise ValueError("scalar coefficient must be finite")
    return value


def scalar_program(expr: Expression) -> list[ScalarInstruction]:
    """Compile a scalar Expression to a register program with its result last."""
    instructions, _ = scalar_programs((expr,))
    return instructions


def scalar_programs(
    expressions: Iterable[Expression], *,
    resolve: Callable[[Expression], complex | ScalarCallback | Expression] | None = None,
) -> tuple[list[ScalarInstruction], tuple[int, ...]]:
    """Compile multiple scalars with shared registers and return their result IDs.

    Registers are zero-based instruction indices, and operands always precede
    their users. Leaves are const, time, and callback; add, mul, div, and pow
    are binary, and neg, conj, exp, sin, cos, sqrt, log, and abs are unary.
    Payloads are complex constants, the original callback, or 0j otherwise.

    An optional preparation-time resolver supplies a constant, expression, or
    callback for a coordinate-derived scalar (e.g. a bra-ket product). Without it such a
    node raises ValueError. The compiler does not invoke time callbacks.
    """
    instructions: list[ScalarInstruction] = []
    registers = {}
    seen = {}

    def emit(opcode, operands=(), payload=0j, *, key=None):
        signature = opcode, operands, key
        if signature not in registers:
            registers[signature] = len(instructions)
            instructions.append((opcode, operands, payload))
        return registers[signature]

    def literal(value):
        value = complex(value)
        # Signed zeros can select different branches of log and sqrt.
        return emit("const", payload=value, key=pack("dd", value.real, value.imag))

    def visit(expr):
        if expr.source is not UNIT or expr.target is not UNIT:
            raise TypeError("scalar_program requires scalar expressions")
        if expr in seen:
            return seen[expr]
        match expr.operation, expr.args:
            case "scalar", (value,):
                register = literal(value)
            case "time", ():
                register = emit("time")
            case "time", (callback,):
                # Preserve the identity of each separately declared callback.
                register = emit("callback", payload=callback, key=expr)
            case "harmonic", (frequency,):
                coefficient = literal(1j * frequency)
                register = emit("exp", (emit("mul", (coefficient, emit("time"))),))
            case "reciprocal", (arg,):
                register = emit("div", (literal(1), visit(arg)))
            case ("scale" | "mul"), (left, right):
                register = emit("mul", (visit(left), visit(right)))
            case ("dag" | "conj"), (arg,):
                register = emit("conj", (visit(arg),))
            case ("add" | "div" | "pow") as opcode, (left, right):
                register = emit(opcode, (visit(left), visit(right)))
            case ("neg" | "exp" | "sin" | "cos" | "sqrt" | "log" | "abs") as opcode, (arg,):
                register = emit(opcode, (visit(arg),))
            case _:
                if resolve is None:
                    raise UnsupportedScalarExpression(f"unsupported scalar expression: {expr.operation}")
                value = resolve(expr)
                if isinstance(value, Expression):
                    register = visit(value)
                else:
                    register = emit("callback", payload=value, key=expr) if callable(value) else literal(value)
        seen[expr] = register
        return register

    roots = tuple(visit(expr) for expr in expressions)
    return instructions, roots


_SCALAR_OPERATIONS = {
    "add": add, "mul": mul, "div": truediv, "neg": neg, "pow": pow, "conj": complex.conjugate,
    "exp": cmath.exp, "sin": cmath.sin, "cos": cmath.cos, "sqrt": cmath.sqrt, "log": cmath.log, "abs": abs,
}


def evaluate_scalar(
    expr: Expression, time: float | None = None, *,
    resolve: Callable[[Expression], complex | ScalarCallback | Expression] | None = None,
) -> complex:
    """Evaluate the scalar program in Python for inspection or preparation."""
    if time is not None:
        if not isinstance(time, Real) or isinstance(time, bool):
            raise TypeError("time must be real")
        time = float(time)
        if not isfinite(time):
            raise ValueError("time must be finite")
    instructions, _ = scalar_programs((expr,), resolve=resolve)
    registers = []
    for op, operands, payload in instructions:
        if op == "const":
            value = payload
        elif op in ("time", "callback"):
            if time is None:
                raise ValueError("supply time to evaluate a time-dependent expression")
            value = complex(time) if op == "time" else number(payload(time))
        else:
            value = complex(_SCALAR_OPERATIONS[op](*(registers[i] for i in operands)))
        if not (isfinite(value.real) and isfinite(value.imag)):
            raise ValueError("non-finite expression")
        registers.append(value)
    return registers[-1]


def scalar_is_real(expr: Expression) -> bool:
    """Prove real values for all real times on the expression's domain."""
    @cache
    def real(node):
        match node.operation, node.args:
            case "scalar", (value,):
                return complex(value).imag == 0
            case ("time", ()) | ("abs", (_,)):
                return True
            case "dag" | "conj" | "neg" | "reciprocal" | "exp" | "sin" | "cos", (a,):
                return real(a)
            case "add" | "scale" | "mul" | "div", (a, b):
                return real(a) and real(b)
            case "pow", (a, b):
                if real(a) and not expression_timed(b):
                    try:
                        power = evaluate_scalar(b)
                        return power.imag == 0 and power.real.is_integer()
                    except UnsupportedScalarExpression:
                        pass
        return False

    return real(expr)


_ZERO_SLOPE = (Fraction(0), Fraction(0))
_ZERO_FREQUENCY = Fraction(0)


def _scale_slope(slope, coefficient, *, divide=False):
    # Preserve both slope components exactly over the declared literals.
    a, b = slope
    c, d = Fraction(coefficient.real), Fraction(coefficient.imag)
    if divide:
        norm = c * c + d * d
        c, d = c / norm, -d / norm
    return a * c - b * d, a * d + b * c


def _phase_modes(operation, offset, slope):
    real, imag = slope
    if not (real or imag):
        return {_ZERO_FREQUENCY: _SCALAR_OPERATIONS[operation](offset)}
    if operation == "exp":
        if not real:
            return {imag: cmath.exp(offset)}
    elif not imag:
        plus, minus = cmath.exp(1j * offset), cmath.exp(-1j * offset)
        if operation == "cos":
            return {real: plus / 2, -real: minus / 2}
        return {real: plus / 2j, -real: -minus / 2j}


def _multiply_modes(left, right):
    result = {}
    for a, x in left.items():
        for b, y in right.items():
            result[a + b] = result.get(a + b, 0j) + x * y
    return result


def _inverse_modes(modes):
    nonzero = [(w, value) for w, value in modes.items() if value != 0]
    if not nonzero:
        raise ZeroDivisionError("complex division by zero")
    if len(nonzero) == 1:
        omega, value = nonzero[0]
        return {-omega: 1 / value}


def scalar_modes(
    expr: Expression, *, resolve: Callable[[Expression], ScalarModes | None] | None = None,
    arithmetic=None,
) -> ScalarModes | None:
    """Find exact finite Fourier modes, or return None without sampling time.

    Frequencies are exact fractions and coefficients normally use complex arithmetic.
    An optional resolver supplies already-analysed modes for bra-ket products.
    Internal proofs may supply an exact coefficient domain. The same Fourier
    decomposition then operates on those coefficients from the declared leaves.
    """
    if expr.source is not UNIT or expr.target is not UNIT:
        raise TypeError("scalar_modes requires a scalar expression")
    timed = {}

    def static_resolve(node):
        if node.operation != "compose":
            raise UnsupportedScalarExpression(f"unsupported scalar expression: {node.operation}")
        modes = visit(node)
        if modes is None or any(w != 0 and x != 0 for w, x in modes.items()):
            raise UnsupportedScalarExpression(f"no constant value for {node.operation}")
        return modes.get(_ZERO_FREQUENCY, 0j)

    @cache
    def affine(node):
        if not expression_timed(node, memo=timed):
            modes = visit(node)
            return None if modes is None else (modes.get(_ZERO_FREQUENCY, 0j), _ZERO_SLOPE)
        match node.operation, node.args:
            case "time", ():
                return 0j, (Fraction(1), Fraction(0))
            case ("neg" | "dag" | "conj" | "reciprocal") as op, (operand,):
                result = affine(operand)
                if result is not None:
                    offset, (real, imag) = result
                    if op == "neg":
                        return -offset, (-real, -imag)
                    if op in ("dag", "conj"):
                        return offset.conjugate(), (real, -imag)
                    if not (real or imag):
                        return 1 / offset, _ZERO_SLOPE
            case ("add" | "scale" | "mul" | "div" | "pow") as op, (left, right):
                a, b = affine(left), affine(right)
                if a is not None and b is not None:
                    x, u = a
                    y, v = b
                    if op == "add":
                        return x + y, (u[0] + v[0], u[1] + v[1])
                    if op in ("scale", "mul"):
                        if u == _ZERO_SLOPE:
                            return x * y, _scale_slope(v, x)
                        if v == _ZERO_SLOPE:
                            return x * y, _scale_slope(u, y)
                    if op == "div" and v == _ZERO_SLOPE:
                        return x / y, _scale_slope(u, y, divide=True)
                    if op == "pow" and v == _ZERO_SLOPE:
                        if y == 0:
                            return 1 + 0j, _ZERO_SLOPE
                        if y == 1:
                            return a
        return None

    @cache
    def visit(node):
        if node.operation == "compose":
            return None if resolve is None else resolve(node)
        if not expression_timed(node, memo=timed):
            try:
                value = (evaluate_scalar(node, resolve=static_resolve) if arithmetic is None
                         else arithmetic.constant(node))
                return {_ZERO_FREQUENCY: value}
            except UnsupportedScalarExpression:
                return None
        match node.operation, node.args:
            case "harmonic", (omega,):
                return {Fraction(omega): 1 + 0j if arithmetic is None else arithmetic(1)}
            case ("exp" | "cos" | "sin") as op, (operand,):
                parts = affine(operand)
                if parts is not None:
                    return (_phase_modes(op, *parts) if arithmetic is None
                            else arithmetic.phase(op, *parts))
            case ("dag" | "conj" | "neg" | "reciprocal") as op, (operand,):
                modes = visit(operand)
                if modes is not None:
                    if op == "reciprocal":
                        return _inverse_modes(modes)
                    if op == "neg":
                        return {w: -x for w, x in modes.items()}
                    return {-w: x.conjugate() for w, x in modes.items()}
            case ("add" | "scale" | "mul" | "div") as op, (left, right):
                a, b = visit(left), visit(right)
                if a is not None and b is not None:
                    if op == "add":
                        result = dict(a)
                        for omega, coefficient in b.items():
                            result[omega] = result.get(omega, 0j) + coefficient
                        return result
                    if op == "div":
                        b = _inverse_modes(b)
                    if b is not None:
                        return _multiply_modes(a, b)
            case "pow", (operand, exponent):
                base = visit(operand)
                if base is not None and not expression_timed(exponent, memo=timed):
                    powers = visit(exponent)
                    if powers is not None:
                        value = powers.get(_ZERO_FREQUENCY, 0j)
                        if value.imag == 0 and value.real % 1 == 0:
                            n = int(value.real)
                            if n < 0:
                                base = _inverse_modes(base)
                            if base is not None:
                                result = {_ZERO_FREQUENCY: 1 + 0j if arithmetic is None else arithmetic(1)}
                                n = abs(n)
                                while n:
                                    if n % 2:
                                        result = _multiply_modes(result, base)
                                    n //= 2
                                    if n:
                                        base = _multiply_modes(base, base)
                                return result
        return None

    return visit(expr)
