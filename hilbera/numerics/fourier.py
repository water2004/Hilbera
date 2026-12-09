"""Native Fourier analysis and explicit external-array views."""
from .. import _core
from ..algebra.expression import wrap_expression


def operator_terms(expression, *, separate_summands=False, separate_time=True):
    return tuple((wrap_expression(c), wrap_expression(op)) for c, op in
                 _core.operator_terms(expression._native, separate_summands, separate_time))


def linear_summands(expression):
    return iter(tuple(map(wrap_expression, _core.linear_summands(expression._native))))


def operator_modes(expression, lower):
    modes = _core.operator_fourier(expression._native,
                                  lambda native: lower.scalar(wrap_expression(native)))
    # Explicit coefficient-array export for independent references/adapters.
    # Scalar combination and shared operator expressions were assembled natively.
    return None if modes is None else {w: lower(wrap_expression(e)) for w, e in modes.items()}


def period(frequencies):
    return _core.fundamental_period(tuple(frequencies))
