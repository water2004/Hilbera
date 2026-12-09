"""Python array adapters for the native exact-coordinate resident value."""

from .. import _core

CoordinateData = _core.CoordinateData


def _native(data):
    return data if isinstance(data, CoordinateData) else CoordinateData(data)


def _plain(data):
    return data if data.compact else data.values.view(data.rows, data.cols)


def dense(data, exe):
    from .factor_states import ProductTerms, materialize_products
    if isinstance(data, ProductTerms):
        return materialize_products(data, exe)
    return data.materialize(exe) if isinstance(data, CoordinateData) else data


def imported(data, owner, exe):
    from .factor_states import ProductTerms, imported_products
    if isinstance(data, ProductTerms):
        return imported_products(data, owner, exe)
    return _plain(_core.resident_imported(exe.runtime, owner.runtime, _native(data)))


def retained(values, indices, rows, cols, exe):
    return _plain(_core.resident_retained(exe.runtime, values, indices, rows, cols))


def scaled(data, coefficient, exe):
    from .factor_states import ProductTerms, scaled_products
    if isinstance(data, ProductTerms):
        return scaled_products(data, coefficient)
    return _plain(_core.resident_scaled(exe.runtime, _native(data), coefficient))


def linear(data, coefficients, exe):
    from .factor_states import ProductTerms, linear_products
    if any(isinstance(value, ProductTerms) for value in data):
        return linear_products(data, coefficients, exe)
    return _plain(_core.resident_linear(exe.runtime, [_native(value) for value in data], coefficients))


def adjoint(data, exe):
    return _plain(_core.resident_adjoint(exe.runtime, _native(data)))


def inner(left, right, exe):
    return _core.resident_inner(exe.runtime, _native(left), _native(right))


def trace_data(data, exe):
    return _core.resident_trace(exe.runtime, _native(data))


def projector(data, exe):
    return _plain(_core.resident_projector(exe.runtime, _native(data)))


def normalized(data, pure, budget, exe):
    return _plain(_core.resident_normalized(exe.runtime, _native(data), pure, budget))


def validate(data, pure, positivity, tolerance, exe):
    _core.resident_validate(exe.runtime, _native(data), pure, positivity, tolerance)


def validate_conditioned(data, tolerance, exe, prepared=None):
    _core.resident_validate_conditioned(exe.runtime, _native(data), tolerance)


def apply_left(expr, data, exe):
    return _plain(exe._native.apply_left(expr._native, _native(data)))


def kraus_data(expressions, data, exe):
    return _plain(exe._native.kraus([expr._native for expr in expressions], _native(data)))


def traced_data(data, space, kept, discarded, exe, *, pure=False):
    return _plain(exe._native.partial_trace(_native(data), space._native, kept._native, discarded._native, pure))


def resident_data(expr, exe):
    return _plain(exe._native.resident(expr._native))


def coordinate_support(indices, rows):
    return _core.coordinate_support(indices, rows)
