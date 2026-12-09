"""Import immutable coordinates and explicitly inspect device arrays."""

from __future__ import annotations

from array import array
from functools import cache
from math import isfinite
from numbers import Number
from typing import TYPE_CHECKING, overload

from ..algebra.expression import Expression, evaluate_scalar, expression_timed, number
from ..algebra.linear import Bra, Ket, Operator, Scalar, SpaceError, from_expression, from_node, real
from ..algebra.placement import place, resolve_ambient
from ..algebra.spaces import UNIT, Basis, Space, require_space
from .lowering import execution_for, lowerer, move_value, single_history


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ..maps import OperatorMap
    from .operator_space import OperatorSpace


def _numpy():
    try:
        import numpy
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        raise RuntimeError("NumPy array import/export requires Hilbera[arrays]") from error
    return numpy


def _dense_entries(data, expected_shape=None, *, what="matrix"):
    if hasattr(data, "__array__"):
        np = _numpy()
        values = np.asarray(data)
        dims = values.shape
        if expected_shape is not None and dims != expected_shape:
            raise ValueError(f"expected {what} coordinates of shape {expected_shape}, got {dims}")
        if values.ndim != 2:
            raise ValueError(f"{what} coordinates must be two-dimensional")
        if values.dtype.kind not in "iufc":
            raise TypeError(f"{what} entries must be numeric")
        values = values.astype(np.complex128, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"{what} entries must be finite")
        return dims, values.tobytes(order="F")

    try:
        rows = tuple(tuple(row) for row in data)
    except TypeError:
        raise ValueError(f"{what} coordinates must be two-dimensional") from None
    width = len(rows[0]) if rows else (expected_shape[1] if expected_shape is not None else 0)
    if any(len(row) != width for row in rows):
        raise ValueError(f"{what} coordinates must be rectangular")
    dims = len(rows), width
    if expected_shape is not None and dims != expected_shape:
        raise ValueError(f"expected {what} coordinates of shape {expected_shape}, got {dims}")
    parts = array("d")
    for col in range(width):
        for row in rows:
            value = row[col]
            if not isinstance(value, Number) or isinstance(value, bool):
                raise TypeError(f"{what} entries must be numeric")
            z = complex(value)
            if not (isfinite(z.real) and isfinite(z.imag)):
                raise ValueError(f"{what} entries must be finite")
            parts.extend((z.real, z.imag))
    return dims, parts.tobytes()


def frozen_matrix(data, expected_shape: tuple[int, int]) -> bytes:
    """Freeze 2-D input as complex128 bytes in column-major order."""
    return _dense_entries(data, expected_shape)[1]


def upload_array(exe, data):
    """Import a two-dimensional host array into the given execution."""
    (rows, cols), encoded = _dense_entries(data)
    return exe.runtime.upload(rows, cols, encoded)


def export_array(exe, values):
    """Download a two-dimensional NumPy array in the execution's precision."""
    np = _numpy()
    dtype = np.complex64 if exe.fp32 else np.complex128
    data = exe.runtime.download(values)
    return np.frombuffer(data, dtype=dtype).reshape((values.rows, values.cols), order="F").copy(order="F")


def _sparse_entries(entries, expected_shape):
    if entries.shape != expected_shape:
        raise ValueError(f"expected operator coordinates of shape {expected_shape}, got {entries.shape}")
    if entries.dtype.kind not in "iufc":
        raise TypeError("matrix entries must be numeric")
    csr = entries.tocsr(copy=True).astype("complex128", copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    values = tuple(complex(x) for x in csr.data)
    if any(not (isfinite(x.real) and isfinite(x.imag)) for x in values):
        raise ValueError("matrix entries must be finite")
    return values, tuple(map(int, csr.indices)), tuple(map(int, csr.indptr)), expected_shape


def ket(coordinates, *, space: Space | None = None, basis: Basis | None = None) -> Ket | Scalar:
    """Import amplitudes, converting an explicit basis once to canonical coordinates."""
    if basis is not None:
        if not isinstance(basis, Basis):
            raise TypeError("basis must be an ordered Basis of the input space")
        space = basis.space if space is None else space
        _basis_expressions(basis, space)
    require_space(space)
    column_shape = (space.dim, 1)
    if hasattr(coordinates, "__array__"):
        values = _numpy().asarray(coordinates)
        if values.shape not in ((space.dim,), column_shape):
            raise ValueError(f"expected ket coordinates of shape {(space.dim,)} or {column_shape}, got {values.shape}")
        columns = values.reshape(column_shape)
    else:
        try:
            values = tuple(coordinates)
        except TypeError:
            raise ValueError(f"expected ket coordinates of shape {(space.dim,)} or {column_shape}") from None
        columns = [(v,) for v in values] if all(isinstance(v, Number) for v in values) else values
    data = _dense_entries(columns, column_shape, what="ket")[1]
    if basis is not None:
        np = _numpy()
        raw = np.frombuffer(data, dtype=np.complex128).reshape(column_shape, order="F")
        data = _dense_entries(_import_basis(basis, space) @ raw, column_shape, what="ket")[1]
    return from_expression(UNIT, space, "array", (data,), scoped=True)


def operator(entries, *, source: Space, target: Space | None = None,
             source_basis: Basis | None = None, target_basis: Basis | None = None) -> Ket | Bra | Operator | Scalar:
    """Import a matrix in the declared endpoint bases; the default target is the source."""
    require_space(source)
    target = source if target is None else target
    require_space(target)
    expected = (target.dim, source.dim)
    if source_basis is not None:
        _basis_expressions(source_basis, source)
    if target_basis is not None:
        _basis_expressions(target_basis, target)
    if source_basis is not None or target_basis is not None:
        np = _numpy()
        if callable(getattr(entries, "tocsr", None)):
            entries = entries.toarray()
        data = _dense_entries(entries, expected, what="operator")[1]
        entries = np.frombuffer(data, dtype=np.complex128).reshape(expected, order="F")
        if target_basis is not None:
            entries = _import_basis(target_basis, target) @ entries
        if source_basis is not None:
            entries = entries @ _import_basis(source_basis, source).conj().T
    if callable(getattr(entries, "tocsr", None)):
        return from_expression(source, target, "csr", _sparse_entries(entries, expected), scoped=True)
    data = _dense_entries(entries, expected, what="operator")[1]
    return from_expression(source, target, "array", (data,), scoped=True)


def _freeze_at_time(time, resolve):
    timed = {}

    @cache
    def freeze(expr):
        if not expression_timed(expr, memo=timed):
            return expr
        if time is None:
            raise ValueError("supply time to evaluate a time-dependent expression")
        args = tuple(freeze(arg) if isinstance(arg, Expression) else arg for arg in expr.args)
        fixed = Expression(expr.operation, args, expr.source, expr.target, expr.scoped)
        if expr.source is UNIT and expr.target is UNIT:
            value = evaluate_scalar(fixed, time, resolve=resolve)
            return Expression("scalar", (value,), UNIT, UNIT)
        return fixed

    return freeze


def _basis_expressions(basis, space):
    if not isinstance(basis, Basis) or basis.space != space:
        raise SpaceError("coordinate basis does not belong to this space")
    return tuple(v._expression for v in basis.vectors)


def _basis_matrix(expressions, lower, freeze, exe):
    size = len(expressions)
    r = exe.runtime
    columns = [lower(freeze(expr)) for expr in expressions]
    positions = [r.indices(range(i * size, (i + 1) * size)) for i in range(size)]
    change = r.place(columns, positions, size, size)
    gram = r.matmul(change, change, adjoint_a=True)
    error = r.max_abs(r.linear([gram, lower.identity(size)], [1, -1]))
    tolerance = 16 * 2.0**-23 if exe.fp32 or single_history(*expressions) else 1e-12
    if not error <= tolerance:
        raise ValueError("coordinate basis kets must be orthonormal")
    return change


def _import_basis(basis, space):
    """Freeze explicit import coordinates before returning a canonical object."""
    expressions = _basis_expressions(basis, space)
    exe = execution_for(*expressions, backend="native", precision="fp64")
    lower = lowerer(exe)
    change = _basis_matrix(expressions, lower, _freeze_at_time(None, lower.scalar), exe)
    return export_array(exe, change)


# A runtime overload registry would retain these module globals and their device caches.
if TYPE_CHECKING:
    @overload
    def matrix(value: Ket | Bra | Operator, *, space: Space | None = None, source_basis: Basis | None = None,
               target_basis: Basis | None = None, time: float | None = None,
               backend=None, device=None, precision=None) -> NDArray: ...


    @overload
    def matrix(value: OperatorMap, *, space: Space | None = None, layout: OperatorSpace | None = None,
               backend=None, device=None, precision=None) -> NDArray: ...


def matrix(value, *, space=None, backend=None, device=None, precision=None, **coordinates) -> NDArray:
    """Export a detached two-dimensional NumPy array in the chosen precision.

    Rows are output coordinates, columns are input coordinates. Hilbert values
    take source_basis, target_basis and time. A finite operator map takes a
    density-coordinate layout and exports its full matrix in those coordinates.
    """
    if isinstance(value, (Ket, Bra, Operator)):
        if coordinates and (invalid := coordinates.keys() - {"time", "source_basis", "target_basis"}):
            raise TypeError(f"Hilbert-space matrix export does not accept {', '.join(sorted(invalid))}. "
                            "Use source_basis or target_basis to choose coordinates.")
        return _hilbert_matrix(value, space, backend, device, precision, **coordinates)
    from ..maps import OperatorMap

    if isinstance(value, OperatorMap):
        if coordinates and (invalid := coordinates.keys() - {"layout"}):
            raise TypeError(f"Operator-map matrix export does not accept {', '.join(sorted(invalid))}. "
                            "Use layout to choose operator coordinates. Evolution maps already carry their interval.")
        return value._matrix(space=space, backend=backend, device=device, precision=precision, **coordinates)
    if isinstance(value, Scalar):
        raise TypeError("a scalar has one complex value; use scalar_value(value, time=...)")
    raise TypeError("matrix requires a ket, bra, operator, or operator map")


def _hilbert_matrix(value, space, backend, device, precision, *, source_basis=None, target_basis=None, time=None):
    if any(basis is not None and not isinstance(basis, Basis) for basis in (source_basis, target_basis)):
        raise SpaceError("coordinate basis does not belong to this space")
    if source_basis is not None:
        if isinstance(value, Ket) and source_basis.space == value.space:
            raise SpaceError("a ket has output coordinates on its own space; use target_basis")
        if space is not None and space != source_basis.space:
            raise SpaceError("source basis does not belong to the declared input space")
        space = source_basis.space
    if isinstance(value, Bra) and target_basis is not None and (space is None or space == value.space):
        raise SpaceError("a bra on its own space has scalar output; use source_basis to choose its coordinates")
    if space is None:
        expr = resolve_ambient(value._expression)
    else:
        options = {} if target_basis is None else {"target": target_basis.space}
        expr = place(value._expression, space, **options)
    if time is not None:
        time = real(time, "time")
    source = () if source_basis is None else _basis_expressions(source_basis, expr.source)
    target = () if target_basis is None else _basis_expressions(target_basis, expr.target)
    exe = execution_for(expr, *source, *target, backend=backend, device=device, precision=precision)
    lower = lowerer(exe)
    freeze = _freeze_at_time(time, lower.scalar)
    array_value = lower(freeze(expr))
    if source:
        array_value = exe.runtime.matmul(array_value, _basis_matrix(source, lower, freeze, exe))
    if target:
        array_value = exe.runtime.matmul(_basis_matrix(target, lower, freeze, exe), array_value, adjoint_a=True)
    result = export_array(exe, array_value)
    if not _numpy().isfinite(result).all():
        raise ValueError("non-finite expression")
    return result


def scalar_value(value: Number | Scalar, *, time: float | None = None, backend=None, device=None, precision=None) -> complex:
    """Inspect a scalar; coordinate-derived terms reduce on their owning runtime."""
    if time is not None:
        time = real(time, "time")
    if not isinstance(value, Scalar):
        result = number(value)
        if backend is not None or device is not None or precision is not None:
            execution_for(backend=backend, device=device, precision=precision)
        return result
    expr = value._expression

    @cache
    def select():
        return execution_for(expr, backend=backend, device=device, precision=precision)

    if not (backend is device is precision is None):
        select()

    @cache
    def resolve(node):
        return lowerer(select()).scalar(node)

    return evaluate_scalar(_freeze_at_time(time, resolve)(expr), resolve=resolve)


def at_time(value: Operator, time: float, *, space: Space | None = None, backend=None, device=None,
            precision=None) -> Operator:
    """Return an operator with its coefficients fixed at time, in microseconds.

    The operator structure is preserved. Inspect a scalar coefficient directly
    with scalar_value(coefficient, time=...) or coordinates with matrix(..., time=...).
    """
    if not isinstance(value, Operator):
        raise TypeError("at_time requires an Operator; inspect scalar coefficients with scalar_value(value, time=...)")
    time = real(time, "time")
    if space is not None:
        value = from_node(place(value._expression, space).with_scope())
    expr = value._expression

    @cache
    def select():
        return execution_for(expr, backend=backend, device=device, precision=precision)

    @cache
    def resolve(node):
        return lowerer(select()).scalar(node)

    fixed = _freeze_at_time(time, resolve)(expr)
    result = value if fixed is expr else from_node(fixed)
    return result if backend is device is precision is None else move_value(result, select())
