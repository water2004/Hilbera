"""Numerical factor bases retain components; rank estimates are not zero proofs."""

import numpy as np
import pytest

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.coordinates import export_array, upload_array


@pytest.fixture(params=["fp64", "fp32"])
def context(request):
    hb.configure(backend="native", precision=request.param, cpu_threads=1)
    yield execution("native", precision=request.param)
    hb.configure(backend="native", precision="fp64")


def tolerance(context):
    return 4e-5 if context.runtime.fp32 else 3e-12


@pytest.mark.parametrize("shape", [(13, 5), (5, 13), (7, 7)])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("pivoted", [False, True])
def test_economy_qr_rectangular_and_pivot_direction(context, shape, complex_input, pivoted):
    rng = np.random.default_rng(827)
    a = rng.normal(size=shape)
    if complex_input:
        a = a + 1j*rng.normal(size=shape)
    a *= np.geomspace(.01, 100, shape[1])
    resident = upload_array(context, a)
    stored = export_array(context, resident)
    result = context.runtime.qr(resident, pivoted)
    q = export_array(context, result.orthogonal)
    r = export_array(context, result.triangular)
    k = min(shape)
    assert q.shape == (shape[0], k) and r.shape == (k, shape[1])
    assert result.rows == shape[0] and result.cols == shape[1]
    if pivoted:
        permutation = np.asarray(result.column_permutation)
        np.testing.assert_array_equal(np.sort(permutation), np.arange(shape[1]))
        stored = stored[:, permutation]
    else:
        assert result.column_permutation == []
    np.testing.assert_allclose(q.conj().T @ q, np.eye(k), atol=tolerance(context))
    assert np.linalg.norm(q @ r-stored)/np.linalg.norm(stored) < tolerance(context)
    np.testing.assert_array_equal(np.tril(r, -1), 0)
    assert result.relative_residual < tolerance(context)
    assert result.orthogonality_error < tolerance(context)
    assert result.rounding_allowance > 0
    assert result.bytes >= (q.size+r.size)*(8 if context.runtime.fp32 and complex_input else
                                           16 if complex_input else 4 if context.runtime.fp32 else 8)


@pytest.mark.parametrize("shape", [(11, 4), (4, 11), (5, 5)])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_svd_economy_full_and_singular_values(context, shape, complex_input, full):
    rng = np.random.default_rng(196)
    a = rng.normal(size=shape)
    if complex_input:
        a = a + 1j*rng.normal(size=shape)
    resident = upload_array(context, a)
    stored = export_array(context, resident)
    result = context.runtime.svd(resident, full)
    u, s, v = (export_array(context, x) for x in (result.left, result.values, result.right))
    k = min(shape)
    assert u.shape == (shape[0], shape[0] if full else k)
    assert v.shape == (shape[1], shape[1] if full else k)
    assert s.shape == (k, 1)
    s = s[:, 0].real
    np.testing.assert_allclose(s, np.linalg.svd(stored, compute_uv=False), rtol=tolerance(context))
    np.testing.assert_allclose(u.conj().T @ u, np.eye(u.shape[1]), atol=tolerance(context))
    np.testing.assert_allclose(v.conj().T @ v, np.eye(v.shape[1]), atol=tolerance(context))
    assert np.linalg.norm((u[:, :k]*s) @ v[:, :k].conj().T-stored)/np.linalg.norm(stored) < tolerance(context)
    assert result.numerical_rank == k
    np.testing.assert_allclose(result.reciprocal_condition_estimate, s[-1]/s[0], rtol=tolerance(context))
    assert result.relative_residual < tolerance(context)
    assert result.orthogonality_error < tolerance(context)


def test_small_nonzero_singular_component_is_never_truncated(context):
    eps = np.finfo(np.float32 if context.runtime.fp32 else np.float64).eps
    a = np.diag([1., .25, eps/8])
    resident = upload_array(context, a)
    svd = context.runtime.svd(resident)
    singular = export_array(context, svd.values)[:, 0].real
    assert svd.numerical_rank == 2
    assert singular.size == 3 and singular[-1] > 0
    np.testing.assert_allclose(singular[-1], eps/8, rtol=tolerance(context))
    qr = context.runtime.qr(resident, True)
    assert qr.orthogonal.cols == qr.triangular.rows == 3
    assert np.count_nonzero(np.diag(export_array(context, qr.triangular))) == 3


@pytest.mark.parametrize("shape", [(17, 6), (6, 17)])
def test_rank_deficient_and_zero_inputs_keep_economy_dimension(context, shape):
    rng = np.random.default_rng(27)
    a = rng.normal(size=(shape[0], 2)) @ rng.normal(size=(2, shape[1]))
    for source in (a, np.zeros(shape)):
        result = context.runtime.qr(upload_array(context, source))
        assert result.orthogonal.cols == min(shape)
        s = context.runtime.svd(upload_array(context, source))
        assert s.values.rows == min(shape)
        assert s.numerical_rank == (0 if not np.any(source) else 2)


@pytest.mark.parametrize("power", [-1, 1])
def test_common_extreme_scale_is_preserved(context, power):
    scale = 10.**(power*(30 if context.runtime.fp32 else 280))
    a = np.array([[1., .125j], [.25, .5], [-.125j, .25]])
    resident = upload_array(context, scale*a)
    qr = context.runtime.qr(resident)
    q, r = (export_array(context, x) for x in (qr.orthogonal, qr.triangular))
    np.testing.assert_allclose(q @ (r/scale), a, rtol=tolerance(context), atol=tolerance(context))
    svd = context.runtime.svd(resident)
    u, s, v = (export_array(context, x) for x in (svd.left, svd.values, svd.right))
    np.testing.assert_allclose((u*(s[:, 0]/scale)) @ v.conj().T, a,
                               rtol=tolerance(context), atol=tolerance(context))


def test_factorization_workspace_reuse_and_nonfinite_rejection(context):
    a = upload_array(context, np.arange(128).reshape(16, 8)+1j)
    assert context.runtime.supports_qr and context.runtime.supports_svd
    context.runtime.qr(a, True)
    context.runtime.svd(a)
    retained = context.runtime.factorization_workspace_bytes
    assert retained > 0
    for _ in range(3):
        context.runtime.qr(a, True)
        context.runtime.svd(a)
    assert context.runtime.factorization_workspace_bytes == retained
    for value in (np.inf, np.nan, 1j*np.inf):
        # The public coordinate importer rejects these already. Exercise the
        # independent Native decomposition boundary through raw Runtime bytes.
        raw = np.asarray([[1, 0], [0, value]], dtype=np.complex128)
        resident = context.runtime.upload(2, 2, raw.tobytes(order="F"))
        with pytest.raises(RuntimeError, match="nonfinite"):
            context.runtime.qr(resident)
        with pytest.raises(RuntimeError, match="nonfinite"):
            context.runtime.svd(resident)
