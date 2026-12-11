"""Final-object contraction allowances, immutable reuse and exact tensor norms."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.numerics.execution import execution


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


@pytest.fixture(params=["fp64", "fp32"])
def numerical(request):
    precision = request.param
    hb.configure(backend="native", precision=precision, cpu_threads=1)
    context = execution("native", precision=precision)._native
    context.clear()
    yield precision, context
    hb.configure(backend="native", precision="fp64")


def test_qr_core_resolves_cancelling_rectangular_object(numerical):
    precision, context = numerical
    # The FP64 full array exceeds the existing 8 MiB fallback admission.
    # The reference needs only vector differences and never forms that array.
    m, n = (1537, 1027) if precision == "fp64" else (192, 129)
    target, source = space(m), space(n)
    dtype = np.complex64 if precision == "fp32" else np.complex128
    delta = .006 if precision == "fp32" else 2e-7
    rng = np.random.default_rng(173)
    u = rng.normal(size=m)+1j*rng.normal(size=m)
    u /= np.linalg.norm(u)
    p = rng.normal(size=m)+1j*rng.normal(size=m)
    p /= np.linalg.norm(p)
    v = rng.normal(size=n)+1j*rng.normal(size=n)
    v /= np.linalg.norm(v)
    w = (u+delta*p).astype(dtype)
    u, v = u.astype(dtype), v.astype(dtype)
    left = hb.ket(u, space=target) @ hb.dag(hb.ket(v, space=source))
    right = hb.ket(w, space=target) @ hb.dag(hb.ket(v.copy(), space=source))
    value = left-right
    expression = value._native_expression
    measured = hb._core.product_factor_inner(context, expression, expression).real
    expected = np.linalg.norm(u.astype(complex)-w.astype(complex))**2*np.linalg.norm(v.astype(complex))**2
    assert_allclose(measured, expected, rtol=3e-4 if precision == "fp32" else 3e-8)
    info = hb._core.outer_contraction_info(context, expression)
    assert info["prepared"]
    # The small FP32 case benefits from the CPU's double-precision scalar dot
    # accumulation and does not need a new factorization.
    if precision == "fp64":
        assert info["qr"]
    assert 0 < info["relative_norm_error"] < 1
    lower = hb._core.frobenius_log_norm(context, expression, -1)
    upper = hb._core.frobenius_log_norm(context, expression, 1)
    assert lower <= .5*np.log(expected) <= upper
    assert context.materializations.get((m, n), 0) == 0
    assert info["bytes"] < (m+n)*8*(8 if precision == "fp32" else 16)


def test_immutable_outer_norm_reuse_keeps_complex_cross_terms(numerical):
    precision, context = numerical
    source, target = space(89), space(101)
    rng = np.random.default_rng(174)
    u = rng.normal(size=(101, 24))+1j*rng.normal(size=(101, 24))
    v = rng.normal(size=(89, 24))+1j*rng.normal(size=(89, 24))
    c = rng.normal(size=24)+1j*rng.normal(size=24)
    terms = [weight*(hb.ket(a, space=target) @ hb.dag(hb.ket(b, space=source)))
             for a, b, weight in zip(u.T, v.T, c, strict=True)]
    value = sum(terms[1:], terms[0])
    expression = value._native_expression
    first = hb._core.frobenius_log_norm(context, expression)
    before = dict(context.materializations)
    for _ in range(4):
        assert hb._core.frobenius_log_norm(context, expression) == first
    assert context.materializations == before
    assert context.materializations.get((101, 89), 0) == 0
    reference = (u*c) @ v.conj().T
    assert_allclose(np.exp(first), np.linalg.norm(reference), rtol=8e-6 if precision == "fp32" else 3e-13)
    # A new root and coefficient cannot reuse the previous numerical answer.
    changed = value + (.25+.125j)*terms[0]
    expected = reference+(.25+.125j)*c[0]*np.outer(u[:, 0], v[:, 0].conj())
    assert_allclose(np.exp(hb._core.frobenius_log_norm(context, changed._native_expression)),
                    np.linalg.norm(expected), rtol=8e-6 if precision == "fp32" else 3e-13)


def test_fp32_batched_gram_cancellation_uses_bounded_core():
    hb.configure(backend="native", precision="fp32", cpu_threads=1)
    try:
        context = execution("native", precision="fp32")._native
        context.clear()
        n, count = 1040, 8
        system = space(n)
        rng = np.random.default_rng(179)
        u = rng.normal(size=(n, count))+1j*rng.normal(size=(n, count))
        v = rng.normal(size=(n, count))+1j*rng.normal(size=(n, count))
        p = rng.normal(size=(n, count))+1j*rng.normal(size=(n, count))
        for columns in (u, v, p):
            columns /= np.linalg.norm(columns, axis=0)
        w = (u+.05*p).astype(np.complex64)
        u, v = u.astype(np.complex64), v.astype(np.complex64)
        terms = []
        for j in range(count):
            terms += [hb.ket(u[:, j], space=system) @ hb.dag(hb.ket(v[:, j], space=system)),
                      -(hb.ket(w[:, j], space=system) @ hb.dag(hb.ket(v[:, j].copy(), space=system)))]
        expression = sum(terms[1:], terms[0])._native_expression
        actual = hb._core.product_factor_inner(context, expression, expression).real
        difference, right = u.astype(complex)-w.astype(complex), v.astype(complex)
        # The reference contracts well-scaled differences, without allocating
        # the 8.25 MiB complete matrix that exceeds the fallback admission.
        expected = np.trace((difference.conj().T @ difference) @ (right.conj().T @ right)).real
        assert_allclose(actual, expected, rtol=2e-5)
        info = hb._core.outer_contraction_info(context, expression)
        assert info["qr"]
        assert 0 < info["relative_norm_error"] < 1
        assert hb._core.frobenius_log_norm(context, expression, -1) <= .5*np.log(expected)
        assert hb._core.frobenius_log_norm(context, expression, 1) >= .5*np.log(expected)
        assert context.materializations.get((n, n), 0) == 0
    finally:
        hb.configure(backend="native", precision="fp64")


def test_single_product_norm_retains_tiny_weight_and_complete_local_residual(numerical):
    precision, context = numerical
    a, b = space(3), space(96)
    rng = np.random.default_rng(175)
    factors = rng.normal(size=(96, 20))+1j*rng.normal(size=(96, 20))
    factors /= np.linalg.norm(factors, axis=0)
    terms = [(j+1)*hb.density(hb.ket(vector, space=b))/210 for j, vector in enumerate(factors.T)]
    spectator = sum(terms[1:], terms[0])
    scale = 1e-30 if precision == "fp32" else 1e-250
    rhs = scale*hb.joint(hb.density(a.basis[0]), spectator)
    k = hb.operator(np.array([[.7, .1j, .05], [.2, .8, 0], [.1j, .05, .6]]), source=a)
    mapping = hb.identity_map(a & b)-.2*hb.kraus_map(k)
    result = hb.solve(mapping, rhs)
    assert context.materializations.get((96, 96), 0) == 0
    assert context.materializations.get((288, 288), 0) == 0
    assert_allclose(hb.matrix(mapping @ result)/scale, hb.matrix(rhs)/scale,
                    atol=3e-6 if precision == "fp32" else 2e-14,
                    rtol=4e-5 if precision == "fp32" else 5e-12)


def test_unresolved_exact_cancellation_is_not_a_qr_rank_proof(numerical):
    _, context = numerical
    system = space(40)
    u = np.arange(40)+.125j
    v = np.arange(40)[::-1]-.25j
    x = hb.ket(u, space=system) @ hb.dag(hb.ket(v, space=system))
    y = hb.ket(u.copy(), space=system) @ hb.dag(hb.ket(v.copy(), space=system))
    info = hb._core.outer_contraction_info(context, (x-y)._native_expression)
    assert not info["prepared"]

