"""Finite outer factors through deterministic no-recycling evolution."""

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


def test_no_jump_mixture_propagates_factors_and_joint_weight(numerical):
    from scipy.linalg import expm

    precision, context = numerical
    n = 48
    system = space(n)
    grid = np.arange(n)
    h = np.diag(.1*np.cos(grid))+.04*np.diag(np.ones(n-1), 1)+.04*np.diag(np.ones(n-1), -1)
    rates = .05+.12*(grid+1)/n
    loss = hb.operator(np.diag(np.sqrt(2*rates)), source=system)
    model = hb.coherent(hb.operator(h, source=system))+hb.dissipator(loss)
    u, v = np.exp(.13j*grid)/np.sqrt(n), np.exp(.27j*grid)/np.sqrt(n)
    rho = .7*hb.density(hb.ket(u, space=system))+.3*hb.density(hb.ket(v, space=system))
    quiet = hb.evolution_map(model, .73, no_jump=loss, space=system,
                             rtol=4e-5 if precision == "fp32" else 2e-9,
                             atol=4e-7 if precision == "fp32" else 2e-11)
    rt = execution("native", precision=precision).runtime
    rt.seed(283)
    next_random = rt.uniform()
    rt.seed(283)
    result = quiet @ rho
    assert rt.uniform() == next_random
    storage = hb._core.state_storage_info(result._native_expression)
    assert storage["resident_elements"] <= 2*n
    evolution = expm(.73*(-1j*h-np.diag(rates)))
    reference = evolution @ (.7*np.outer(u, u.conj())+.3*np.outer(v, v.conj())) @ evolution.conj().T
    actual = hb.matrix(result)
    assert_allclose(actual, reference, rtol=8e-5 if precision == "fp32" else 2e-9,
                    atol=8e-7 if precision == "fp32" else 2e-11)
    assert_allclose(hb.trace(result), np.trace(reference), rtol=4e-5 if precision == "fp32" else 2e-9)
    assert 0 < hb.trace(result).real < 1
    tiny = quiet @ (1e-20*rho)
    assert_allclose(hb.matrix(tiny)/1e-20, reference, rtol=8e-5 if precision == "fp32" else 2e-9,
                    atol=8e-7 if precision == "fp32" else 2e-11)


def test_remaining_recycling_is_not_dropped_to_keep_low_rank(numerical):
    precision, _ = numerical
    system = space(24)
    ground, excited = system.basis[:2]
    amplitude = ground @ hb.dag(excited)
    model = hb.dissipator(.6*amplitude)+hb.dissipator(.8*amplitude)
    result = hb.evolution_map(model, .7, no_jump=0, space=system) @ hb.density(excited)
    expected = np.zeros((24, 24))
    expected[1, 1] = np.exp(-.7)
    expected[0, 0] = .64*(1-np.exp(-.7))
    actual = hb.matrix(result)
    assert_allclose(actual, expected, rtol=4e-5 if precision == "fp32" else 2e-9,
                    atol=4e-7 if precision == "fp32" else 2e-11)
    assert np.linalg.matrix_rank(actual, tol=1e-6) == 2


def test_no_jump_budget_keeps_extreme_finite_weighted_terms():
    hb.configure(backend="native", precision="fp64", cpu_threads=1)
    n = 24
    system = space(n)
    grid = np.arange(n)
    vector = np.exp(.17j*grid)/np.sqrt(n)
    h = .03*grid
    rates = .1+.01*grid
    collapse = hb.operator(np.diag(np.sqrt(2*rates)), source=system)
    model = hb.coherent(hb.operator(np.diag(h), source=system))+hb.dissipator(collapse)
    propagation = hb.evolution_map(model, .4, no_jump=collapse, space=system,
                                   rtol=2e-8, atol=2e-10)
    evolved = np.exp(.4*(-1j*h-rates))*vector
    # Finite coefficient components whose complex modulus overflows must
    # still enter the full error budget. Tiny factors compensate that scale.
    small = hb.ket(1e-154*vector, space=system)
    value = (1.5e308+1.5e308j)*(small @ hb.dag(small))
    result = propagation @ value
    assert_allclose(hb.matrix(result), (1.5+1.5j)*np.outer(evolved, evolved.conj()),
                    rtol=3e-8, atol=3e-10)
    # This factor needs a positive subnormal absolute budget. Raising it to
    # min-normal would violate the final object's weighted error allocation.
    value = 1e300*(hb.ket(1e-300*vector, space=system) @ hb.dag(hb.ket(vector, space=system)))
    result = propagation @ value
    assert_allclose(hb.matrix(result), np.outer(evolved, evolved.conj()),
                    rtol=3e-8, atol=3e-10)
