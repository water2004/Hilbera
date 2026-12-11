from math import exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.lowering import storage_owners


@pytest.fixture
def cuda():
    try:
        return execution("cuda", device=0, precision="fp32")
    except RuntimeError as error:
        if any(reason in str(error) for reason in ("has no CUDA backend", "no CUDA-capable device",
                "driver version is insufficient", "NVIDIA driver supporting CUDA 13.2")):
            pytest.skip(str(error))
        raise


def test_partial_configuration_and_runtime_random_streams():
    a, b = hb.Ket(), hb.Ket()
    hb.HilbertSpace(a, b)
    psi = (a + b) / sqrt(2)
    measurement = hb.Instrument({0: a @ hb.dag(a), 1: b @ hb.dag(b)})
    try:
        hb.configure(backend="native", precision="fp32", seed=431)
        single = execution()
        hb.configure()
        hb.configure(cpu_threads=hb.cpu_threads())
        assert execution() is single
        with pytest.raises(ValueError, match="device is only specified for the CUDA backend"):
            hb.configure(backend="native", device=0)
        with pytest.raises(ValueError, match="CUDA device must be a nonnegative ordinal"):
            hb.configure(device=-1)
        assert execution() is single
        expected = [hb.measure(psi, measurement)[0] for _ in range(12)]
        hb.configure(seed=431)
        measured = [hb.measure(psi, measurement)[0] for _ in range(5)]
        hb.configure(precision="fp64", seed=73)
        separate = hb.measure(psi, measurement)[0]
        hb.configure(precision="fp32")
        measured.extend(hb.measure(psi, measurement)[0] for _ in range(7))
        assert measured == expected and set(measured) == {0, 1}
        hb.configure(precision="fp64", seed=73)
        assert hb.measure(psi, measurement)[0] == separate
        with pytest.raises(ValueError, match="QuTiP supports fp64 only"):
            hb.evolve(psi, hb.coherent(hb.identity(a.space)), 0.1, backend="qutip", precision="fp32")
    finally:
        hb.configure(backend="native", precision="fp64")


def test_cross_precision_revalidates_states_and_keeps_branch_weight():
    a, b = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(a, b)
    P = b @ hb.dag(b)
    free = hb.coherent(P)
    psi = (a + b) / sqrt(2)
    stored = hb.evolve(hb.density(psi), free, .3, precision="fp32")
    moved = hb.transfer(stored, precision="fp64")
    assert isinstance(moved, hb.DensityOperator)
    assert not moved._positive_by_construction
    assert hb.measure(moved, hb.Instrument({0: hb.identity(space)}))[0] == 0
    assert_allclose(hb.matrix(hb.evolve(stored, free, .2, precision="fp64")),
                    [[.5, .5 * np.exp(.5j)], [.5 * np.exp(-.5j), .5]], atol=2e-7)

    weighted = hb.kraus_map([sqrt(.18) * hb.identity(space)], precision="fp32") @ stored
    upgraded = hb.transfer(weighted, precision="fp64")
    assert hb.trace(upgraded) == pytest.approx(.18, abs=1e-7)
    with pytest.raises(ValueError, match="trace one"):
        hb.evolve(hb.density(upgraded), free, .2)


def test_resident_cuda_continuation_and_same_device_precision_cast(cuda):
    a, b, vac, photon = (hb.Ket() for _ in range(4))
    matter, field = hb.HilbertSpace(a, b), hb.HilbertSpace(vac, photon)
    # A diagonal phase isolates state transport from Arnoldi's host-side
    # projected exponential, which does not download the state itself.
    phase = hb.coherent(b @ hb.dag(b))
    initial = (a + b) / sqrt(2)
    probe = hb.Instrument({0: hb.dag(vac), 1: hb.dag(photon)})
    cpu = hb.evolve(initial, phase, .1, backend="native", precision="fp64")
    double = execution("cuda", device=0, precision="fp64")
    downloads = (cuda.runtime.host_download_count, double.runtime.host_download_count)
    try:
        hb.configure(backend="native", precision="fp32")
        hb.configure(device=0)
        hb.configure(cpu_threads=hb.cpu_threads())
        assert execution() is execution(device=0) is cuda
        hb.configure(backend="native", precision="fp64")
        psi = hb.sample_evolution(cpu, phase, .2, device=0, precision="fp32")
        assert storage_owners(psi._expression) == {cuda}
        psi = hb.sample_evolution(psi, phase, .2)
        joint = hb.joint(psi, vac)
        outcome, psi = hb.measure(joint, probe, precision="fp64")
        assert outcome == 0 and psi.space is matter
        assert storage_owners(psi._expression) == {double}
        reduced = hb.partial_trace(joint, over=field)
        assert storage_owners(reduced._expression) == {cuda}
        P = initial @ hb.dag(initial)
        assert hb.expectation(psi, P).real == pytest.approx(abs((1 + np.exp(-.5j)) / 2)**2, abs=2e-7)
        continued = hb.evolve(psi, phase, .2)
        assert (cuda.runtime.host_download_count, double.runtime.host_download_count) == downloads
        cpu_again = hb.evolve(continued, phase, .1, backend="native")
        assert hb.matrix(cpu_again).dtype == np.complex128
        assert_allclose(hb.matrix(cpu_again), np.array([[1], [np.exp(-.8j)]]) / sqrt(2), atol=2e-7)
    finally:
        hb.configure(backend="native", precision="fp64")


def test_heterogeneous_maps_stream_blocked_and_rectangular_stages(cuda):

    g, e, n0, n1, n2 = (hb.Ket() for _ in range(5))
    G, E, target = hb.HilbertSpace(g), hb.HilbertSpace(e), hb.HilbertSpace(n0, n1, n2)
    space = G | E
    excited = space.inclusion(E) @ e
    L = g @ hb.dag(e)
    decay = hb.dissipator(L)
    quiet = hb.evolution_map(decay, .2, no_jump=(L,), space=space, backend="native", precision="fp64")
    total = hb.evolution_map(decay, .4, space=space, device=0, precision="fp32")
    K = (n0 @ hb.dag(space.inclusion(G) @ g) + n1 @ hb.dag(excited)) / sqrt(2)
    output = hb.kraus_map([K], backend="cuda", precision="fp64")
    chain = output @ total @ quiet
    weight = .37 * exp(-.2) / 2
    expected = weight * np.diag([1 - exp(-.4), exp(-.4), 0])
    rho = .37 * hb.density(excited)

    contexts = [execution("native", precision="fp64")._native, cuda._native,
                execution("cuda", device=0, precision="fp64")._native]
    materializations = [context.map_cache_info["materializations"] for context in contexts]
    actual = chain @ rho
    assert actual.source is actual.target is target
    assert storage_owners(actual._expression) == {execution("cuda", device=0, precision="fp64")}
    assert hb.trace(actual) == pytest.approx(weight, abs=1e-7)
    assert [context.map_cache_info["materializations"] for context in contexts] == materializations
    assert_allclose(hb.matrix(actual), expected, atol=1e-7)
    assert_allclose(hb.matrix(chain) @ hb.matrix(rho).ravel(order="F"), expected.ravel(order="F"), atol=1e-7)


def test_map_arithmetic_and_solve_resolve_conflicting_executions(cuda):
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    L = g @ hb.dag(e)
    decay = hb.dissipator(L)
    quiet = hb.evolution_map(decay, .2, no_jump=(L,), backend="native", precision="fp64")
    total = hb.evolution_map(decay, .2, backend="cuda", precision="fp32")
    click = total - quiet
    rho = .37 * hb.density(e)
    with pytest.raises(ValueError, match="conflicting numerical backend"):
        click @ rho
    with pytest.raises(ValueError, match="conflicting numerical precision"):
        hb.apply(click, rho, backend="native")
    settings = dict(backend="native", precision="fp64")
    result = hb.apply(click, rho, **settings)
    assert_allclose(hb.matrix(result), np.diag([.37 * (1 - exp(-.2)), 0]), atol=1e-7)
    M = hb.identity_map(space) - click
    solution = hb.solve(M, rho, **settings)
    assert hb.matrix(solution).dtype == np.complex128
    assert hb.trace(solution) == pytest.approx(.37 * (2 - exp(-.2)), abs=2e-7)
    assert_allclose(hb.matrix(hb.apply(M, solution, **settings)), hb.matrix(rho), atol=2e-7)


def test_map_defaults_and_factor_cache_follow_the_effective_environment():

    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    decay = hb.dissipator(g @ hb.dag(e))
    step = hb.evolution_map(decay, .2)
    pinned = hb.evolution_map(decay, .2, backend="native", precision="fp64")
    rhs = hb.density(e)
    native = execution("native", precision="fp64")._native
    before = native.map_cache_info["factorizations"]
    try:
        hb.configure(precision="fp32")
        result = step @ rhs
        first = hb.solve(pinned, rhs)
        hb.configure(precision="fp64")
        assert hb.matrix(step @ result).dtype == np.complex64
        assert hb.matrix(step @ rhs).dtype == np.complex128
        assert_allclose(hb.matrix(hb.solve(pinned, rhs)), hb.matrix(first))
        assert native.map_cache_info["factorizations"] == before + 1
    finally:
        hb.configure(backend="native", precision="fp64")
