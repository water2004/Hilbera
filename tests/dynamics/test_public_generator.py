"""Public generator, interval and instrument contracts."""

import pickle
from math import exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb


@pytest.mark.parametrize("backend,precision,tolerance", [
    ("native", "fp64", 2e-9), ("native", "fp32", 5e-5), ("qutip", "fp64", 2e-8),
])
def test_piecewise_map_applies_ordered_pulses_with_no_jump_weight(backend, precision, tolerance):
    if backend == "qutip":
        pytest.importorskip("qutip")
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    lower = g @ hb.dag(e)
    x, z = lower + hb.dag(lower), g @ hb.dag(g) - e @ hb.dag(e)
    first = hb.time_coefficient(lambda time: float(time < 3.3))
    H = first * x + (1 - first) * z
    L = sqrt(.4) * hb.identity(space)
    model = hb.coherent(H) + hb.dissipator(L)
    map_ = hb.evolution_map(model, .8, start=3, breakpoints=[3.3], no_jump=model.channels[0],
                            backend=backend, precision=precision)
    unitary = expm(-.5j * np.diag([1, -1])) @ expm(-.3j * np.array([[0, 1], [1, 0]]))
    superoperator = exp(-.4 * .8) * np.kron(unitary.conj(), unitary)
    assert_allclose(hb.matrix(map_), superoperator, atol=tolerance)
    weighted = map_ @ (.23 * hb.density(g))
    assert_allclose(hb.matrix(weighted), (.23 * superoperator[:, 0]).reshape(2, 2, order="F"), atol=tolerance)


def test_symbolic_instrument_and_ordered_selectors_survive_pickling():
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    L = g @ hb.dag(e)
    model = hb.dissipator(L) + hb.dissipator(L)
    assert model.hamiltonian is None
    assert len(model.channels) == 2
    instrument = hb.Instrument({"ground": hb.dag(g), "excited": [hb.dag(e)]})
    model, instrument, state = pickle.loads(pickle.dumps((model, instrument, e)))
    branch = hb.evolution_map(model, .3, no_jump=1) @ hb.density(state)
    assert_allclose(hb.matrix(branch), np.diag([(1 - exp(-.6)) / 2, exp(-.6)]))
    possibilities = hb.measurement_outcomes(state, instrument)
    assert [(r.outcome, r.probability) for r in possibilities] == [("ground", 0), ("excited", 1)]
    assert possibilities[0].state is None
    assert hb.scalar_value(possibilities[1].state) == 1
    with pytest.raises(ValueError, match="distinct collapse"):
        hb.evolution_map(model, .3, no_jump=model.channels[0]) @ hb.density(state)


def test_failed_backend_selection_preserves_thread_limit(monkeypatch):
    from hilbera.numerics import execution

    before = hb.cpu_threads()
    settings = execution.execution_defaults()

    def unavailable(*args, **kwargs):
        raise RuntimeError("requested backend is unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(execution, "_execution", unavailable)
        with pytest.raises(RuntimeError, match="unavailable"):
            hb.configure(backend="cuda", precision="fp32", cpu_threads=2 if before == 1 else 1)
    assert hb.cpu_threads() == before
    assert execution.execution_defaults() == settings


@pytest.mark.parametrize("backend", ["native", "qutip"])
def test_sampling_operations_require_finite_real_rng_draws(backend):
    from types import SimpleNamespace

    if backend == "qutip":
        pytest.importorskip("qutip")
    g, e = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(g, e)
    model = hb.dissipator(hb.identity(space))
    instrument = hb.Instrument({0: hb.identity(space)})
    operations = (
        lambda rng: hb.measure(g, instrument, backend=backend, rng=rng),
        lambda rng: hb.sample_evolution(g, model, .1, backend=backend, rng=rng),
    )
    for value in (False, "0.5", .5 + 0j, np.nan, -1., 1.):
        rng = SimpleNamespace(random=lambda: value)
        for operation in operations:
            with pytest.raises((TypeError, ValueError), match="random stream"):
                operation(rng)


def test_serialized_builtin_backend_keeps_its_storage_selection():
    from hilbera.backends import BUILTINS
    from hilbera.dynamics.preparation import adapter_and_backend

    for name, builtin in BUILTINS.items():
        restored = pickle.loads(pickle.dumps(builtin))
        assert adapter_and_backend(restored) == (None, name)


def test_no_jump_scalar_errors_explain_supported_selectors():
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    model = hb.dissipator(g @ hb.dag(e))
    for selector in (.5, "", b""):
        with pytest.raises(TypeError, match="channel index, amplitude"):
            hb.evolution_map(model, .1, no_jump=selector)

    for breaks in (3, "", b""):
        for operation in (hb.evolve, hb.sample_evolution):
            with pytest.raises(TypeError, match="iterable of absolute times"):
                operation(g, model, .1, breakpoints=breaks)
        with pytest.raises(TypeError, match="iterable of absolute times"):
            hb.evolution_map(model, .1, breakpoints=breaks)
