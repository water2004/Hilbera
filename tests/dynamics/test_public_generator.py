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
    assert [(r.outcome, r.probability, r.state) for r in possibilities] == [
        ("ground", 0, None), ("excited", 1, None),
    ]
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
