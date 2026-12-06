from math import exp, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    NATIVE, QUTIP, HilbertSpace, Ket, OperatorSpace, SpaceError, coherent, compile, dag,
    density, dissipator, evolution_map, evolve, evolve_once, identity, matrix, on, reorder, trace,
)
from hilbera.dynamics.backend import Backend


@pytest.fixture(params=(NATIVE, QUTIP), ids=lambda backend: backend.name)
def backend(request):
    return request.param


def _qubit():
    g, e = Ket(), Ket()
    return HilbertSpace(g, e), g, e


def test_open_hamiltonian_resolves_from_entangled_state(backend):
    A, a0, a1 = _qubit()
    B, b0, b1 = _qubit()
    _, c0, c1 = _qubit()
    x_a = a0 @ dag(a1) + a1 @ dag(a0)
    x_b = b0 @ dag(b1) + b1 @ dag(b0)
    model = coherent(pi / 2 * (x_a @ x_b))
    psi = ((a0 & b0 & c0) + 1j * (a1 & b1 & c1)) / sqrt(2)
    expected = -1j * ((a1 & b1 & c0) + 1j * (a0 & b0 & c1)) / sqrt(2)

    assert model.space is None
    with pytest.raises(SpaceError, match="space context"):
        compile(model, backend=backend)
    compiled = compile(model, space=psi.space, backend=backend)
    assert compiled.model.space == psi.space
    assert compiled.model.coherent_terms[0].source == psi.space
    assert compiled.model.coherent_terms[0].target == psi.space
    for endpoint in (evolve(psi, model, 1, backend=backend),
                     evolve_once(psi, model, 1, backend=backend, rng=np.random.default_rng(42)),
                     evolve(psi, compiled, 1)):
        assert isinstance(endpoint, Ket)
        assert endpoint.space == psi.space
        assert_allclose(matrix(endpoint), matrix(expected), rtol=0, atol=2e-9)

    with pytest.raises(SpaceError):
        evolve(b0 & a0, compile(model, space=A & B, backend=backend), 0)


def test_contextual_decay_channels_remain_independent(backend):
    A, a0, a1 = _qubit()
    B, b0, b1 = _qubit()
    l_a, l_b = a0 @ dag(a1), b0 @ dag(b1)
    model = dissipator(l_a) + dissipator(l_b)
    initial = a1 & b1
    duration = 0.7
    survival = exp(-duration)
    decay = 1 - survival
    expected = np.diag([decay**2, decay * survival, survival * decay, survival**2])

    assert model.space is None
    compiled = compile(model, space=A & B, backend=backend)
    assert len(compiled.model.collapse_terms) == 2
    assert_allclose(matrix(evolve(initial, model, duration, backend=backend)), expected, atol=2e-9)
    assert_allclose(matrix(evolution_map(model, duration, space=A & B, backend=backend)
                           @ density(initial)), expected, atol=2e-9)

    # Selecting A alone leaves B's recycling intact, and does not normalize.
    bound_a = on(l_a, A & B)
    for selector in (l_a, bound_a):
        quiet = evolution_map(compiled, duration, no_jump=(selector,)) @ density(initial)
        assert_allclose(matrix(quiet), np.diag([0, 0, survival * decay, survival**2]), atol=2e-9)
        assert trace(quiet) == pytest.approx(survival)
    for selectors in ((a0 @ dag(a1),), (l_a, bound_a)):
        with pytest.raises(ValueError, match="distinct collapse"):
            compile(evolution_map(compiled, 0, no_jump=selectors))
    duplicate = compile(dissipator(l_a) + dissipator(bound_a), backend=backend)
    with pytest.raises(ValueError, match="distinct collapse"):
        compile(evolution_map(duplicate, 0, no_jump=(l_a,)))


def test_local_trajectory_preserves_spectator_coherence(backend):
    A, a0, a1 = _qubit()
    _, b0, b1 = _qubit()
    l_a = a0 @ dag(a1)
    spectator = (b0 + 1j * b1) / sqrt(2)
    initial = spectator & a1
    model = dissipator(l_a)
    explicit = dissipator(identity(spectator.space) & l_a)
    kwargs = dict(backend=backend, start=0.35)
    result = evolve_once(initial, model, 0.7, rng=np.random.default_rng(97), **kwargs)
    reference = evolve_once(initial, explicit, 0.7, rng=np.random.default_rng(97), **kwargs)
    assert isinstance(result, Ket)
    assert result.space == spectator.space & A
    assert_allclose(matrix(result), matrix(reference), atol=2e-9)


def test_invalid_placements_are_rejected_even_for_zero_duration(backend):
    A, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    h_a = a1 @ dag(a1)
    model = coherent(h_a)
    for state in (b0, a0 & a1, (A | A).left @ a0):
        with pytest.raises(SpaceError):
            evolve(state, model, 0, backend=backend)
        with pytest.raises(SpaceError):
            evolve_once(state, model, 0, backend=backend, rng=np.random.default_rng(0))
    with pytest.raises(SpaceError):
        compile(coherent(h_a & identity(B)), space=B & A, backend=backend)
    with pytest.raises(SpaceError):
        evolution_map(model, 0, space=A, layout=OperatorSpace(B), backend=backend)
    for factory in (coherent, dissipator):
        with pytest.raises(SpaceError, match="no placement"):
            evolve(a0 & b0, factory(b0 @ dag(a0)), 0, backend=backend)


def test_cross_sector_dissipation_preserves_spectator_coherence(backend):
    g, e, carbon, n0, n1 = (Ket() for _ in range(5))
    G, E, C, N = HilbertSpace(g), HilbertSpace(e), HilbertSpace(carbon), HilbertSpace(n0, n1)
    optical = G | E
    nv = C | optical
    psi_n = (n0 + 1j * n1) / sqrt(2)
    initial = (nv.right @ optical.right @ e) & psi_n
    final = (nv.right @ optical.left @ g) & psi_n
    L = sqrt(2) * (g @ dag(e))
    dynamics = dissipator(L)
    duration = 0.31
    survival = exp(-2 * duration)
    expected = survival * density(initial) + (1 - survival) * density(final)
    assert_allclose(matrix(evolve(initial, dynamics, duration, backend=backend)), matrix(expected), atol=2e-9)


def test_preparation_reuses_target_and_preserves_native_tensor_fast_path():
    _, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    C, c0, _ = _qubit()
    h = a1 @ dag(a1)
    model = coherent(h)
    preparations = []

    def prepare(bound):
        term, = bound.coherent_terms
        assert term.source == term.target == bound.space
        result = NATIVE.prepare(bound)
        assert result._kernel.model.space == h.source
        preparations.append(bound.space)
        return result

    backend = Backend("recorded Native", prepare)
    evolve(a0 & b0, model, 0.2, backend=backend)
    compile(model, space=a0.space & B, backend=backend)
    evolve_once(a1 & b0, model, 0.2, backend=backend, rng=np.random.default_rng(0))
    evolve(a0 & c0, model, 0.2, backend=backend)
    assert preparations == [a0.space & B, a0.space & C]


def test_native_keeps_a_shared_spectator_outside_the_resolved_active_union():
    g, e, s0, s1, vacuum, photon = (Ket() for _ in range(6))
    G, E = HilbertSpace(g), HilbertSpace(e)
    S, F = HilbertSpace(s0, s1), HilbertSpace(vacuum, photon)
    optical = G | E
    D = g @ dag(e)
    model = coherent(D + dag(D)) + dissipator(D & (photon @ dag(vacuum)))
    full = compile(model, space=(optical & S) & F, backend=NATIVE)
    assert full._prepared._kernel.model.space == optical & F

    # The same trajectory on matter and field leaves the spectator's phase intact.
    gg = optical.left @ g
    spectator = (s0 + 1j * s1) / sqrt(2)
    run = evolve_once((gg & spectator) & vacuum, full, 0.7, rng=np.random.default_rng(17))
    local = evolve_once(gg & vacuum, model, 0.7, backend=NATIVE, rng=np.random.default_rng(17))
    lift = reorder((optical & F) & S, (optical & S) & F, order=(0, 2, 1))
    assert_allclose(matrix(run), matrix(lift @ (local & spectator)), atol=2e-9)


def test_compiled_layout_is_shared_by_deterministic_evolution_and_maps(backend, monkeypatch):
    A, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    l_a = a0 @ dag(a1)
    layout = OperatorSpace(A & B)
    compiled = compile(dissipator(l_a), layout=layout, backend=backend)
    prepared_type = type(compiled._prepared)
    original = prepared_type.operator_flow
    built = []

    def operator_flow(prepared, layout, silent):
        built.append(prepared)
        return original(prepared, layout, silent)

    monkeypatch.setattr(prepared_type, "operator_flow", operator_flow)
    initial = a1 & b0
    op_map = evolution_map(compiled, 0.4)
    assert op_map.source_layout is op_map.target_layout is layout
    assert not built
    op_map = compile(op_map)
    assert_allclose(matrix(evolve(initial, compiled, 0.4)), matrix(op_map @ density(initial)), atol=2e-9)
    assert built == [compiled._prepared]
    assert isinstance(evolve_once(initial, compiled, 0.4, rng=np.random.default_rng(0)), Ket)


def test_compiled_block_layout_checks_state_and_generator_without_projecting():
    A, a0, _ = _qubit()
    B, b0, _ = _qubit()
    space = A | B
    layout = OperatorSpace(space, blocks=(A, B))
    a, b = space.left @ a0, space.right @ b0
    model = coherent(a @ dag(a))
    compiled = compile(model, layout=layout)
    assert compiled.backend is NATIVE
    result = evolve(a, compiled, 0.2)
    op_map = evolution_map(compiled, 0.2)
    assert op_map.source_layout is layout
    assert_allclose(matrix(result), matrix(op_map @ density(a)), atol=1e-12)

    with pytest.raises(ValueError, match="off-block"):
        evolve((a + b) / sqrt(2), compiled, 0.2)
    with pytest.raises(ValueError, match="blocked"):
        evolve_once(a, compiled, 0.2, rng=np.random.default_rng(0))
    with pytest.raises(SpaceError, match="different operator layout"):
        evolution_map(compiled, 0.2, layout=OperatorSpace(space))
    with pytest.raises(ValueError, match="different backend"):
        evolve(a, compiled, 0.2, backend=QUTIP)

    coupled = compile(coherent(a @ dag(b) + b @ dag(a)), layout=layout)
    with pytest.raises(ValueError, match="not invariant"):
        evolve(a, coupled, 0.2)

def test_native_full_density_uses_local_support_for_either_coherent_spelling(monkeypatch):
    _, a0, a1 = _qubit()
    _, b0, b1 = _qubit()
    _, f0, f1 = _qubit()
    h_a = 0.8 * (a0 @ dag(a1) + a1 @ dag(a0))
    h_f = -0.3 * (f0 @ dag(f1) + f1 @ dag(f0))
    c = dissipator(a0 @ dag(a1))
    psi = ((a0 & b0 & f0) + 1j * (a1 & b1 & f1)) / sqrt(2)
    expected = matrix(evolve(density(psi), coherent(h_a + h_f) + c, 0.4, backend=QUTIP))

    from hilbera.backends import native

    flow = native._DensityFlow
    active_spaces = {a0.space, f0.space}
    prepared_spaces = []

    def only_active(kernel, *args, **kwargs):
        assert kernel.model.space in active_spaces
        prepared_spaces.append(kernel.model.space)
        return flow(kernel, *args, **kwargs)

    monkeypatch.setattr(native, "_DensityFlow", only_active)
    for model in (coherent(h_a + h_f) + c, coherent(h_a) + coherent(h_f) + c):
        assert_allclose(matrix(evolve(density(psi), model, .4, backend=NATIVE)), expected, atol=2e-9)
        assert_allclose(matrix(evolution_map(model, .4, backend=NATIVE) @ density(psi)), expected, atol=2e-9)
    assert set(prepared_spaces) == active_spaces
