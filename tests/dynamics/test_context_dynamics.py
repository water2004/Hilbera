from math import exp, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    HilbertSpace, Ket, OperatorSpace, SpaceError, coherent, dag,
    density, dissipator, evolution_map, evolve, sample_evolution, matrix, on, reorder, trace,
)
from hilbera.backends import BUILTINS, Backend
from hilbera.dynamics.preparation import prepare_dynamics
from hilbera.numerics.execution import execution


@pytest.fixture(params=("native", "qutip"))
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
    with pytest.raises(SpaceError, match="source layout"):
        _ = evolution_map(model, 1).source_layout
    for endpoint in (evolve(psi, model, 1, backend=backend),
                     sample_evolution(psi, model, 1, backend=backend, rng=np.random.default_rng(42))):
        assert isinstance(endpoint, Ket)
        assert endpoint.space == psi.space
        assert_allclose(matrix(endpoint), matrix(expected), rtol=0, atol=2e-9)

    with pytest.raises(SpaceError):
        evolution_map(model, 0, space=A & B, backend=backend) @ density(b0 & a0)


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
    assert len(model.channels) == 2
    assert_allclose(matrix(evolve(initial, model, duration, backend=backend)), expected, atol=2e-9)
    assert_allclose(matrix(evolution_map(model, duration, space=A & B, backend=backend)
                           @ density(initial)), expected, atol=2e-9)

    # Selecting A alone leaves B's recycling intact, and does not normalize.
    bound_a = on(l_a, A & B)
    for selector in (l_a, bound_a):
        quiet = evolution_map(model, duration, no_jump=(selector,), backend=backend) @ density(initial)
        assert_allclose(matrix(quiet), np.diag([0, 0, survival * decay, survival**2]), atol=2e-9)
        assert trace(quiet) == pytest.approx(survival)
    for selectors in ((a0 @ dag(a1),), (l_a, bound_a)):
        with pytest.raises(ValueError, match="distinct collapse"):
            on(evolution_map(model, 0, no_jump=selectors), A & B)
    duplicate = dissipator(l_a) + dissipator(bound_a)
    with pytest.raises(ValueError, match="distinct collapse"):
        on(evolution_map(duplicate, 0, no_jump=(l_a,)), A & B)


def test_local_trajectory_preserves_spectator_coherence(backend):
    A, a0, a1 = _qubit()
    _, b0, b1 = _qubit()
    l_a = a0 @ dag(a1)
    spectator = (b0 + 1j * b1) / sqrt(2)
    initial = spectator & a1
    model = dissipator(l_a)
    explicit = dissipator(on(l_a, initial.space))
    kwargs = dict(backend=backend, start=0.35)
    result = sample_evolution(initial, model, 0.7, rng=np.random.default_rng(97), **kwargs)
    reference = sample_evolution(initial, explicit, 0.7, rng=np.random.default_rng(97), **kwargs)
    assert isinstance(result, Ket)
    assert result.space == spectator.space & A
    assert_allclose(matrix(result), matrix(reference), atol=2e-9)


def test_invalid_placements_are_rejected_even_for_zero_duration(backend):
    A, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    h_a = a1 @ dag(a1)
    model = coherent(h_a)
    for state in (b0, a0 & a1, (A | A).inclusion(0) @ a0):
        with pytest.raises(SpaceError):
            evolve(state, model, 0, backend=backend)
        with pytest.raises(SpaceError):
            sample_evolution(state, model, 0, backend=backend, rng=np.random.default_rng(0))
    with pytest.raises(SpaceError):
        on(evolution_map(coherent(on(h_a, A & B)), 0), B & A)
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
    initial = (nv.inclusion(1) @ optical.inclusion(1) @ e) & psi_n
    final = (nv.inclusion(1) @ optical.inclusion(0) @ g) & psi_n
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

    def prepare(bound, *, execution):
        term, = bound._coherent_terms
        assert term.source == term.target == bound.space
        result = BUILTINS["native"].prepare(bound, execution=execution)
        assert result._kernel.model.space == h.source
        preparations.append((bound.space, execution.precision))
        return result

    backend = Backend("recorded Native", prepare)
    evolve(a0 & b0, model, 0.2, backend=backend)
    bound_map = on(evolution_map(model, 0.2, backend=backend), a0.space & B)
    bound_map @ density(a0 & b0)
    sample_evolution(a1 & b0, model, 0.2, backend=backend, rng=np.random.default_rng(0))
    evolve(a0 & c0, model, 0.2, backend=backend)
    evolve(a0 & b0, model, 0.2, backend=backend, precision="fp32")
    evolve(a0 & b0, model, 0.2, backend=backend, precision="fp64")
    assert preparations == [(a0.space & B, "fp64"), (a0.space & C, "fp64"), (a0.space & B, "fp32")]


def test_native_keeps_a_shared_spectator_outside_the_resolved_active_union():
    g, e, s0, s1, vacuum, photon = (Ket() for _ in range(6))
    G, E = HilbertSpace(g), HilbertSpace(e)
    S, F = HilbertSpace(s0, s1), HilbertSpace(vacuum, photon)
    optical = G | E
    D = g @ dag(e)
    model = coherent(D + dag(D)) + dissipator(D @ (photon @ dag(vacuum)))
    full = prepare_dynamics(model, (optical & S) & F, execution("native"))
    assert full.generator._kernel.model.space == optical & F

    # The same trajectory on matter and field leaves the spectator's phase intact.
    gg = optical.inclusion(0) @ g
    spectator = (s0 + 1j * s1) / sqrt(2)
    run = sample_evolution((gg & spectator) & vacuum, model, 0.7, rng=np.random.default_rng(17), backend="native")
    local = sample_evolution(gg & vacuum, model, 0.7, backend="native", rng=np.random.default_rng(17))
    lift = reorder((optical & F) & S, (optical & S) & F, order=(0, 2, 1))
    assert_allclose(matrix(run), matrix(lift @ (local & spectator)), atol=2e-9)


def test_layout_is_shared_by_deterministic_evolution_and_maps(backend, monkeypatch):
    A, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    l_a = a0 @ dag(a1)
    layout = OperatorSpace(A & B)
    model = dissipator(l_a)
    generator = prepare_dynamics(model, layout.space, execution(backend)).generator
    prepared_type = type(generator)
    original = prepared_type.operator_flow
    built = []

    def operator_flow(prepared, layout, silent):
        built.append(prepared)
        return original(prepared, layout, silent)

    monkeypatch.setattr(prepared_type, "operator_flow", operator_flow)
    initial = a1 & b0
    op_map = evolution_map(model, 0.4, layout=layout, backend=backend)
    assert op_map.source_layout is op_map.target_layout is layout
    assert not built
    assert_allclose(matrix(evolve(initial, model, 0.4, layout=layout, backend=backend)),
                    matrix(op_map @ density(initial)), atol=2e-9)
    assert built == [generator]
    assert isinstance(sample_evolution(initial, model, 0.4, rng=np.random.default_rng(0), backend=backend), Ket)


def test_block_layout_checks_state_and_generator_without_projecting():
    A, a0, _ = _qubit()
    B, b0, _ = _qubit()
    space = A | B
    layout = OperatorSpace(space, blocks=(A, B))
    a, b = space.inclusion(0) @ a0, space.inclusion(1) @ b0
    model = coherent(a @ dag(a))
    result = evolve(a, model, 0.2, layout=layout)
    op_map = evolution_map(model, 0.2, layout=layout)
    assert op_map.source_layout is layout
    assert_allclose(matrix(result), matrix(op_map @ density(a)), atol=1e-12)

    with pytest.raises(ValueError, match="off-block"):
        evolve((a + b) / sqrt(2), model, 0.2, layout=layout)
    with pytest.raises(SpaceError, match="discard coordinates"):
        on(op_map, OperatorSpace(space))

    coupled = coherent(a @ dag(b) + b @ dag(a))
    with pytest.raises(ValueError, match="not invariant"):
        evolve(a, coupled, 0.2, layout=layout)

def test_native_full_density_uses_local_support_for_either_coherent_spelling(monkeypatch):
    _, a0, a1 = _qubit()
    _, b0, b1 = _qubit()
    _, f0, f1 = _qubit()
    h_a = 0.8 * (a0 @ dag(a1) + a1 @ dag(a0))
    h_f = -0.3 * (f0 @ dag(f1) + f1 @ dag(f0))
    c = dissipator(a0 @ dag(a1))
    psi = ((a0 & b0 & f0) + 1j * (a1 & b1 & f1)) / sqrt(2)
    expected = matrix(evolve(density(psi), coherent(h_a + h_f) + c, 0.4, backend="qutip"))

    from hilbera.backends import structured_density

    flow = structured_density.DensityFlow
    active_spaces = {a0.space, f0.space}
    prepared_spaces = []

    def only_active(kernel, *args, **kwargs):
        assert kernel.model.space in active_spaces
        prepared_spaces.append(kernel.model.space)
        return flow(kernel, *args, **kwargs)

    monkeypatch.setattr(structured_density, "DensityFlow", only_active)
    for model in (coherent(h_a + h_f) + c, coherent(h_a) + coherent(h_f) + c, coherent(dag(h_a + h_f)) + c):
        assert_allclose(matrix(evolve(density(psi), model, .4, backend="native")), expected, atol=2e-9)
        assert_allclose(matrix(evolution_map(model, .4, backend="native") @ density(psi)), expected, atol=2e-9)
    assert set(prepared_spaces) == active_spaces


def test_repeated_channel_scopes_survive_cache_eviction():
    from hilbera.algebra.placement import _named_binding, _place_axes, place
    from hilbera.dynamics.preparation import _preparer

    spin, g, e = _qubit()
    space = spin & spin
    decay = g @ dag(e)
    first, second = (on(decay, space, axes=(axis,)) for axis in (0, 1))
    model = dissipator(first) + dissipator(second)
    initial = density(e & e)
    survival = exp(-0.5)
    expected = np.diag([0, 0, survival * (1 - survival), survival**2])
    assert_allclose(matrix(evolution_map(model, 0.5, no_jump=(first,)) @ initial), expected, atol=1e-12)
    _preparer.cache_clear()
    _named_binding.cache_clear()
    place.cache_clear()
    _place_axes.cache_clear()
    selected = on(decay, space, axes=(0,))
    assert selected._expression is not first._expression
    quiet = evolution_map(model, 0.5, no_jump=(selected,))
    assert_allclose(matrix(quiet @ initial), expected, atol=1e-12)
    with pytest.raises(ValueError, match="distinct collapse"):
        on(evolution_map(model, 0, no_jump=(decay,)), space)


def test_duplicate_declarations_can_be_selected_by_slot():
    spin, g, e = _qubit()
    decay = g @ dag(e)
    model = dissipator(decay) + dissipator(decay)
    survival = exp(-2 * .4)
    for index in (0, 1, np.int64(1)):
        quiet = evolution_map(model, .4, no_jump=(index,)) @ density(e)
        assert_allclose(matrix(quiet), np.diag([(1 - survival) / 2, survival]), atol=1e-12)
    for selectors in ((decay,), (True,), (-1,), (2,), (0, 0)):
        with pytest.raises(ValueError, match="distinct collapse"):
            on(evolution_map(model, 0, no_jump=selectors), spin)


def test_channel_occurrences_survive_regrouping_and_serialization():
    import pickle

    spin, g, e = _qubit()
    spectator, b, _ = _qubit()
    pair = spin & spectator
    system = pair & spin
    decay = g @ dag(e)
    first = on(on(decay, pair), system)
    last = on(decay, system, axes=(2,))
    model = dissipator(first) + dissipator(last)
    initial = density(e & b & e)
    duration = .4
    survival = exp(-duration)
    reference = np.zeros(8)
    reference[4:6] = survival * (1 - survival), survival**2
    # The direct selector and the two-stage declaration share one physical site.
    selector = on(decay, system, axes=(0,))
    model, selector, initial = pickle.loads(pickle.dumps((model, selector, initial)))
    quiet = evolution_map(model, duration, no_jump=(selector,)) @ initial
    assert_allclose(matrix(quiet), np.diag(reference), atol=1e-12)


def test_channel_scope_freezing_and_resident_transfer():
    from hilbera import Dynamics, at_time, identity, t, transfer

    A, a, _ = _qubit()
    B, b, _ = _qubit()
    C, _, _ = _qubit()
    joint = A | B
    extended = joint | C
    # The two zeroth powers acquire different identities on the extra sector.
    amplitude = ((a @ dag(a)) + (b @ dag(b)))**0
    local = on(amplitude, joint)
    full = on(amplitude, extended)
    model = dissipator(local)
    # Explicit axes declare a local context for the polynomial before lifting it.
    tensor_local = on(amplitude, A & B)
    tensor_whole = (A & B) & A
    on(evolution_map(dissipator(tensor_local), 0,
                  no_jump=(on(amplitude, tensor_whole, axes=(0, 1)),)), tensor_whole)
    with pytest.raises(ValueError, match="distinct collapse"):
        on(evolution_map(model, 0, no_jump=(full,)), extended)
    on(evolution_map(model, 0, no_jump=(on(local, extended),)), extended)

    resident = evolve(density(a), coherent(identity(A)), 0)
    moved = transfer(resident, precision="fp32")
    timed = (1 + t) * resident
    fixed = at_time(timed, 0)
    for declared in (dissipator(resident), Dynamics._from_terms(A, (), (resident._expression,))):
        on(evolution_map(declared, 0, no_jump=(moved,)), A)
    with pytest.raises(ValueError, match="distinct collapse"):
        on(evolution_map(dissipator(timed), 0, no_jump=(fixed,)), A)
    on(evolution_map(dissipator(timed), 0, no_jump=(on(timed, A),)), A)
