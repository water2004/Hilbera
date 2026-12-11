from hilbera import joint as joint_state
from math import exp, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from hilbera import (
    HilbertSpace, Ket, SpaceError, coherent, dag,
    density, dissipator, evolution_map, evolve, sample_evolution, matrix, identity, trace,
)
from hilbera import _core
from hilbera.backends import BUILTINS, Backend
from hilbera.dynamics.preparation import prepare_dynamics
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms
from hilbera.algebra.linear import from_node
from hilbera.algebra.placement import place_amplitude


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
    psi = ((joint_state(joint_state(a0, b0), c0)) + 1j * (joint_state(joint_state(a1, b1), c1))) / sqrt(2)
    expected = -1j * ((joint_state(joint_state(a1, b1), c0)) + 1j * (joint_state(joint_state(a0, b0), c1))) / sqrt(2)

    assert model.space is None
    with pytest.raises(SpaceError, match="source"):
        _ = evolution_map(model, 1).source
    for endpoint in (evolve(psi, model, 1, backend=backend),
                     sample_evolution(psi, model, 1, backend=backend, rng=np.random.default_rng(42))):
        assert isinstance(endpoint, Ket)
        assert endpoint.space == psi.space
        assert_allclose(matrix(endpoint), matrix(expected), rtol=0, atol=2e-9)

    assert_allclose(matrix(evolution_map(model, 0, space=A & B, backend=backend) @ density(joint_state(b0, a0))),
                    matrix(density(joint_state(a0, b0))))


def test_contextual_decay_channels_remain_independent(backend):
    A, a0, a1 = _qubit()
    B, b0, b1 = _qubit()
    l_a, l_b = a0 @ dag(a1), b0 @ dag(b1)
    model = dissipator(l_a) + dissipator(l_b)
    initial = joint_state(a1, b1)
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
    bound_a = from_node(place_amplitude(l_a._expression, A & B))
    for selector in (l_a, bound_a):
        quiet = evolution_map(model, duration, no_jump=(selector,), backend=backend) @ density(initial)
        assert_allclose(matrix(quiet), np.diag([0, 0, survival * decay, survival**2]), atol=2e-9)
        assert trace(quiet) == pytest.approx(survival)
    for selectors in ((a0 @ dag(a1),), (l_a, bound_a)):
        with pytest.raises(ValueError, match="distinct collapse"):
            evolution_map(model, 0, no_jump=selectors, space=A & B).source
    duplicate = dissipator(l_a) + dissipator(bound_a)
    with pytest.raises(ValueError, match="distinct collapse"):
        evolution_map(duplicate, 0, no_jump=(l_a,), space=A & B).source


def test_local_trajectory_preserves_spectator_coherence(backend):
    A, a0, a1 = _qubit()
    _, b0, b1 = _qubit()
    l_a = a0 @ dag(a1)
    spectator = (b0 + 1j * b1) / sqrt(2)
    initial = joint_state(spectator, a1)
    model = dissipator(l_a)
    explicit = dissipator(l_a @ identity(initial.space))
    kwargs = dict(backend=backend, start=0.35)
    result = sample_evolution(initial, model, 0.7, rng=np.random.default_rng(97), **kwargs)
    reference = sample_evolution(initial, explicit, 0.7, rng=np.random.default_rng(97), **kwargs)
    assert isinstance(result, Ket)
    assert result.space == spectator.space & A
    assert_allclose(matrix(result), matrix(reference), atol=2e-9)


@pytest.mark.parametrize("backend", ["native", "qutip"])
def test_invalid_placements_are_rejected_even_for_zero_duration(backend):
    A, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    h_a = a1 @ dag(a1)
    model = coherent(h_a)
    with pytest.raises(SpaceError):
        evolve(b0, model, 0, backend=backend)
    with pytest.raises(SpaceError):
        sample_evolution(b0, model, 0, backend=backend, rng=np.random.default_rng(0))
    with pytest.raises(SpaceError):
        joint_state(a0, a1)
    with pytest.raises(SpaceError):
        A | A
    with pytest.raises(TypeError, match="layout"):
        evolution_map(model, 0, space=A, layout=B, backend=backend)
    for factory in (coherent, dissipator):
        with pytest.raises(SpaceError):
            evolve(joint_state(a0, b0), factory(b0 @ dag(a0)), 0, backend=backend)


def test_cross_sector_dissipation_preserves_spectator_coherence(backend):
    g, e, carbon, n0, n1 = (Ket() for _ in range(5))
    G, E, C, N = HilbertSpace(g), HilbertSpace(e), HilbertSpace(carbon), HilbertSpace(n0, n1)
    optical = G | E
    nv = C | optical
    psi_n = (n0 + 1j * n1) / sqrt(2)
    initial = joint_state(nv.inclusion(E) @ e, psi_n)
    final = joint_state(nv.inclusion(G) @ g, psi_n)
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
        assert result._native.full.space == bound.space._native
        component, = result._native.components
        _, kernel, channel_ids = component
        assert kernel.space == h.source._native
        assert not channel_ids
        preparations.append((bound.space, execution.precision))
        return result

    backend = Backend("recorded Native", prepare)
    evolve(joint_state(a0, b0), model, 0.2, backend=backend)
    bound_map = evolution_map(model, 0.2, backend=backend, space=a0.space & B)
    bound_map @ density(joint_state(a0, b0))
    sample_evolution(joint_state(a1, b0), model, 0.2, backend=backend, rng=np.random.default_rng(0))
    evolve(joint_state(a0, c0), model, 0.2, backend=backend)
    evolve(joint_state(a0, b0), model, 0.2, backend=backend, precision="fp32")
    evolve(joint_state(a0, b0), model, 0.2, backend=backend, precision="fp64")
    assert preparations == [(a0.space & B, "fp64"), (a0.space & C, "fp64"), (a0.space & B, "fp32")]


def test_native_keeps_a_shared_spectator_outside_the_resolved_active_union():
    g, e, s0, s1, vacuum, photon = (Ket() for _ in range(6))
    G, E = HilbertSpace(g), HilbertSpace(e)
    S, F = HilbertSpace(s0, s1), HilbertSpace(vacuum, photon)
    optical = G | E
    D = g @ dag(e)
    model = coherent(D + dag(D)) + dissipator(D @ (photon @ dag(vacuum)))
    full = prepare_dynamics(model, (optical & S) & F, execution("native"))
    native = full.generator._native
    assert native.full.space == ((optical & S) & F)._native
    component, = native.components
    _, kernel, channel_ids = component
    assert kernel.space == (optical & F)._native
    assert channel_ids == [0]
    assert _core.space_tensor_quotient(native.full.space, kernel.space) == S._native

    # The same trajectory on matter and field leaves the spectator's phase intact.
    gg = optical.inclusion(G) @ g
    spectator = (s0 + 1j * s1) / sqrt(2)
    run = sample_evolution(joint_state(joint_state(gg, spectator), vacuum), model, 0.7, rng=np.random.default_rng(17), backend="native")
    local = sample_evolution(joint_state(gg, vacuum), model, 0.7, backend="native", rng=np.random.default_rng(17))
    assert_allclose(matrix(run), matrix(joint_state(local, spectator)), atol=2e-9)


def test_automatic_coordinates_are_shared_by_evolution_and_maps(backend, monkeypatch):
    A, a0, a1 = _qubit()
    B, b0, _ = _qubit()
    l_a = a0 @ dag(a1)
    space = A & B
    model = dissipator(l_a)
    exe = execution(backend)
    if backend == "native":
        exe._native.clear()
        generator = _core.prepare_native(exe._native, model._native, space._native)
        assert generator.full.space == space._native
        assert _core.density_cache_info(exe._native) == (0, 0)
    else:
        # QuTiP remains a Python Backend: its adapter's flow cache is still
        # part of that language boundary and must retain its own contract.
        generator = prepare_dynamics(model, space, exe).generator
        prepared_type = type(generator)
        original = prepared_type.operator_flow
        built = []

        def operator_flow(prepared, coordinates, silent):
            built.append((prepared, coordinates))
            return original(prepared, coordinates, silent)

        monkeypatch.setattr(prepared_type, "operator_flow", operator_flow)
    initial = joint_state(a1, b0)
    op_map = evolution_map(model, 0.4, space=space, backend=backend)
    assert op_map.source == op_map.target == space
    if backend == "native":
        assert _core.density_cache_info(exe._native) == (0, 0)
    else:
        assert not built
    evolved = evolve(initial, model, 0.4, backend=backend)
    mapped = op_map @ density(initial)
    assert_allclose(matrix(evolved), matrix(mapped), atol=2e-9)
    if backend == "native":
        # Both ordinary calls preserve A/B and reuse the same local density
        # plan. Looking it up must not manufacture an unused joint plan.
        cache_info = _core.density_cache_info(exe._native)
        assert cache_info[0] > 0
        for result in (evolved, mapped):
            assert len(product_terms(result._expression).groups) == 2
        plans = []
        for local_space, state in ((A, a1),):
            prepared = _core.prepare_native(exe._native, model._native, local_space._native)
            coordinates = _core.effective_density_coordinates(
                local_space._native, prepared.full.coherent_terms, prepared.full.channels,
                _core.expression_support(density(state)._expression._native), ())
            assert coordinates.space == local_space._native and coordinates.dim == 2
            plan = _core.prepare_density(prepared, coordinates, ())
            assert _core.density_cache_info(exe._native) == cache_info
            assert _core.prepare_density(prepared, coordinates, ()) is plan
            plans.append((prepared, coordinates, plan))
        assert generator is _core.prepare_native(exe._native, model._native, space._native)
        assert generator.full.space == op_map.source._native == op_map.target._native
        plan_bytes = sum(plan.storage_bytes for _, _, plan in plans)
    else:
        assert len(built) == 1 and built[0][0] is generator
        prepared_count = len(built)
    evolve(initial, model, 0.4, backend=backend)
    op_map @ density(initial)
    if backend == "native":
        retained = _core.density_cache_info(exe._native)
        growth = sum(plan.storage_bytes for _, _, plan in plans) - plan_bytes
        # Any lazy endpoint growth belongs to these actual local plans. Both
        # entry points may already have prepared it before this snapshot.
        assert all(plan.diagnostics["dense"] for _, _, plan in plans)
        assert growth >= 0
        assert retained == (cache_info[0], cache_info[1] + growth)
        for prepared, coordinates, plan in plans:
            assert _core.prepare_density(prepared, coordinates, ()) is plan
        evolve(initial, model, 0.4, backend=backend)
        op_map @ density(initial)
        assert _core.density_cache_info(exe._native) == retained
    else:
        assert len(built) == prepared_count
    assert isinstance(sample_evolution(initial, model, 0.4, rng=np.random.default_rng(0), backend=backend), Ket)


def test_automatic_space_preserves_cross_sector_coherence_and_new_connections():
    A, a0, _ = _qubit()
    B, b0, _ = _qubit()
    space = A | B
    a, b = space.inclusion(A) @ a0, space.inclusion(B) @ b0
    model = coherent(a @ dag(a))
    result = evolve(density(a), model, 0.2)
    op_map = evolution_map(model, 0.2, space=space)
    assert op_map.source == op_map.target == space
    assert_allclose(matrix(result), matrix(op_map @ density(a)), atol=1e-12)

    coherent_input = (a + b) / sqrt(2)
    expected = density((np.exp(-.2j) * a + b) / sqrt(2))
    assert_allclose(matrix(evolve(density(coherent_input), model, 0.2)), matrix(expected), atol=1e-12)
    assert_allclose(matrix(op_map @ density(coherent_input)), matrix(expected), atol=1e-12)

    coupled = coherent(a @ dag(b) + b @ dag(a))
    expanded = evolve(result, coupled, 0.2)
    assert expanded.space == space
    expected = density(np.cos(.2) * a - 1j * np.sin(.2) * b)
    assert_allclose(matrix(expanded), matrix(expected), atol=1e-12)


def test_native_product_density_uses_local_support_for_either_coherent_spelling(monkeypatch):
    _, a0, a1 = _qubit()
    _, b0, b1 = _qubit()
    _, f0, f1 = _qubit()
    h_a = 0.8 * (a0 @ dag(a1) + a1 @ dag(a0))
    h_f = -0.3 * (f0 @ dag(f1) + f1 @ dag(f0))
    c = dissipator(a0 @ dag(a1))
    psi = ((joint_state(joint_state(a0, b0), f0)) + 1j * (joint_state(joint_state(a1, b1), f1))) / sqrt(2)
    expected = matrix(evolve(density(psi), coherent(h_a + h_f) + c, 0.4, backend="qutip"))

    from hilbera.backends import structured_density

    def obsolete_python_flow(*args, **kwargs):
        raise AssertionError("ordinary Native evolution must prepare density plans in C++")

    monkeypatch.setattr(structured_density, "DensityFlow", obsolete_python_flow)
    exe = execution("native")
    exe._native.clear()
    active_spaces = {a0.space._native, f0.space._native}
    for model in (coherent(h_a + h_f) + c, coherent(h_a) + coherent(h_f) + c, coherent(dag(h_a + h_f)) + c):
        prepared = _core.prepare_native(exe._native, model._native, psi.space._native)
        assert prepared.full.space == psi.space._native
        assert {kernel.space for _, kernel, _ in prepared.components} == active_spaces
        evolved = evolve(density(psi), model, .4, backend="native")
        mapped = evolution_map(model, .4, backend="native") @ density(psi)
        for result in (evolved, mapped):
            view = product_terms(result._expression)
            assert view is not None and len(view.groups) == 3 and len(view.terms) == 4
            assert_allclose(matrix(result), expected, atol=2e-9)
        before = _core.density_cache_info(exe._native)
        plans = []
        for _, kernel, _ in prepared.components:
            local_model = _core.make_dynamics(kernel.space, kernel.coherent_terms, kernel.channels)
            local = _core.prepare_native(exe._native, local_model, kernel.space)
            plan = _core.prepare_density(local, _core.DensityCoordinates(kernel.space), ())
            after = _core.density_cache_info(exe._native)
            if kernel.channels:
                # Recycling genuinely requires this local density plan.
                assert after == before
            else:
                # Coherent local outer factors now propagate as vectors. An
                # explicit density-plan request may therefore prepare it here.
                assert after[0] in (before[0], before[0] + 1)
                assert after[1] >= before[1]
            before = after
            assert plan.propagation_dimensions == [4]
            assert _core.prepare_density(local, plan.coordinates, ()) is plan
            plans.append((local, plan))
        old_bytes = sum(plan.storage_bytes for _, plan in plans)
        evolve(density(psi), model, .4, backend="native")
        evolution_map(model, .4, backend="native") @ density(psi)
        growth = sum(plan.storage_bytes for _, plan in plans) - old_bytes
        retained = _core.density_cache_info(exe._native)
        assert growth >= 0 and retained == (before[0], before[1] + growth)
        for local, plan in plans:
            assert _core.prepare_density(local, plan.coordinates, ()) is plan


def test_channel_physical_identities_survive_cache_eviction():
    A, g, e = _qubit()
    B, b0, b1 = _qubit()
    space = A & B
    first, second = g @ dag(e), b0 @ dag(b1)
    model = dissipator(first) + dissipator(second)
    initial = density(joint_state(e, b1))
    survival = exp(-0.5)
    expected = np.diag([0, 0, survival * (1 - survival), survival**2])
    assert_allclose(matrix(evolution_map(model, 0.5, no_jump=(first,)) @ initial), expected, atol=1e-12)
    context = execution("native")._native
    assert _core.density_cache_info(context)[0] > 0
    context.clear()
    assert _core.density_cache_info(context) == (0, 0)
    quiet = evolution_map(model, 0.5, no_jump=(first,))
    assert_allclose(matrix(quiet @ initial), expected, atol=1e-12)
    with pytest.raises(ValueError, match="distinct collapse"):
        evolution_map(model, 0, no_jump=(g @ dag(e),), space=space).source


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
            evolution_map(model, 0, no_jump=selectors, space=spin).source


def test_channel_identities_survive_regrouping_and_serialization():
    import pickle

    spin, g, e = _qubit()
    spectator, b, _ = _qubit()
    other, g2, e2 = _qubit()
    system = spin & spectator & other
    first, last = g @ dag(e), g2 @ dag(e2)
    model = dissipator(first) + dissipator(last)
    initial = density(joint_state(joint_state(e2, b), e))
    duration = .4
    survival = exp(-duration)
    reference = np.zeros(8)
    reference[4:6] = survival * (1 - survival), survival**2
    model, selector, initial = pickle.loads(pickle.dumps((model, first, initial)))
    quiet = evolution_map(model, duration, no_jump=(selector,)) @ initial
    assert_allclose(matrix(quiet), np.diag(reference), atol=1e-12)


def test_channel_scope_freezing_and_resident_transfer():
    from hilbera import Dynamics, at_time, t, transfer

    A, a, _ = _qubit()
    B, b, _ = _qubit()
    C, _, _ = _qubit()
    joint, extended = A | B, A | B | C
    amplitude = ((a @ dag(a)) + (b @ dag(b)))**0
    local = from_node(place_amplitude(amplitude._expression, joint))
    full = from_node(place_amplitude(amplitude._expression, extended))
    model = dissipator(local)
    with pytest.raises(ValueError, match="distinct collapse"):
        evolution_map(model, 0, no_jump=(full,), space=extended).source
    selector = from_node(place_amplitude(local._expression, extended))
    evolution_map(model, 0, no_jump=(selector,), space=extended).source

    resident = evolve(density(a), coherent(identity(A)), 0)
    moved = transfer(resident, precision="fp32")
    timed = (1 + t) * resident
    fixed = at_time(timed, 0)
    for declared in (dissipator(resident), Dynamics._from_terms(A, (), (resident._expression,))):
        evolution_map(declared, 0, no_jump=(moved,), space=A).source
    with pytest.raises(ValueError, match="distinct collapse"):
        evolution_map(dissipator(timed), 0, no_jump=(fixed,), space=A).source
    evolution_map(dissipator(timed), 0, no_jump=(timed,), space=A).source
