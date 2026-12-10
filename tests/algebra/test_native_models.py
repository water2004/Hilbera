"""Native model ownership and shared mathematical binding contracts."""

from concurrent.futures import ThreadPoolExecutor
import gc
import pickle
import weakref

import pytest

import hilbera as hb


def space():
    return hb.HilbertSpace(hb.Ket(), hb.Ket())


def test_native_evolution_options_keep_default_and_batched_construction():
    import numpy as np
    from numpy.testing import assert_allclose
    from hilbera import _core
    from hilbera.algebra.expression import wrap_expression
    from hilbera.algebra.linear import from_node
    from hilbera.numerics.execution import execution

    ground, excited = space().basis
    model = hb.coherent(.5 * (ground @ hb.dag(excited) + excited @ hb.dag(ground)))
    original = _core.EvolutionOptions()
    original.duration = .3
    batched = _core.EvolutionOptions(0., .3, 1e-9, 1e-11, float("inf"), ((0., .3),))
    expected = [np.cos(.15), -1j * np.sin(.15)]
    for options in (original, batched):
        native = _core.evolve_native(execution()._native, ground._expression._native,
                                     model._native, options, True)
        assert_allclose(hb.matrix(from_node(wrap_expression(native))).ravel(), expected, atol=2e-12)


def test_interval_retains_native_model_without_retaining_its_python_wrapper():
    system = space()
    model = hb.coherent(hb.identity(system))
    handle = model._native
    identifier = handle.id
    reference = weakref.ref(handle)
    mapping = hb.evolution_map(model, .25, space=system)
    del model, handle
    gc.collect()
    assert reference() is None
    assert mapping._native.interval.model.id == identifier
    assert mapping.source == mapping.target == system


def test_map_and_instrument_children_have_native_shared_ownership():
    system = space()
    instrument = hb.Instrument({("label", 1): hb.identity(system)})
    handle = instrument._native
    reference = weakref.ref(handle)
    branch = hb.instrument_map(instrument, ("label", 1))
    identifier = handle.id
    del instrument, handle
    gc.collect()
    assert reference() is None
    assert branch._native.instrument.id == identifier

    child = hb.identity_map(system)
    handle = child._native
    reference = weakref.ref(handle)
    parent = child + branch
    del child, handle
    gc.collect()
    assert reference() is None
    assert parent.source == parent.target == system


def test_extending_bound_map_releases_the_native_child_graph():
    class Coefficient:
        def __call__(self, time):
            return 1 + time

    active, spectator = space(), space()
    coefficient = Coefficient()
    reference = weakref.ref(coefficient)
    amplitude = hb.time_coefficient(coefficient) * hb.identity(active)
    original = hb.kraus_map(amplitude, source=active)
    bound = original._native.bind(active._native)
    extended = bound.bind((active & spectator)._native)
    assert extended.kind == "local" and extended.children[0].id == bound.id
    del coefficient, amplitude, original, bound
    gc.collect()
    assert reference() is not None  # The extended native child still owns it.
    del extended
    gc.collect()
    assert reference() is None  # No child -> cached extension -> child cycle.


def test_concurrent_native_model_binding_reuses_exact_endpoints():
    active, spectator = space(), space()
    a, b = active.basis
    amplitude = a @ hb.dag(b)
    model = hb.coherent(amplitude + hb.dag(amplitude)) + hb.dissipator(amplitude)
    joint = active & spectator
    def bind(_):
        result = model._native.on(joint._native)
        return result.id, result.coherent[0].id, result.collapse[0].id
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(bind, range(24)))
    assert len(set(results)) == 1
    assert model.space == active


def test_model_pickle_preserves_ordered_amplitude_selector_aliases():
    system = space()
    a, b = system.basis
    amplitude = a @ hb.dag(b)
    model = hb.dissipator(amplitude) + hb.dissipator(2 * amplitude)
    mapping = hb.evolution_map(model, .1, no_jump=(amplitude,), space=system)
    restored_system, restored_model, restored_amplitude, restored_map = pickle.loads(
        pickle.dumps((system, model, amplitude, mapping)))
    assert restored_system == system
    assert restored_map.source == restored_map.target == system
    assert len(restored_model.channels) == 2
    from hilbera import _core
    bound = restored_model._native.on(restored_system._native)
    assert _core.dynamics_silent_channels(bound, (restored_amplitude._expression._native,)) == [0]


def test_native_model_rejects_old_serialization_versions():
    from hilbera.dynamics.model import _restore_dynamics
    with pytest.raises(ValueError, match="serialized Dynamics schema"):
        _restore_dynamics(0, None, (), ())
