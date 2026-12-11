"""Ownership and language-boundary contracts for the shared native DAG."""

from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import pickle
import weakref

import numpy as np
from numpy.testing import assert_allclose
import pytest

import hilbera as hb
from hilbera.algebra.expression import Expression, wrap_expression


def test_native_children_outlive_their_python_expression_views():
    child = hb.sin(hb.t + .25)
    reference = weakref.ref(child._expression)
    native_reference = weakref.ref(child._expression._native)
    child_id = child._expression._native.id
    expression = child * child + 2
    del child
    gc.collect()
    assert reference() is None
    assert native_reference() is None
    native_product = expression._expression._native.args[0]
    native_child = native_product.args[0]
    assert native_child.id == child_id == native_product.args[1].id
    assert hb.scalar_value(expression, time=.3) == pytest.approx(np.sin(.55)**2 + 2)
    assert wrap_expression(native_child)._native.id == child_id


def test_native_endpoint_binding_and_time_freezing_do_not_read_python_children(monkeypatch):
    a = hb.HilbertSpace(hb.Ket(), hb.Ket())
    b = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    local_a = a.basis[0] @ hb.dag(a.basis[1])
    local_b = b.basis[1] @ hb.dag(b.basis[2])
    expression = hb.cos(hb.t) * local_a + hb.sin(2 * hb.t) * local_b
    ma = np.array([[0, 1], [0, 0]])
    mb = np.zeros((3, 3))
    mb[1, 2] = 1
    expected = np.cos(.31) * np.kron(ma, np.eye(3)) + np.sin(.62) * np.kron(np.eye(2), mb)

    def forbidden(_):
        raise AssertionError("native execution requested a Python expression traversal")

    with monkeypatch.context() as context:
        context.setattr(Expression, "args", property(forbidden))
        assert_allclose(hb.matrix(expression, space=a & b, time=.31), expected)


def test_shared_native_scalar_program_is_safe_during_concurrent_evaluation():
    expression = hb.exp(1.3j * hb.t) + hb.cos(.7 * hb.t) ** 2
    times = np.linspace(-.4, .7, 32)
    with ThreadPoolExecutor(max_workers=4) as workers:
        values = list(workers.map(lambda time: hb.scalar_value(expression, time=float(time)), times))
    assert_allclose(values, np.exp(1.3j * times) + np.cos(.7 * times)**2)


def test_time_freezing_does_not_promote_rounded_zero_to_an_exact_proof():
    from hilbera.numerics.support import support

    ground, excited = hb.HilbertSpace(hb.Ket(), hb.Ket()).basis
    transition = ground @ hb.dag(excited)
    for coefficient in (hb.t + 1e16 + 1 - 1e16, 1e-300 * (hb.t + 1) * 1e-300):
        fixed = hb.at_time(coefficient * transition, 0)
        assert_allclose(hb.matrix(fixed), 0, rtol=0, atol=0)
        assert support(fixed._expression) == frozenset({(0, 1)})
    exact_zero = hb.at_time(hb.sin(hb.t) * transition, 0)
    assert support(exact_zero._expression) == frozenset()

    seen = []

    def callback(time):
        seen.append(time)
        return 0.

    wave = hb.time_coefficient(callback)
    fixed = hb.at_time((wave + wave) * transition, 0)
    assert seen == [0.]
    assert_allclose(hb.matrix(fixed), 0, rtol=0, atol=0)
    assert support(fixed._expression) == frozenset({(0, 1)})
    assert seen == [0.]


def test_python_scalar_callback_can_reenter_and_preserves_its_exception():
    class CallbackFailure(Exception):
        pass

    def callback(time):
        if time < 0:
            raise CallbackFailure("callback detail")
        return hb.scalar_value(hb.t * 2 + 1, time=time)

    expression = hb.time_coefficient(callback) + 3j
    assert hb.scalar_value(expression, time=.4) == pytest.approx(1.8 + 3j)
    with pytest.raises(CallbackFailure, match="callback detail"):
        hb.scalar_value(expression, time=-.2)


def test_serialization_retains_shared_nodes_and_amplitude_declarations():
    space = hb.HilbertSpace(hb.Ket(), hb.Ket())
    amplitude = space.basis[0] @ hb.dag(space.basis[1])
    original, repeated = pickle.loads(pickle.dumps((amplitude, amplitude + amplitude)))
    assert repeated._expression.args[0] is original._expression
    assert repeated._expression.args[1] is original._expression
    assert original._expression.operand == amplitude._expression.operand
    assert_allclose(hb.matrix(repeated), 2 * hb.matrix(amplitude))


def test_typed_views_preserve_aliases_without_owning_their_wrapper():
    from hilbera.algebra.linear import from_node

    g, e = hb.HilbertSpace(hb.Ket(), hb.Ket()).basis
    expression = (g @ hb.dag(e))._expression
    view = from_node(expression)
    assert from_node(wrap_expression(expression._native)) is view
    assert from_node(g._expression) is g
    copied = copy.copy(view)
    assert copied is not view and from_node(expression) is view
    del copied
    reference = weakref.ref(view)
    del view
    gc.collect()
    assert reference() is None
    assert isinstance(from_node(expression), hb.Operator)
    assert_allclose(hb.matrix(from_node(expression)), [[0, 1], [0, 0]])


def test_direct_coefficient_and_dagger_bindings_keep_exact_declared_amplitudes():
    from hilbera.numerics.support import support

    g, e = hb.HilbertSpace(hb.Ket(), hb.Ket()).basis
    transition = g @ hb.dag(e)
    for coefficient in (2, 2.5, 1 + 2j, np.float64(.75), np.complex128(2 - 1j)):
        scaled = coefficient * transition
        assert_allclose(hb.matrix(scaled), complex(coefficient) * hb.matrix(transition))
        assert_allclose(hb.matrix(transition / coefficient), hb.matrix(transition) / complex(coefficient))
    cancelled = (1e16 + hb.t + 1 - 1e16) * transition
    assert support(hb.at_time(cancelled, 0)._expression) == frozenset({(0, 1)})
    repeated = hb.dag(hb.dag(transition))
    assert_allclose(hb.matrix(repeated), hb.matrix(transition))
    assert repeated._expression.operand != transition._expression.operand
    with pytest.raises(TypeError):
        True * transition


def test_old_python_expression_serialization_is_explicitly_rejected():
    expression = hb.sin(hb.t)._expression
    with pytest.raises(ValueError, match="serialized expression schema"):
        expression.__setstate__({"operation": "time", "args": ()})


class _CyclicCallback:
    def __call__(self, time):
        return 1 + .2 * time


def test_callback_self_capture_is_collected_without_losing_shared_native_roots():
    callback = _CyclicCallback()
    coefficient = hb.time_coefficient(callback)
    callback.root = coefficient + 2
    surviving = hb.cos(coefficient)
    reference = weakref.ref(callback)
    root_reference = weakref.ref(callback.root)
    del callback, coefficient
    gc.collect()
    assert reference() is not None
    assert hb.scalar_value(surviving, time=.3) == pytest.approx(np.cos(1.06))
    del surviving
    gc.collect()
    assert reference() is None
    assert root_reference() is None


def test_prepared_generator_keeps_callback_alive_and_releases_its_cycle():
    from hilbera import _core
    from hilbera.backends.native_generator import solver_options
    from hilbera.numerics.coordinates import export_array
    from hilbera.numerics.execution import execution
    from hilbera.numerics.lowering import lowerer

    system = hb.HilbertSpace(hb.Ket(), hb.Ket())
    callback = _CyclicCallback()
    model = hb.coherent(hb.time_coefficient(callback) * hb.identity(system))
    callback.root = model
    reference = weakref.ref(callback)
    model_reference = weakref.ref(model)
    exe = execution()
    prepared = _core.prepare_native(exe._native, model._native)
    core = prepared.full.core
    del callback, model, prepared
    gc.collect()
    assert reference() is not None
    values = lowerer(exe)(system.basis[0]._expression)
    result = core.coherent(values, solver_options(exe, 0, .1, 1e-10, 1e-12, None, timed=True))
    assert_allclose(export_array(exe, result).ravel(), [np.exp(-.101j), 0], atol=2e-11)
    del core
    gc.collect()
    assert reference() is None
    assert model_reference() is None


def test_erased_callback_still_has_visible_ownership_without_being_evaluated():
    class NeverCalled:
        def __call__(self, time):
            raise AssertionError("a zeroth power must not evaluate its child")

    system = hb.HilbertSpace(hb.Ket(), hb.Ket())
    callback = NeverCalled()
    identity = (hb.time_coefficient(callback) * hb.identity(system)) ** 0
    model = hb.coherent(identity)
    callback.root = model
    reference = weakref.ref(callback)
    assert not identity._expression._native.timed
    assert not identity._expression._native.has_callback
    assert identity._expression._native.owns_callback
    result = hb.evolve(system.basis[0], model, .1)
    assert_allclose(hb.matrix(result).ravel(), [np.exp(-.1j), 0], atol=2e-11)
    del callback, identity, model
    gc.collect()
    assert reference() is None


def test_external_backend_metadata_cycle_is_visible_to_python_gc():
    from hilbera.dynamics.backend import Backend

    class Factory:
        def __call__(self, *args, **kwargs):
            raise AssertionError("construction must not execute the external backend")

    system = hb.HilbertSpace(hb.Ket(), hb.Ket())
    factory = Factory()
    mapping = hb.evolution_map(hb.coherent(hb.identity(system)), .1, space=system,
                               backend=Backend("cycle-test", factory))
    factory.mapping = mapping
    reference = weakref.ref(factory)
    map_reference = weakref.ref(mapping)
    del factory, mapping
    gc.collect()
    assert reference() is None
    assert map_reference() is None


@pytest.mark.parametrize("kind", ["analysis", "products"])
def test_derived_native_views_anchor_callback_ownership(kind):
    from hilbera import _core

    a, b = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(2))
    callback = _CyclicCallback()
    if kind == "analysis":
        expression = hb.time_coefficient(callback) * hb.identity(a)
        owner = _core.LindbladAnalysis(a._native, [expression._expression._native], [])
    else:
        expression = hb.time_coefficient(callback) * (hb.joint(a.basis[0], b.basis[0]))
        owner = _core.product_terms(expression._expression._native)
    callback.root = owner
    reference = weakref.ref(callback)
    del expression, callback
    gc.collect()
    assert reference() is not None
    del owner
    gc.collect()
    assert reference() is None
