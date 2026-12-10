"""Native ownership and symbolic capacity at the public space boundary."""

from concurrent.futures import ThreadPoolExecutor
import gc
import pickle
from threading import Barrier
import weakref

import pytest

import hilbera as hb
from hilbera import _core
from hilbera.algebra import configurations as cfg
from hilbera.algebra.spaces import coordinate_at, coordinate_index, family, tensor_product


def primitive(dim=1):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dim)))


def test_symbolic_dimensions_survive_native_addressability_limits():
    left = [primitive() for _ in range(128)]
    right = [primitive() for _ in range(128)]
    space = tensor_product(*(a | b for a, b in zip(left, right)))
    assert space.dim == cfg.count(family(space)) == 2**128
    assert cfg.node_count(family(space)) == 257
    last = space.dim - 1
    assert coordinate_index(space, coordinate_at(space, last)) == last
    with pytest.raises(OverflowError, match="addressable native index range"):
        space._native.numeric_dim()
    restored = pickle.loads(pickle.dumps(space))
    assert restored == space and restored.dim == 2**128


def test_dimension_language_views_follow_native_values_after_restore():
    from hilbera.algebra.spaces import wrap_space

    a, b = primitive(3), primitive(2)
    for original in (a, a & b, a | b):
        restored = pickle.loads(pickle.dumps(original))
        recreated = wrap_space(restored._native)
        assert original.dim == restored.dim == recreated.dim == original._native.dim
        assert restored == original
        with pytest.raises(AttributeError):
            restored.dim = 10


def test_competing_basis_declarations_do_not_overwrite_physical_identity(monkeypatch):
    original = _core.expression_primitive_basis
    ready = Barrier(2)
    g, e = hb.Ket(), hb.Ket()

    def prepare(dimension):
        result = original(dimension)
        # Both callers passed the initial Python check before Native returned.
        ready.wait(timeout=10)
        return result

    monkeypatch.setattr(_core, "expression_primitive_basis", prepare)

    def declare():
        try:
            return hb.HilbertSpace(g, e)
        except hb.SpaceError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda _: declare(), range(2)))
    spaces = [value for value in results if isinstance(value, hb.HilbertSpace)]
    errors = [value for value in results if isinstance(value, hb.SpaceError)]
    assert len(spaces) == len(errors) == 1
    assert "already belongs" in str(errors[0])
    assert g.space is e.space is spaces[0]


def test_native_space_handles_outlive_python_views_without_a_registry():
    original = primitive(3)
    native = original._native
    reference = weakref.ref(original)
    del original
    gc.collect()
    assert reference() is None
    from hilbera.algebra.spaces import wrap_space
    recreated = wrap_space(native)
    assert recreated.dim == 3
    assert coordinate_index(recreated, coordinate_at(recreated, 2)) == 2
    assert recreated.basis[2].space == recreated


def test_restore_rejects_conflicting_metadata_for_one_live_identity():
    original = primitive(2)
    with pytest.raises(hb.SpaceError, match="inconsistent primitive dimensions"):
        _core.MathSpace.restore_primitive(original._identity, 3)


def test_cross_thread_restored_identity_cannot_change_basis_dimension():
    original = primitive(2)
    # Interning is weak and thread-local, so comparison must check exact
    # declaration metadata independently of a process-wide registry.
    with ThreadPoolExecutor(max_workers=1) as workers:
        altered = workers.submit(_core.MathSpace.restore_primitive, original._identity, 3).result()
    with pytest.raises(hb.SpaceError, match="inconsistent primitive dimensions"):
        original._native == altered
    with pytest.raises(hb.SpaceError, match="inconsistent primitive dimensions"):
        _core.space_tensor_quotient(original._native, altered)


def test_empty_family_unit_and_declared_one_dimension_have_distinct_meanings():
    empty, unit, declared = _core.MathSpace(), _core.MathSpace.unit(), primitive(1)._native
    assert empty.dim == 0 and empty.family.count == 0
    assert unit.dim == declared.dim == 1
    assert unit.family.count == declared.family.count == 1
    assert empty != unit and unit != declared and empty != declared
    assert empty.is_empty() and not empty.is_unit()
    assert unit.is_unit() and not declared.is_unit()
    assert empty.family != cfg.ONE


def test_native_space_restore_rejects_malformed_or_misordered_records():
    with pytest.raises(ValueError, match="archive record"):
        _core.configuration_restore((2, ((),)))
    # Node 3 declares z above child a, violating exact decision-variable order.
    with pytest.raises(ValueError, match="variable order"):
        _core.configuration_restore((3, ((0, ("a", 0), 0, 1), (0, ("z", 0), 0, 2))))


def test_concurrent_native_set_and_context_operations_share_immutable_inputs():
    a, b, n = primitive(2), primitive(3), primitive(2)
    left, right = (a | b) & n, (a & n) | (b & n)
    def compute(_):
        before = _core.space_tensor_quotient(left._native, n._native)
        after = _core.space_intersection(left._native, right._native)
        return before == (a | b)._native, after == left._native, after.dim
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(compute, range(32))) == [(True, True, 10)] * 32


def test_old_native_space_schema_is_explicitly_rejected():
    from hilbera.algebra.spaces import _restore_primitive
    with pytest.raises(ValueError, match="serialized Hilbert-space schema"):
        _restore_primitive("hilbera.physical-space", 2, ("old", 0), 2)
