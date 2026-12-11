"""Language wrapper dispatch preserves Native roles and weak ownership."""

import gc
import pickle
import weakref

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.linear import from_native


@pytest.mark.parametrize("kind", ["ket", "bra", "scalar", "operator", "rectangular", "density"])
def test_wrapper_role_survives_collection_and_pickle_without_retaining_the_alias(kind):
    a = hb.HilbertSpace(hb.Ket(), hb.Ket())
    b = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    if kind == "ket":
        original = hb.ket([1, .2j], space=a)
        expected_type = hb.Ket
    elif kind == "bra":
        original = hb.dag(hb.ket([1, .2j], space=a))
        expected_type = hb.Bra
    elif kind == "scalar":
        ket = hb.ket([1, .2j], space=a)
        original = hb.dag(ket) @ ket
        expected_type = hb.Scalar
    elif kind == "rectangular":
        original = hb.operator(np.arange(6).reshape(3, 2), source=a, target=b)
        expected_type = hb.Operator
    elif kind == "operator":
        # Positivity alone does not declare the physical density role.
        original = hb.identity(a)
        expected_type = hb.Operator
    else:
        # A density declaration is a role, not a numerical PSD validation.
        original = hb.density(hb.operator([[1, 0], [0, -1]], source=a))
        expected_type = hb.DensityOperator
    export = hb.scalar_value if kind == "scalar" else hb.matrix
    expected = export(original)
    native = original._native_expression
    assert from_native(native) is original
    reference = weakref.ref(original)
    del original
    gc.collect()
    assert reference() is None
    restored = from_native(native)
    assert type(restored) is expected_type
    assert from_native(native) is restored
    unpickled = pickle.loads(pickle.dumps(restored))
    assert type(unpickled) is expected_type
    assert_allclose(export(unpickled), expected)
