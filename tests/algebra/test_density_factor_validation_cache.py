"""A successful joint-input check belongs to one immutable state and precision."""

import numpy as np
import pytest

import hilbera as hb


def _space():
    return hb.HilbertSpace(hb.Ket(), hb.Ket())


def test_joint_input_validation_reuse_cannot_cross_precision_or_state_identity():
    a, b = _space(), _space()
    # The selected FP32 state tolerance accepts this tiny negative eigenvalue;
    # FP64 must still perform its own stronger physical-input check.
    nearly_positive = hb.density(hb.operator([[1 + 2e-7, 0], [0, -2e-7]], source=a))
    state = hb.joint(nearly_positive, hb.density(b.basis[0]))
    identity = hb.identity_map(a & b)
    for _ in range(2):
        result = hb.apply(identity, state, precision="fp32")
        np.testing.assert_allclose(hb.matrix(result), hb.matrix(state), atol=2e-7)
    for _ in range(2):
        with pytest.raises(ValueError, match="positive semidefinite"):
            hb.apply(identity, state, precision="fp64")
    # Two negative declarations cannot acquire physical validity from their
    # positive tensor product or from a different state's successful check.
    invalid = hb.joint(hb.density(-hb.identity(a)), hb.density(-hb.identity(b)))
    for precision in ("fp32", "fp64"):
        with pytest.raises((ValueError, RuntimeError)):
            hb.apply(identity, invalid, precision=precision)


@pytest.mark.parametrize("precision,tolerance", [("fp32", 3e-6), ("fp64", 3e-13)])
def test_product_evolution_publishes_the_validated_density_root(precision, tolerance):
    from hilbera import _core
    a, b = _space(), _space()
    state = hb.joint(hb.density(a.basis[0]), hb.density(b.basis[1]))
    x = a.basis[0] @ hb.dag(a.basis[1]) + a.basis[1] @ hb.dag(a.basis[0])
    z = b.basis[0] @ hb.dag(b.basis[0]) - b.basis[1] @ hb.dag(b.basis[1])
    model = hb.coherent(x + z) + hb.dissipator(.3 * (a.basis[0] @ hb.dag(a.basis[1])))
    first = hb.evolve(state, model, .03, precision=precision)
    evidence = _core.expression_properties(first._native_expression)
    assert evidence["positive"] == "validated"
    assert evidence["normalized"] == "validated"
    assert evidence["projection"] == "unknown"
    # Public wrapping cannot replace the root already recorded by the Native
    # product and immutable-state validation caches.
    assert _core.expression_density(first._native_expression) is first._native_expression
    continued = hb.evolve(first, model, .02, precision=precision)
    reference = hb.evolve(state, model, .05, precision=precision)
    np.testing.assert_allclose(hb.matrix(continued), hb.matrix(reference), atol=tolerance)
