"""A placed expression supplies one reusable exact tensor-support conclusion."""

import gc

import numpy as np
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.linear import from_native


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def test_tensor_fact_is_shared_by_model_grouping_maps_and_spectral_preparation():
    a, b, c = space(3), space(4), space(5)
    local = hb.operator([[.2, .3j, 0], [-.3j, .4, .1], [0, .1, .7]], source=a)
    expression = hb.identity(a & b & c) @ (local @ local + .3*local)
    native = hb._core.expression_resolve(expression._native_expression)
    expression = from_native(native)
    axes, reduced = hb._core.tensor_action(native)
    assert axes == [0] and reduced.source == reduced.target == a._native
    before = hb._core.tensor_analysis_cache_info()
    terms = hb._core.local_terms((a & b & c)._native, [native], [])
    assert terms[2][0] is reduced
    proof = hb._core.map_tensor_factor(hb.kraus_map(expression)._native.bind((a & b & c)._native))
    assert proof.children[0].amplitudes[0] is reduced
    after = hb._core.tensor_analysis_cache_info()
    assert after["hits"] >= before["hits"] + 2
    assert after["bytes"] <= after["byte_limit"]

    values, states = hb.eigh(expression)
    reference = np.linalg.eigvalsh(hb.matrix(local) @ hb.matrix(local) + .3*hb.matrix(local))
    assert_allclose(values, np.repeat(reference, b.dim*c.dim), atol=2e-12)
    for index in (0, 17, len(values)-1):
        vector = hb.matrix(states[index])
        assert_allclose(hb.matrix(expression) @ vector, values[index]*vector, atol=2e-12)


def test_fact_scope_distinguishes_identity_tensor_from_zero_sector_extension():
    a, b = space(2), space(3)
    local = hb.operator([[.5, .1j], [.2, .7]], source=a)
    product = hb._core.expression_place_square(local._native_expression, (a & b)._native)
    direct_sum = hb._core.expression_place_square(local._native_expression, (a | b)._native)
    product_axes, product_local = hb._core.tensor_action(product)
    sum_axes, sum_local = hb._core.tensor_action(direct_sum)
    assert product_axes == [0]
    assert product_local.source == a._native
    assert sum_local.source == (a | b)._native
    assert_allclose(hb.matrix(from_native(sum_local)), hb.matrix(local, space=a | b), atol=0)
    assert_allclose(hb.matrix(from_native(product_local)), hb.matrix(local), atol=0)


def test_tensor_cache_is_bounded_and_does_not_become_a_permanent_identity_registry():
    a = space(2)
    roots = [hb.operator(np.eye(2)*(index+1), source=a) for index in range(600)]
    for root in roots:
        hb._core.tensor_action(root._native_expression)
    populated = hb._core.tensor_analysis_cache_info()
    assert populated["entries"] <= populated["entry_limit"]
    assert populated["bytes"] <= populated["byte_limit"]
    del root, roots
    gc.collect()
    remaining = hb._core.tensor_analysis_cache_info()
    assert remaining["entries"] < populated["entries"]
