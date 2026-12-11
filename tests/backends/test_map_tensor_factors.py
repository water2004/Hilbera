"""Exact tensor identities belong to the map, independent of a consuming RHS."""

from concurrent.futures import ThreadPoolExecutor
import gc

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb
from hilbera.numerics.execution import execution
from hilbera.numerics.factor_states import product_terms


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


@pytest.fixture(params=["fp64", "fp32"])
def numerical(request):
    precision = request.param
    hb.configure(backend="native", precision=precision, cpu_threads=1)
    context = execution("native", precision=precision)._native
    context.clear()
    yield precision, context, 5e-6 if precision == "fp32" else 3e-12
    hb.configure(backend="native", precision="fp64")


def factor(mapping, system):
    bound = mapping._native.bind(system._native)
    return hb._core.map_tensor_factor(bound)


def one_product(result):
    view = product_terms(result._expression)
    assert view is not None and len(view.terms) == 1
    return view


def test_sum_and_inverse_share_common_spectator_for_local_evolution(numerical):
    precision, context, tolerance = numerical
    a, b = space(3), space(41)
    h = np.array([[.1, .2j, 0], [-.2j, .5, .1], [0, .1, -.2]])
    local = hb.evolution_map(hb.coherent(hb.operator(h, source=a)), .43, space=a & b)
    mapping = hb.identity_map(a & b) - .3 * local
    ra = hb.density(hb.normalize(a.basis[0] + .4j*a.basis[2]))
    rb = hb.density(hb.normalize(sum(b.basis[1:], b.basis[0])))
    rhs = hb.joint(ra, rb)
    proved = factor(mapping, a & b)
    assert proved.kind == "local" and proved.local_source == a._native
    assert proved.spectator == b._native
    assert factor(mapping, a & b) is proved

    acted = hb.apply(mapping, rhs, precision=precision)
    solved = hb.solve(mapping, rhs, precision=precision)
    assert len(one_product(acted).groups) == len(one_product(solved).groups) == 2
    assert context.materializations.get(((a & b).dim, (a & b).dim), 0) == 0
    # A reusable 9x9 local factorization is legitimate; no 15129x15129
    # complete coefficient matrix or 123x123 joint RHS is needed.
    assert context.map_cache_info["bytes"] < 50000

    unitary = expm(-.43j*h)
    matrix_a = hb.matrix(ra)
    expected_action = matrix_a - .3 * unitary @ matrix_a @ unitary.conj().T
    expected_inverse = np.linalg.solve(np.eye(9)-.3*np.kron(unitary.conj(), unitary),
        matrix_a.ravel(order="F")).reshape((3, 3), order="F")
    assert_allclose(hb.matrix(acted), np.kron(expected_action, hb.matrix(rb)), atol=tolerance)
    assert_allclose(hb.matrix(solved), np.kron(expected_inverse, hb.matrix(rb)), atol=tolerance)
    assert_allclose(hb.matrix(mapping @ solved), hb.matrix(rhs), atol=tolerance)


def test_noncommuting_map_algebra_retains_union_of_active_factors(numerical):
    precision, context, tolerance = numerical
    a, b, c = space(2), space(3), space(5)
    k = hb.operator([[.6, .1j], [.3, .7]], source=a)
    transpose = hb.operator_map(np.eye(4)[[0, 2, 1, 3]], source=a)
    kb = hb.kraus_map(hb.operator(np.diag([.3, .5, .8]), source=b))
    identity = hb.identity_map(a & b & c)
    mapping = 2*identity + .2*(transpose @ hb.kraus_map(k)) - .1*kb
    proved = factor(mapping, a & b & c)
    assert proved.local_source == (a & b)._native and proved.spectator == c._native
    rho = hb.joint(hb.density(hb.normalize(a.basis[0]+1j*a.basis[1])),
                   hb.density(hb.normalize(sum(b.basis[1:], b.basis[0]))), hb.density(c.basis[2]))
    solved = hb.solve(mapping, rho, precision=precision)
    view = one_product(solved)
    assert {target for _, target in view.groups} == {a & b, c}
    assert_allclose(hb.matrix(mapping @ solved), hb.matrix(rho), atol=tolerance)
    assert context.map_cache_info["bytes"] < 2**18


def test_entangled_rhs_keeps_spectator_coherences_and_full_inverse_domain(numerical):
    precision, _, tolerance = numerical
    a, b = space(3), space(4)
    k = hb.operator([[.4, .2j, 0], [0, .3, .1], [.1, 0, .5]], source=a)
    mapping = hb.identity_map(a & b) - .2*hb.kraus_map(k)
    rng = np.random.default_rng(124)
    data = rng.normal(size=(12, 12)) + 1j*rng.normal(size=(12, 12))
    solved = hb.solve(mapping, hb.operator(data, source=a & b), precision=precision)
    assert_allclose(hb.matrix(mapping @ solved), data, atol=4*tolerance)

    # Removing B is valid, but no support of the RHS can remove a singular
    # local coherence block. This must fail even when the whole RHS is zero.
    dephase = hb.kraus_map([state @ hb.dag(state) for state in a.basis])
    singular = hb.identity_map(a & b) - dephase
    for rhs in (0*hb.identity(a & b), hb.joint(hb.density(a.basis[0]), hb.density(b.basis[1]))):
        with pytest.raises(RuntimeError, match="singular"):
            hb.solve(singular, rhs, precision=precision)


def test_sum_sector_extension_is_not_an_identity_spectator(numerical):
    precision, _, tolerance = numerical
    g, e, n = space(2), space(3), space(4)
    full = (g | e) & n
    k = hb.operator([[.3, .2j], [0, .6]], source=g)
    local = hb.kraus_map(k)
    mapping = hb.identity_map(full) - .2*local
    proved = factor(mapping, full)
    # N may be removed, but the unused excited sector must remain in the
    # active map, where I-.2 E is exactly identity rather than zero.
    assert proved is None or proved.local_source == (g | e)._native
    pure = hb.joint(g.basis[0] | (.3j*e.basis[1]), n.basis[0]+.4*n.basis[3])
    rhs = hb.density(hb.normalize(pure))
    solved = hb.solve(mapping, rhs, precision=precision)
    assert_allclose(hb.matrix(mapping @ solved), hb.matrix(rhs), atol=tolerance)


def test_rectangular_sum_and_composition_preserve_physical_endpoints(numerical):
    precision, _, tolerance = numerical
    a, b, c = space(2), space(4), space(3)
    data = np.array([[.5, .2j], [.1, .7], [.2j, 0]])
    k = hb.operator(data, source=a, target=c)
    mapping = hb.kraus_map(k) + .2*hb.kraus_map(1j*k)
    rho = hb.joint(hb.density(hb.normalize(sum(a.basis[1:], a.basis[0]))), hb.density(hb.normalize(sum(b.basis[1:], b.basis[0]))))
    proved = factor(mapping, a & b)
    assert proved.local_source == a._native and proved.local_target == c._native
    acted = hb.apply(mapping, rho, precision=precision)
    assert acted.space == b & c
    # Direct amplitudes give an independent reference with canonical endpoint
    # order (B,C), and include all B coherences.
    amplitude = hb.matrix(k, space=a & b)
    assert_allclose(hb.matrix(acted), 1.2*amplitude@hb.matrix(rho)@amplitude.conj().T, atol=tolerance)
    assert len(one_product(acted).groups) == 2


def test_shared_map_proof_is_cached_and_works_concurrently():
    a, b = space(2), space(7)
    mapping = hb.identity_map(a & b) - .3*hb.kraus_map(hb.identity(a))
    for _ in range(20):
        mapping = .5*(mapping + mapping)
    bound = mapping._native.bind((a & b)._native)
    with ThreadPoolExecutor(max_workers=2) as workers:
        values = list(workers.map(lambda _: hb._core.map_tensor_factor(bound), range(2)))
    assert values[0] is values[1]
    assert values[0].source == values[0].target == (a & b)._native


def test_common_spectator_certificate_releases_its_reduced_map_graph(numerical):
    _, context, tolerance = numerical
    a, b = space(2), space(7)
    rhs = hb.joint(hb.density(a.basis[0]), hb.density(b.basis[1]))
    mapping = hb.identity_map(a & b) - .3*hb.kraus_map(
        hb.operator([[.7, .1j], [.2, .9]], source=a)
    )
    solved = hb.solve(mapping, rhs)
    assert context.map_cache_info["factors"] == 1
    assert_allclose(hb.matrix(mapping @ solved), hb.matrix(rhs), atol=tolerance)

    # Keep the solved state alive. Its local buffers may own the Runtime,
    # but the cached exact factor graph must not keep the original map alive.
    del mapping
    gc.collect()
    remaining = context.map_cache_info
    assert remaining["entries"] == remaining["bytes"] == 0
    assert np.all(np.isfinite(hb.matrix(solved)))


def test_completed_local_map_realizes_spectator_vectors_without_dense_density(numerical):
    precision, context, tolerance = numerical
    a, b = space(2), space(257)
    vector = np.exp(.13j*np.arange(b.dim))/np.sqrt(b.dim)
    rhs = hb.joint(hb.density(a.basis[0]), hb.density(hb.ket(vector, space=b)))
    mapping = hb.identity_map(a & b) - .2*hb.kraus_map(
        hb.operator([[.7, .1j], [.2, .9]], source=a)
    )
    for value in (mapping @ rhs, hb.solve(mapping, rhs)):
        info = hb._core.state_storage_info(value._native_expression)
        assert info["host_leaf_bytes"] == 0
        assert info["resident_elements"] <= a.dim*a.dim + b.dim
        assert hb.matrix(value).dtype == (np.complex64 if precision == "fp32" else np.complex128)
    uploads = context.materializations.get((b.dim, 1), 0)
    assert uploads == 1
    repeated = mapping @ rhs
    assert context.materializations.get((b.dim, 1), 0) == uploads
    assert_allclose(hb.matrix(mapping @ hb.solve(mapping, rhs)), hb.matrix(rhs), atol=tolerance)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("kind", ["identity", "kraus", "evolution"])
def test_factor_preparation_keeps_explicit_environment_over_opposite_input_and_default(precision, kind):
    opposite = "fp32" if precision == "fp64" else "fp64"
    hb.configure(backend="native", precision=opposite, cpu_threads=1)
    a, b = space(2), space(5)
    k = hb.operator([[.5, .1j], [.2, .7]], source=a)
    ra = hb.apply(hb.kraus_map(hb.identity(a)), hb.density(a.basis[0]), precision=opposite)
    rb = hb.apply(hb.kraus_map(hb.identity(b)), hb.density(b.basis[1]), precision=opposite)
    rhs = hb.joint(ra, rb)
    identity = hb.identity_map(a & b)
    if kind == "identity":
        mapping = 2*identity - .2*identity
    elif kind == "kraus":
        channel = hb.kraus_map(k, precision=precision)
        mapping = identity - .2*channel
    else:
        channel = hb.evolution_map(hb.coherent(k+hb.dag(k)), .2, space=a & b, precision=precision)
        mapping = identity - .2*channel
    for result in (hb.apply(mapping, rhs, precision=precision), hb.solve(mapping, rhs, precision=precision)):
        assert hb.matrix(result).dtype == (np.complex64 if precision == "fp32" else np.complex128)
    solved = hb.solve(mapping, rhs, precision=precision)
    assert_allclose(hb.matrix(hb.apply(mapping, solved, precision=precision)), hb.matrix(rhs),
                    atol=4e-6 if precision == "fp32" else 3e-12)
    hb.configure(backend="native", precision="fp64")


def test_shared_preparation_and_matrix_request_follow_the_dag_once():
    hb.configure(backend="native", precision="fp64", cpu_threads=1)
    system = space(2)
    coefficients = np.diag([2., 3., 4., 5.]).astype(complex)
    coefficients[0, 3] = .1j
    mapping = hb.operator_map(coefficients, source=system)
    depth = 20
    for _ in range(depth):
        mapping = .5*(mapping+mapping)
    bound = mapping._native.bind(system._native)
    context = execution("native", precision="fp64")._native
    context.clear()
    selections = []

    def choose(owners, stage):
        selections.append(tuple(owners))
        return context

    plan = hb._core.prepare_map_plan(bound, (), choose)
    assert plan.homogeneous
    assert len(selections) <= 2*depth+1
    assert_allclose(hb.matrix(mapping), coefficients, atol=0)
    assert context.map_cache_info["materializations"]["coordinates"] == 1
    rhs = hb.operator([[1, 2j], [.3, 1]], source=system)
    assert_allclose(hb.matrix(mapping @ hb.solve(mapping, rhs)), hb.matrix(rhs), atol=3e-13)


def test_shared_child_preparation_keeps_different_input_environments_distinct():
    a = space(2)
    shared = hb.kraus_map(hb.operator([[.5, .1j], [.2, .7]], source=a))
    cast = hb.kraus_map(hb.identity(a), precision="fp32")
    mapping = shared @ cast @ shared
    high = execution("native", precision="fp64")._native
    low = execution("native", precision="fp32")._native
    chosen = []

    def choose(owners, stage):
        selected = low if stage is not None and stage[2] == "fp32" else owners[0]
        chosen.append(selected)
        return selected

    plan = hb._core.prepare_map_plan(mapping._native.bind(a._native), (high,), choose)
    assert not plan.homogeneous
    assert plan.output_context is low
    assert chosen == [high, low, low]
