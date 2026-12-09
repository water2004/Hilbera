"""Independent physical identities and explicit numerical coordinate contracts."""

from functools import reduce
from itertools import permutations
import multiprocessing
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.space_base import UNIT


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def product(items):
    return reduce(lambda a, b: a & b, items)


def test_primitive_identity_is_not_dimension_name_or_basis_coordinates():
    A, B, C = space(2), space(2), space(1)
    assert A != B and len({A, B}) == 2
    assert C != UNIT and C.dim == UNIT.dim == 1
    restored = pickle.loads(pickle.dumps((A, B, A & B, A.basis[1] & B.basis[0])))
    assert restored[0] == A and restored[1] == B
    assert hash(restored[0]) == hash(A)
    assert restored[2] == B & A
    assert_allclose(hb.matrix(restored[3]), [[0], [0], [1], [0]])


def test_legacy_ordered_space_pickle_states_are_rejected_explicitly():
    from hilbera.algebra.spaces import SumSpace, TensorSpace

    A, B = space(2), space(3)
    for kind, legacy in ((hb.HilbertSpace, [A.basis]), (TensorSpace, [A, B]), (SumSpace, [A, B])):
        restored = object.__new__(kind)
        with pytest.raises(ValueError, match="serialized Hilbert-space schema"):
            restored.__setstate__(legacy)


def test_serialized_space_keys_remain_valid_in_a_fresh_hash_process():
    A, B, C = space(2), space(3), space(1)
    payload = pickle.dumps((A, B, C, A & B, (A | C) & B, A.basis[1] & B.basis[0]))
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = "98765"
    environment["PYTHONPATH"] = os.pathsep.join((str(Path(hb.__file__).resolve().parents[1]),
                                               environment.get("PYTHONPATH", "")))
    result = subprocess.run([sys.executable, "-c", """
import pickle
import sys
import hilbera as hb
from numpy.testing import assert_allclose
A, B, C, joint, sectors, state = pickle.loads(sys.stdin.buffer.read())
keys = {joint: 'joint', sectors: 'sectors'}
assert keys[B & A] == 'joint'
assert keys[B & (C | A)] == 'sectors'
assert joint == B & A and hash(joint) == hash(B & A)
assert_allclose(hb.matrix(state), [[0], [0], [0], [1], [0], [0]])
"""], input=payload, env=environment, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_forked_declarations_keep_independent_identities_after_pickle_merge(tmp_path):
    inherited = space(2)
    context = multiprocessing.get_context("fork")
    paths = [tmp_path / f"child_{i}.pickle" for i in range(2)]

    def declare_in_child(path):
        path.write_bytes(pickle.dumps((inherited, space(2))))

    children = [context.Process(target=declare_in_child, args=(path,)) for path in paths]
    try:
        # Start both children before declaring in the parent. Without the
        # process-boundary reset all three declarations reuse the same UID.
        for child in children:
            child.start()
        parent_new = space(2)
        for child in children:
            child.join(timeout=10)
            assert child.exitcode == 0
        restored = [pickle.loads(path.read_bytes()) for path in paths]
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(timeout=10)

    fresh = (parent_new, *(new for _, new in restored))
    assert len(set(fresh)) == 3
    assert inherited not in fresh
    for original, new in restored:
        assert original == inherited and hash(original) == hash(inherited)
        assert original.basis[0].space == inherited
        assert new.basis[0].space == new
    joint = product((inherited, *fresh))
    assert joint.dim == 16
    assert pickle.loads(pickle.dumps(joint)) == joint


def test_tensor_identity_associates_commutes_and_rejects_concurrent_repetition():
    A, B, C = space(2), space(3), space(4)
    expected = (A & B) & C
    values = [product(order) for order in permutations((A, B, C))]
    assert all(value == expected for value in values)
    assert len(set(values)) == 1
    assert A & (B & C) == expected
    assert UNIT & A == A & UNIT == A
    for repeated in (lambda: A & A, lambda: (A & B) & A,
                     lambda: (A | B) & A, lambda: (A | B) & (B | C)):
        with pytest.raises(hb.SpaceError):
            repeated()


def test_sum_sectors_associate_distribute_and_keep_shared_physical_identity():
    G, E, N, S = space(1), space(2), space(3), space(1)
    assert (G | E) | S == S | (E | G)
    assert len({(G | E) | S, S | (E | G)}) == 1
    separate_sectors = (G & N) | (E & N)
    factored_nucleus = (G | E) & N
    assert separate_sectors.dim == factored_nucleus.dim == 9
    assert separate_sectors == factored_nucleus
    assert hash(separate_sectors) == hash(factored_nucleus)
    with pytest.raises(hb.SpaceError):
        G | G
    assert_allclose(hb.matrix(hb.identity(N), space=separate_sectors), np.eye(9))
    ground = separate_sectors.inclusion(G & N)
    assert_allclose(hb.matrix(hb.dag(ground) @ ground), np.eye(3))
    with pytest.raises((TypeError, ValueError, hb.SpaceError)):
        separate_sectors.inclusion(0)


def test_product_state_order_and_parentheses_have_identical_coordinates():
    A, B, C = space(2), space(3), space(2)
    a = hb.ket([1, 2j], space=A)
    b = hb.ket([.5j, -2, 3], space=B)
    c = hb.ket([2, -1j], space=C)
    reference = np.kron(np.kron([1, 2j], [.5j, -2, 3]), [2, -1j])[:, None]
    for order in permutations((a, b, c)):
        assert_allclose(hb.matrix(product(order)), reference)
    assert_allclose(hb.matrix((a & b) & c), hb.matrix(a & (b & c)))
    assert_allclose(hb.matrix((a & b) + (b & a)), 2 * np.kron([1, 2j], [.5j, -2, 3])[:, None])


def test_coordinate_basis_can_reverse_tensor_order_without_a_physical_map():
    A, B = space(2), space(3)
    a = hb.ket([1, 2j], space=A)
    b = hb.ket([3j, -1, .5], space=B)
    reversed_basis = hb.Basis(*(bk & ak for bk in B.basis for ak in A.basis))
    reversed_entries = np.kron([3j, -1, .5], [1, 2j])[:, None]
    assert_allclose(hb.matrix(b & a, target_basis=reversed_basis), reversed_entries)
    recovered = hb.ket(reversed_entries, space=A & B, basis=reversed_basis)
    assert_allclose(hb.matrix(recovered), np.kron([1, 2j], [3j, -1, .5])[:, None])
    transform = np.arange(36).reshape(6, 6) + 1j * np.eye(6)
    op = hb.operator(transform, source=A & B, source_basis=reversed_basis, target_basis=reversed_basis)
    assert_allclose(hb.matrix(op, source_basis=reversed_basis, target_basis=reversed_basis), transform)
    order = np.arange(6).reshape(3, 2).T.ravel()
    assert_allclose(hb.matrix(op), transform[order][:, order])
    restored = pickle.loads(pickle.dumps((reversed_basis, recovered, op)))
    assert_allclose(hb.matrix(restored[1], target_basis=restored[0]), reversed_entries)
    assert_allclose(hb.matrix(restored[2], source_basis=restored[0], target_basis=restored[0]), transform)


def test_rectangular_coordinate_import_converts_source_and_target_separately():
    A, B, C, D = space(2), space(3), space(2), space(2)
    source_basis = hb.Basis(*(b & a for b in B.basis for a in A.basis))
    target_basis = hb.Basis(*(d & c for d in D.basis for c in C.basis))
    entries = np.arange(24).reshape(4, 6) + .25j
    value = hb.operator(entries, source=B & A, target=D & C,
                        source_basis=source_basis, target_basis=target_basis)
    assert_allclose(hb.matrix(value, source_basis=source_basis, target_basis=target_basis), entries)
    source_order = np.arange(6).reshape(3, 2).T.ravel()
    target_order = np.arange(4).reshape(2, 2).T.ravel()
    assert_allclose(hb.matrix(value), entries[target_order][:, source_order])


def test_unit_endpoints_and_local_insertion_contraction_are_adjoint():
    M, F = space(3), space(2)
    entries = np.array([1, -2j, .5])
    field = np.array([2j, -1]) / np.sqrt(5)
    psi, f = hb.ket(entries, space=M), hb.ket(field, space=F)
    J = f @ hb.identity(M)
    K = hb.dag(J)
    assert psi.source == f.source == UNIT
    assert J.source == M and J.target == F & M
    assert K.source == M & F and K.target == M
    assert_allclose(hb.matrix(J), np.kron(np.eye(3), field[:, None]))
    assert_allclose(hb.matrix(f @ psi), np.kron(entries, field)[:, None])
    assert_allclose(hb.matrix(K), hb.matrix(J).conj().T)
    assert_allclose(hb.matrix(hb.dag(f) @ (f @ psi)), entries[:, None])
    assert_allclose(hb.matrix(K @ J), np.eye(3))
    scalar = hb.dag(f) @ f
    assert isinstance(scalar, hb.Scalar)
    assert scalar.source == scalar.target == UNIT
    assert hb.scalar_value(scalar) == pytest.approx(1)
    with pytest.raises(hb.SpaceError):
        hb.dag(f) @ psi
    with pytest.raises(hb.SpaceError):
        f @ f


def test_sum_scope_preserves_local_and_whole_zeroth_powers():
    A, B = space(2), space(3)
    X = A.basis[0] @ hb.dag(A.basis[1])
    total = A | B
    assert_allclose(hb.matrix(X ** 0, space=total), np.diag([1, 1, 0, 0, 0]))
    scoped = hb.identity(total) @ X @ hb.identity(total)
    assert_allclose(hb.matrix(scoped ** 0), np.eye(5))
    include = total.inclusion(A)
    assert_allclose(hb.matrix(include @ hb.dag(include)), hb.matrix(X ** 0, space=total))


def test_physical_swap_uses_explicit_basis_correspondence():
    A, B = space(2), space(2)
    gate = reduce(lambda a, b: a + b,
                  ((A.basis[j] & B.basis[i]) @ hb.dag(A.basis[i] & B.basis[j])
                   for i in range(2) for j in range(2)))
    input_state = A.basis[0] & B.basis[1]
    assert_allclose(hb.matrix(gate @ input_state), [[0], [0], [1], [0]])
    assert_allclose(hb.matrix(B.basis[1] & A.basis[0]), hb.matrix(input_state))
    assert_allclose(hb.matrix(gate @ gate), np.eye(4))
    for removed in ("on", "reorder", "swap"):
        assert not hasattr(hb, removed)


def test_operator_coordinate_layout_order_does_not_alias_map_cache():
    A, B, C = space(1), space(1), space(1)
    total = A | B | C
    source = hb.OperatorSpace(total, blocks=(C, A, B))
    target = hb.OperatorSpace(total, blocks=(B, C, A))
    direct = hb.OperatorSpace(total, blocks=(A, B, C))
    values = hb.operator(np.diag([2, 3, 5]), source=total)
    coefficients = np.diag([.2, .3, .4])
    rotated = hb.operator_map(coefficients, source=source, target=target)
    canonical = hb.operator_map(coefficients, source=direct, target=direct)
    for _ in range(3):
        assert_allclose(hb.matrix(rotated @ values), np.diag([1.2, 1, .6]))
        assert_allclose(hb.matrix(canonical @ values), np.diag([.4, .9, 2]))
        assert_allclose(hb.matrix(rotated), coefficients)
        assert_allclose(hb.matrix(canonical), coefficients)


@pytest.mark.parametrize("precision,tolerance", [("fp32", 3e-6), ("fp64", 2e-12)])
def test_noncontiguous_invariant_sector_blocks_match_dense_propagation(precision, tolerance):
    from scipy.linalg import expm

    A, B, C = space(2), space(3), space(2)
    total = A | B | C
    layout = hb.OperatorSpace(total, blocks=(A | C, B))
    h = np.diag(np.arange(7) * .3).astype(complex)
    h[0, 6], h[6, 0] = .4j, -.4j
    h[2, 3] = h[3, 2] = .2
    psi = np.array([.6, 0, 0, 0, 0, 0, .8j])
    rho = .7 * np.outer(psi, psi.conj())
    rho[3, 3] += .3
    state = hb.density(hb.operator(rho, source=total))
    model = hb.coherent(hb.operator(h, source=total))
    unitary = expm(-.37j * h)
    expected = unitary @ rho @ unitary.conj().T
    result = hb.evolve(state, model, .37, layout=layout, precision=precision)
    assert_allclose(hb.matrix(result), expected, atol=tolerance, rtol=tolerance)
    mapping = hb.evolution_map(model, .37, layout=layout, precision=precision)
    assert_allclose(hb.matrix(mapping @ state), expected, atol=tolerance, rtol=tolerance)
    rows = [0, 1, 5, 6]
    selected = [r + 7*c for c in rows for r in rows] + [r + 7*c for c in (2, 3, 4) for r in (2, 3, 4)]
    expected_map = np.kron(unitary.conj(), unitary)[np.ix_(selected, selected)]
    assert_allclose(hb.matrix(mapping), expected_map, atol=tolerance, rtol=tolerance)
