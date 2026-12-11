import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb


@pytest.mark.parametrize("precision,dtype", [("fp32", np.complex64), ("fp64", np.complex128)])
def test_coordinate_round_trip_and_full_operator_map_boundary(precision, dtype):
    a, b = hb.Ket(), hb.Ket()
    space = hb.HilbertSpace(a, b)
    psi = hb.ket([2, 3j], space=space)
    column = hb.matrix(psi, precision=precision)
    assert column.shape == (2, 1)
    assert column.dtype == dtype
    assert_allclose(hb.matrix(hb.ket(column, space=space)), column)
    assert_allclose(hb.matrix(hb.ket(column.tolist(), space=space)), column)
    assert_allclose(hb.matrix(hb.operator(np.eye(2), source=space)), np.eye(2))
    with pytest.raises(ValueError, match="shape"):
        hb.ket(column.T, space=space)

    flow = hb.identity_map(space)
    assert_allclose(hb.matrix(flow, precision=precision), np.eye(4))
    with pytest.raises(TypeError, match="layout"):
        hb.matrix(psi, layout=None)
    for options in ({"time": 0.0}, {"target_basis": hb.Basis(a, b)}, {"source_basis": None}):
        with pytest.raises(TypeError):
            hb.matrix(flow, **options)
    with pytest.raises(TypeError, match="transfer"):
        hb.transfer(flow)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_partial_trace_is_linear_on_weighted_and_general_operators(precision):
    matter = hb.HilbertSpace(hb.Ket(), hb.Ket())
    field = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    joint = matter & field
    amplitudes = np.array([0, 0.3j, 0, 0.4, 0, 0])
    ket = hb.ket(amplitudes, space=joint)
    for state in (ket, hb.density(ket)):
        reduced = hb.partial_trace(state, over=field, precision=precision)
        assert isinstance(reduced, hb.DensityOperator)
        assert_allclose(hb.matrix(reduced), np.diag([0.09, 0.16]), rtol=2e-7)
        assert hb.trace(reduced) == pytest.approx(0.25)
        with pytest.raises(ValueError, match="trace"):
            hb.expectation(reduced, hb.identity(matter))

    x = np.arange(36).reshape((6, 6)) + 1j * np.eye(6)
    op = hb.operator(x, source=joint)
    reduced = hb.partial_trace(op, over=field, precision=precision)
    assert type(reduced) is hb.Operator
    assert_allclose(hb.matrix(reduced), x.reshape((2, 3, 2, 3)).trace(axis1=1, axis2=3))
    with pytest.raises(hb.SpaceError, match="square"):
        hb.partial_trace(hb.operator(np.zeros((2, 6)), source=joint, target=matter), over=field)



def test_bases_follow_the_actual_endpoints_of_vectors_and_local_contractions():
    a, b, f, g = (hb.Ket() for _ in range(4))
    matter, field = hb.HilbertSpace(a, b), hb.HilbertSpace(f, g)
    basis = hb.Basis(a, b)
    with pytest.raises(hb.SpaceError):
        hb.matrix(a, source_basis=basis)
    for options in ({}, {"space": matter}, {"source_basis": basis}):
        with pytest.raises(hb.SpaceError):
            hb.matrix(hb.dag(a), target_basis=basis, **options)
    # A bra can acquire a Hilbert output by contracting a factor of a larger system.
    expected = np.array([[0, 1, 0, 0], [0, 0, 0, 1]])
    assert_allclose(hb.matrix(hb.dag(g), space=matter & field, target_basis=basis), expected)
    with pytest.raises(TypeError, match="scalar_value"):
        hb.matrix(hb.t)
    with pytest.raises(TypeError, match="scalar_value"):
        hb.at_time(hb.t, .2)


def test_public_entry_point_and_map_operations_have_one_spelling():
    removed = {
        "Backend", "NATIVE", "CUDA", "QUTIP", "TensorSpace", "SumSpace", "abs", "conjugate", "evolve_once", "on", "reorder", "swap", "OperatorSpace",
    }
    assert len(hb.__all__) == len(set(hb.__all__))
    assert removed.isdisjoint(hb.__all__)
    for name in removed:
        assert not hasattr(hb, name)
    for name in ("apply", "matrix", "solve"):
        assert callable(getattr(hb, name))
        assert not hasattr(hb.OperatorMap, name)
    space = hb.HilbertSpace(hb.Ket())
    assert not hasattr(space, "with_basis")
    assert not hasattr(space.basis[0], "expression")
    assert not hasattr(hb.density(space.basis[0]), "positive_by_construction")
    with pytest.raises(TypeError, match="operator_map"):
        hb.OperatorMap()
    assert repr(hb.identity_map()) == "OperatorMap()"


@pytest.mark.parametrize("sparse", [False, True])
def test_explicit_coordinate_endpoints_supply_context_for_local_algebra(sparse):
    from scipy.sparse import csr_matrix

    a0, a1, b0, b1 = (hb.Ket() for _ in range(4))
    A, B = hb.HilbertSpace(a0, a1), hb.HilbertSpace(b0, b1)
    X = a0 @ hb.dag(a1) + a1 @ hb.dag(a0)
    entries = np.arange(16).reshape(4, 4) + 1j * np.diag([1, 2, 3, 4])
    joint = hb.operator(csr_matrix(entries) if sparse else entries, source=B & A)
    local = np.kron([[0, 1], [1, 0]], np.eye(2))
    assert (joint + X).source == (joint + X).target == A & B
    assert_allclose(hb.matrix(joint + X), entries + local)
    assert_allclose(hb.matrix(joint @ X), entries @ local)
    assert_allclose(hb.matrix(X @ joint), local @ entries)
    assert_allclose(hb.matrix(hb.dag(joint + X)), (entries + local).conj().T)


def test_completed_joint_states_and_resident_results_keep_their_endpoint_context():
    from hilbera.algebra.expression import Expression
    from hilbera.algebra.space_base import UNIT

    a0, a1, b0, b1 = (hb.Ket() for _ in range(4))
    A, B = hb.HilbertSpace(a0, a1), hb.HilbertSpace(b0, b1)
    local = a0 @ hb.dag(a1)
    product = (hb.joint(a0, b1)) @ hb.dag(hb.joint(a1, b0))
    inserted = (b1 @ a0) @ hb.dag(b0 @ a1)
    direct = (a0 | b1) @ hb.dag(a1 | b0)
    local_matrix = np.array([[0, 1], [0, 0]])
    for joint, lifted in ((product, np.kron(local_matrix, np.eye(2))),
                          (inserted, np.kron(local_matrix, np.eye(2))),
                          (direct, np.pad(local_matrix, ((0, 2), (0, 2))))):
        entries = hb.matrix(joint)
        assert_allclose(hb.matrix(joint + local), entries + lifted)
        assert_allclose(hb.matrix(local @ joint), lifted @ entries)
        resident = hb.kraus_map(hb.identity(joint.source)) @ joint
        assert resident.source == joint.source and resident.target == joint.target
        assert resident._expression.scoped
        pending, numerical_leaves = [resident._expression], []
        while pending:
            node = pending.pop()
            if node.source is node.target is UNIT:
                continue
            if node.operation == "buffer":
                assert node.scoped
                assert (node.args[1].rows, node.args[1].cols) == (node.target.dim, node.source.dim)
                numerical_leaves.append(node)
            else:
                children = [arg for arg in node.args if isinstance(arg, Expression)]
                assert children, "completed state retains an unevaluated numerical leaf"
                pending.extend(children)
        assert numerical_leaves
        assert_allclose(hb.matrix(resident + local), entries + lifted)
        assert_allclose(hb.matrix(local @ resident), lifted @ entries)
        assert_allclose(hb.matrix(hb.dag(resident + local)), (entries + lifted).conj().T)
    fixed = hb.at_time((1 + hb.t) * local, .2, space=A & B)
    assert_allclose(hb.matrix(fixed + local), 2.2 * np.kron(local_matrix, np.eye(2)))
    C = hb.HilbertSpace(hb.Ket(), hb.Ket(), hb.Ket())
    assert_allclose(hb.matrix(product + local, space=(A & B) & C),
                    np.kron(hb.matrix(product) + np.kron(local_matrix, np.eye(2)), np.eye(3)))
    assert_allclose(hb.matrix(hb.identity(A) @ hb.identity(A | B)), np.diag([1, 1, 0, 0]))
    sectors = (A & C) | (B & C)
    psi = sectors.inclusion(A & C) @ (hb.joint(a0, C.basis[0]))
    spectator = C.basis[0] @ hb.dag(C.basis[1])
    expected = hb.matrix(psi @ hb.dag(psi)) + np.kron(np.eye(4), hb.matrix(spectator))
    assert_allclose(hb.matrix(psi @ hb.dag(psi) + spectator), expected)
