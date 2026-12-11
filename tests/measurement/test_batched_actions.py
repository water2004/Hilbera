from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.numerics.execution import execution


@pytest.fixture(params=["native", "cuda"])
def backend(request):
    name = request.param
    try:
        execution(name)
    except RuntimeError as error:
        if name == "cuda" and any(reason in str(error) for reason in (
                "this Hilbera build has no CUDA backend", "no CUDA-capable device",
                "driver version is insufficient", "NVIDIA driver supporting CUDA 13.2")):
            pytest.skip(str(error))
        raise
    return name


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_local_two_slot_measurement_preserves_entangled_spectator_phases(backend, precision):
    spectator = hb.HilbertSpace(*(hb.Ket() for _ in range(2592)))
    slots, bases = [], []
    for _ in range(2):
        vac, left, right = (hb.Ket() for _ in range(3))
        slots.append(hb.HilbertSpace(vac, left, right))
        bases.append([vac, (left + right) / sqrt(2), (left - right) / sqrt(2)])
    instrument = hb.Instrument({(i, j): hb.joint(hb.dag(a), hb.dag(b))
                                for i, a in enumerate(bases[0]) for j, b in enumerate(bases[1])})
    rng = np.random.default_rng(594)
    amplitudes = rng.normal(size=(2592, 9)) + 1j * rng.normal(size=(2592, 9))
    amplitudes /= np.linalg.norm(amplitudes)
    psi = hb.ket(amplitudes.ravel(), space=spectator & (slots[0] & slots[1]))
    basis = np.array([[1, 0, 0], [0, 1, 1], [0, 1, -1]]) / np.array([[1], [sqrt(2)], [sqrt(2)]])
    expected = amplitudes @ np.kron(basis, basis).T
    tol = 5e-7 if precision == "fp32" else 3e-14
    for branch in hb.measurement_outcomes(psi, instrument, backend=backend, precision=precision):
        i, j = branch.outcome
        column = expected[:, 3 * i + j]
        norm = np.linalg.norm(column)
        assert branch.probability == pytest.approx(norm**2, rel=tol)
        assert_allclose(hb.matrix(branch.state).ravel(), column / norm, atol=tol, rtol=tol)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_structured_rectangles_permutations_and_kraus_coherence_blocks(backend, precision):
    from hilbera._core import OperatorAction
    from hilbera.numerics.coordinates import export_array, upload_array

    exe = execution(backend, precision=precision)
    rt = exe.runtime
    rng = np.random.default_rng(840)
    tol = 4e-6 if exe.fp32 else 3e-14

    def random_matrix(rows, cols):
        return rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))

    def dense(matrix):
        return OperatorAction(upload_array(exe, matrix))

    def check(action, reference):
        for adjoint in (False, True):
            m = reference.conj().T if adjoint else reference
            for cols in (1, 137):
                x = random_matrix(m.shape[1], cols)
                y = action.apply(rt, upload_array(exe, x), adjoint)
                assert_allclose(export_array(exe, y), m @ x, atol=tol, rtol=tol)

    a, b = random_matrix(3, 2), random_matrix(2, 4)
    tensor = OperatorAction(dense(a), dense(b))
    k = np.kron(a, b)
    check(tensor, k)
    check(OperatorAction.blocks(dense(a), dense(b), True, True),
          np.block([[a, np.zeros((3, 4))], [np.zeros((2, 2)), b]]))
    c = random_matrix(4, 2)
    check(OperatorAction.blocks(dense(a), dense(c), True, False), np.vstack((a, c)))
    check(OperatorAction.blocks(dense(a.T), dense(c.T), False, True), np.hstack((a.T, c.T)))

    local = random_matrix(3, 3)
    order = rng.permutation(15)
    restore = np.argsort(order)
    lift = OperatorAction(dense(local), 5, rt.indices(order.tolist()), rt.indices(restore.tolist()))
    check(lift, np.kron(np.eye(5), local)[restore][:, restore])

    # Off-diagonal spectator pairs carry arbitrary, non-Hermitian blocks.
    n, d, count = tensor.cols, tensor.rows, 113
    blocks = random_matrix(n, n * count).reshape(n, n, count, order="F")
    extra = random_matrix(d, n)
    columns = upload_array(exe, blocks.reshape(n*n, count, order="F"))
    actual = rt.kraus_columns([tensor, dense(extra)], columns)
    expected = np.stack([k @ block @ k.conj().T + extra @ block @ extra.conj().T
                         for block in np.moveaxis(blocks, 2, 0)], axis=2)
    assert_allclose(export_array(exe, actual), expected.reshape(d*d, count, order="F"),
                    atol=4*tol, rtol=4*tol)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_rectangular_kraus_product_in_declared_input_and_output_bases(backend, precision):
    from scipy.sparse import csr_matrix

    a, b, c, d = [hb.HilbertSpace(*(hb.Ket() for _ in range(size))) for size in (2, 3, 3, 2)]
    source, target = a & b, c & d
    source_basis = hb.Basis(*(hb.joint(x, y) for x in a.basis for y in b.basis))
    target_basis = hb.Basis(*(hb.joint(x, y) for x in c.basis for y in d.basis))
    left = np.array([[1, 0], [0, 2j], [-1, 3]])
    right = np.array([[1j, 0, 2], [3, -2j, 0]])
    k = hb.operator(left, source=a, target=c) @ hb.operator(csr_matrix(right), source=b, target=d)
    expected = np.kron(left, right)
    settings = dict(backend=backend, precision=precision)
    assert_allclose(hb.matrix(k, source_basis=source_basis, target_basis=target_basis, **settings), expected)

    x = np.arange(36).reshape((6, 6)) + 1j * np.eye(6)
    weighted = hb.kraus_map([k], source=source, target=target, **settings)
    output = weighted @ hb.operator(x, source=source, target=source)
    assert output.source == output.target == target
    assert_allclose(hb.matrix(output), expected @ x @ expected.conj().T)
    assert_allclose(hb.matrix(weighted), np.kron(expected.conj(), expected))


def test_destructive_bra_handles_nonadjacent_or_repeated_record_factors(monkeypatch):
    a, m, k, s, n = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(5))
    amplitude = np.arange(1, 33).reshape(2, 2, 2, 2, 2) + 0.25j
    amplitude /= np.linalg.norm(amplitude)
    joint = a & ((m & k) & (s & n))
    record = hb.joint(a.basis[0], k.basis[1])
    bra = hb.dag(record)
    psi = hb.ket(amplitude.ravel(), space=joint)
    surviving = m & (s & n)
    result = hb.kraus_map([bra]) @ hb.density(psi)
    column = amplitude[0, :, 1, :].ravel()
    assert result.source == result.target == surviving
    assert_allclose(hb.matrix(result), np.outer(column, column.conj()))
    # Instrument groups and local completeness preparation now stay Native.
    # Accessing the Python inspection mapping must not drive the execution.
    def inspect_groups(_):
        raise AssertionError("measurement must consume its existing Native Instrument")

    monkeypatch.setattr(hb.Instrument, "outcomes", property(inspect_groups))
    instrument = hb.Instrument({(i, j): hb.dag(hb.joint(x, y)) for i, x in enumerate(a.basis) for j, y in enumerate(k.basis)})
    branch = hb.measurement_outcomes(psi, instrument)[1]
    assert branch.outcome == (0, 1) and branch.state.space == surviving
    assert branch.probability == pytest.approx(np.vdot(column, column).real)
    assert_allclose(hb.matrix(branch.state).ravel(), column / np.linalg.norm(column))

    other = hb.HilbertSpace(hb.Ket(), hb.Ket())
    distinct = (a & k) & other
    x = amplitude.reshape(8, 4)[:, 0]
    state = hb.ket(x, space=distinct)
    for record, expected in ((hb.joint(a.basis[0], k.basis[1]), x.reshape(2, 2, 2)[0, 1, :]),
                             (hb.joint(a.basis[0], other.basis[1]), x.reshape(2, 2, 2)[0, :, 1])):
        actual = hb.dag(record) @ state
        assert_allclose(hb.matrix(actual).ravel(), expected)
    with pytest.raises(hb.SpaceError):
        (a & k) & k


def test_destructive_sandwich_accepts_the_local_bra_on_either_side():
    a, s, f = (hb.HilbertSpace(hb.Ket(), hb.Ket()) for _ in range(3))
    joint = (a & s) & f
    field = hb.ket(np.array([1, .5j, -.2j, 2]), space=a & f)
    read = hb.dag(field)
    rng = np.random.default_rng(13)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    rho = hb.density(hb.ket(psi, space=joint))
    x = np.outer(psi, psi.conj())
    k = np.einsum('af,st->satf', np.array([[1, -.5j], [.2j, 2]]), np.eye(2)).reshape(2, 8)
    left, right = read @ rho, rho @ hb.dag(read)
    assert (left.source, left.target, right.source, right.target) == (joint, s, s, joint)
    assert_allclose(hb.matrix(left), k @ x)
    assert_allclose(hb.matrix(right), x @ k.conj().T)
    for result in (left @ hb.dag(read), read @ right, hb.kraus_map((read,)) @ rho):
        assert result.source == result.target == s
        assert_allclose(hb.matrix(result), k @ x @ k.conj().T)
