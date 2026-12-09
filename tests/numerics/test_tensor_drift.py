import numpy as np
import pytest

from hilbera import HilbertSpace, Ket, dag, harmonic, identity, operator, zero
from hilbera.algebra.expression import evaluate_scalar
from hilbera.algebra.linear import from_node
from hilbera.algebra.placement import place
from hilbera.numerics.fourier import operator_terms
from hilbera.numerics.tensor_drift import factorized_drift


def _space(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def _drift(space, h, *channels):
    groups = tuple(operator_terms(place(op._expression, space), separate_summands=True) for op in (h, *channels))
    return factorized_drift(space, groups, evaluate_scalar)


def _entries(matrix):
    return {(i, j): value for (i, j), value in np.ndenumerate(matrix) if value}


def _path_model(overlap=0):
    a, b, first, second = (_space(dim) for dim in (2, 3, 3, 3))
    space = (a & b) & (first & second)
    emit_a = np.array([[0, 2j], [0, 0]])
    emit_b = np.array([[0, 2, 1j], [0, 0, -1j], [0, 0, 0]])
    la = operator(emit_a, source=a, target=a)
    lb = operator(emit_b, source=b, target=b)
    f0, fa, fb = first.basis
    s0, sa, sb = second.basis
    empty_second = s0 @ dag(s0)
    occupied_first = fa @ dag(fa) + fb @ dag(fb)
    occupied_second = sa @ dag(sa) + sb @ dag(sb)
    first_a, first_b = fa @ dag(f0), (fb + overlap * fa) @ dag(f0)
    second_a, second_b = sa @ dag(s0), sb @ dag(s0)
    first_click = la @ first_a @ empty_second + lb @ first_b @ empty_second
    second_click = la @ occupied_first @ second_a + lb @ occupied_first @ second_b
    overflow = la @ occupied_second, lb @ occupied_second
    return space, a, b, la, emit_a, emit_b, (first_click, second_click, *overflow)


def test_path_records_prove_factorization_with_complementary_selectors():
    space, a, b, la, emit_a, emit_b, channels = _path_model()
    ha = np.array([[2, -1j], [1j, -3]])
    hb = np.diag([1, 2, 3])
    h = operator(ha, source=a, target=a) + operator(hb, source=b, target=b)
    # Same-support summands of one channel must interfere before forming its loss.
    combined = la + 1j * from_node(place(identity(a)._expression, space))
    loss_a = emit_a + 1j * np.eye(a.dim)
    result = _drift(space, h, *channels, combined)
    assert result == (
        ((0,), _entries(-1j * ha - (emit_a.conj().T @ emit_a + loss_a.conj().T @ loss_a) / 2)),
        ((1,), _entries(-1j * hb - (emit_b.conj().T @ emit_b) / 2)),
    )


def test_path_record_factorization_groups_interacting_nonadjacent_axes():
    space, a, b, _, emit_a, emit_b, channels = _path_model()
    spin = _space(2)
    local_a = a & spin
    # The added axis interleaves the interacting subsystem with the other
    # emitter and the two path records in the canonical coordinates.
    ha = np.kron(np.array([[1, 2j], [-2j, 3]]), np.array([[0, 1], [1, 0]]))
    H = operator(ha, source=local_a)
    result = _drift(space & spin, H, *channels)
    assert result == (
        ((0, 4), _entries(-1j * ha - np.kron(emit_a.conj().T @ emit_a, np.eye(spin.dim)) / 2)),
        ((1,), _entries(-(emit_b.conj().T @ emit_b) / 2)),
    )


def test_collective_local_collapse_retains_cross_terms():
    a, b = _space(2), _space(2)
    space = a & b
    la, lb = (node.basis[0] @ dag(node.basis[1]) for node in (a, b))
    separate = _drift(space, zero(space), la, lb)
    assert separate == (((0,), {(1, 1): -0.5}), ((1,), {(1, 1): -0.5}))
    assert _drift(space, zero(space), la + 2**-50 * lb) is None


def test_full_support_channels_can_have_a_spectator_in_the_drift():
    matter, record = _space(2), _space(2)
    g, e = matter.basis
    zero_record, hit_record = record.basis
    release = g @ dag(e)
    write = release @ (hit_record @ dag(zero_record))
    keep = release @ (hit_record @ dag(hit_record))
    space = matter & record

    assert _drift(space, zero(space), write, keep) == (((0,), {(1, 1): -0.5}),)
    assert _drift(space, zero(space), write) is None
    assert _drift(space, zero(space), write + keep) is None


@pytest.mark.parametrize("defect", ["overlap", "missing", "unequal"])
def test_path_factorization_declines_unproven_cross_terms_or_selectors(defect):
    space, _, _, _, _, _, channels = _path_model(overlap=2**-50 if defect == "overlap" else 0)
    if defect == "missing":
        channels = channels[:-1]
    elif defect == "unequal":
        channels = (*channels[:-1], (1 + 2**-50) * channels[-1])
    assert _drift(space, zero(space), *channels) is None


def test_timed_coefficients_are_never_evaluated():
    a, b = _space(2), _space(2)
    space = a & b
    terms = operator_terms((harmonic(1) * from_node(place(identity(a)._expression, space)))._expression, separate_summands=True)
    assert factorized_drift(space, (terms,), lambda _: pytest.fail("timed coefficient evaluated")) is None
