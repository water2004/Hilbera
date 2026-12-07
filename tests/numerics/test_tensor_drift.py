import numpy as np
import pytest

from hilbera import HilbertSpace, Ket, dag, harmonic, identity, operator, zero
from hilbera.algebra.expression import evaluate_scalar
from hilbera.algebra.linear import from_node
from hilbera.algebra.placement import tensor_lift
from hilbera.numerics.fourier import operator_terms
from hilbera.numerics.tensor_drift import factorized_drift


def _space(dim):
    return HilbertSpace(*(Ket() for _ in range(dim)))


def _lift(local, space, *axes):
    return from_node(tensor_lift(local.expression, space, axes))


def _drift(space, h, *channels):
    groups = tuple(operator_terms(op.expression, separate_summands=True) for op in (h, *channels))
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
    first_click = (_lift(la & (first_a & empty_second), space, 0, 2, 3)
                   + _lift(lb & (first_b & empty_second), space, 1, 2, 3))
    second_click = (_lift(la & (occupied_first & second_a), space, 0, 2, 3)
                    + _lift(lb & (occupied_first & second_b), space, 1, 2, 3))
    overflow = (_lift(la & occupied_second, space, 0, 3), _lift(lb & occupied_second, space, 1, 3))
    return space, a, b, la, emit_a, emit_b, (first_click, second_click, *overflow)


def test_path_records_prove_factorization_with_complementary_selectors():
    space, a, b, la, emit_a, emit_b, channels = _path_model()
    ha = np.array([[2, -1j], [1j, -3]])
    hb = np.diag([1, 2, 3])
    h = (_lift(operator(ha, source=a, target=a), space, 0)
         + _lift(operator(hb, source=b, target=b), space, 1))
    # Same-support summands of one channel must interfere before forming its loss.
    combined = _lift(la, space, 0) + 1j * _lift(identity(a), space, 0)
    loss_a = emit_a + 1j * np.eye(a.dim)
    result = _drift(space, h, *channels, combined)
    assert result == (
        (0, _entries(-1j * ha - (emit_a.conj().T @ emit_a + loss_a.conj().T @ loss_a) / 2)),
        (1, _entries(-1j * hb - (emit_b.conj().T @ emit_b) / 2)),
    )


def test_collective_local_collapse_retains_cross_terms():
    a, b = _space(2), _space(2)
    space = a & b
    la, lb = (node.basis[0] @ dag(node.basis[1]) for node in (a, b))
    separate = _drift(space, zero(space), _lift(la, space, 0), _lift(lb, space, 1))
    assert separate == ((0, {(1, 1): -0.5}), (1, {(1, 1): -0.5}))
    assert _drift(space, zero(space), _lift(la, space, 0) + 2**-50 * _lift(lb, space, 1)) is None


def test_full_support_channels_can_have_a_spectator_in_the_drift():
    matter, record = _space(2), _space(2)
    g, e = matter.basis
    zero_record, hit_record = record.basis
    release = g @ dag(e)
    write = release & (hit_record @ dag(zero_record))
    keep = release & (hit_record @ dag(hit_record))
    space = matter & record

    assert _drift(space, zero(space), write, keep) == ((0, {(1, 1): -0.5}),)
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
    terms = operator_terms((harmonic(1) * _lift(identity(a), space, 0)).expression, separate_summands=True)
    assert factorized_drift(space, (terms,), lambda _: pytest.fail("timed coefficient evaluated")) is None
