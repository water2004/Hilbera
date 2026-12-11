"""Strict all-time evidence is distinct from numerical Hamiltonian validation."""

import numpy as np

import hilbera as hb


def space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def analysis(system, *terms):
    return hb._core.LindbladAnalysis(system._native, [x._native_expression for x in terms], [])


def test_exact_all_time_hermiticity_reuses_grouped_actions_and_cached_proof():
    system = space(4)
    a = hb.operator(np.array([[1, .25j, 0, 0], [0, 2, .5, 0], [0, 0, 3, -.25j],
                             [0, 0, 0, 4]]), source=system)
    envelope = hb.cos(hb.t*hb.t+.3)+hb.exp(-(hb.t-.2)**2)
    owner = analysis(system, envelope*a+envelope*hb.dag(a))
    assert owner.exact_hermitian_hamiltonian()
    for _ in range(3):
        assert owner.exact_hermitian_hamiltonian()
    assert owner.diagnostics["exact_hermitian_proof_ns_calls"] == 1


def test_numerically_hermitian_but_nonzero_defect_is_not_exact_evidence():
    system = space(3)
    a = np.eye(3, dtype=complex)
    a[2, 2] += 1e-13j
    owner = analysis(system, hb.operator(a, source=system))
    assert owner.verified_hamiltonian(np.finfo(float).eps)
    assert not owner.exact_hermitian_hamiltonian()


def test_exact_certificate_covers_unoccupied_domain_and_tensor_spectators():
    a, b = space(3), space(257)
    local = hb.operator(np.array([[1, .5j, 0], [-.5j, 2, 0], [0, 0, 3]]), source=a)
    # Explicit ambient identity supplies the full physical scope, while the
    # existing tensor proof keeps the strict Hermitian test local.
    full = (hb.cos(hb.t*hb.t)*local) @ hb.identity(a & b)
    owner = analysis(a & b, full)
    assert owner.exact_hermitian_hamiltonian()
    broken = np.diag([1., 2., 3.]).astype(complex)
    broken[2, 1] = 1e-15
    assert not analysis(a, hb.operator(broken, source=a)).exact_hermitian_hamiltonian()


def test_unknown_callback_is_never_sampled_for_an_all_time_proof():
    system = space(2)
    calls = []

    def callback(time):
        calls.append(time)
        return 1.

    opaque = hb.time_coefficient(callback)
    assert not analysis(system, opaque*hb.identity(system)).exact_hermitian_hamiltonian()
    assert calls == []
    # abs is a structural real operation even when its input is opaque.
    assert analysis(system, abs(opaque)*hb.identity(system)).exact_hermitian_hamiltonian()
    assert calls == []


def test_rounded_integer_power_does_not_become_an_exact_real_envelope():
    system = space(2)
    # Numerical scalar evaluation rounds this exponent to one. Its exact
    # rational value is nonintegral, so negative times need not give a real H.
    exponent = hb.cos(0)+2.**-54
    envelope = hb.t**exponent
    assert hb.scalar_value(exponent) == 1
    assert not analysis(system, envelope*hb.identity(system)).exact_hermitian_hamiltonian()
    assert analysis(system, (hb.t**2)*hb.identity(system)).exact_hermitian_hamiltonian()


def test_empty_and_exactly_cancelled_hamiltonians_are_proved():
    system = space(2)
    assert analysis(system).exact_hermitian_hamiltonian()
    a = hb.operator(np.array([[0, 1j], [0, 0]]), source=system)
    assert analysis(system, a-a).exact_hermitian_hamiltonian()
