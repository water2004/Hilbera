from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_local_two_slot_measurement_preserves_entangled_spectator_phases(precision):
    spectator = hb.HilbertSpace(*(hb.Ket() for _ in range(2592)))
    slots, bases = [], []
    for _ in range(2):
        vac, left, right = (hb.Ket() for _ in range(3))
        slots.append(hb.HilbertSpace(vac, left, right))
        bases.append([vac, (left + right) / sqrt(2), (left - right) / sqrt(2)])
    instrument = hb.Instrument({(i, j): hb.dag(a) & hb.dag(b)
                                for i, a in enumerate(bases[0]) for j, b in enumerate(bases[1])})
    rng = np.random.default_rng(594)
    amplitudes = rng.normal(size=(2592, 9)) + 1j * rng.normal(size=(2592, 9))
    amplitudes /= np.linalg.norm(amplitudes)
    psi = hb.ket(spectator & (slots[0] & slots[1]), amplitudes.ravel())
    basis = np.array([[1, 0, 0], [0, 1, 1], [0, 1, -1]]) / np.array([[1], [sqrt(2)], [sqrt(2)]])
    expected = amplitudes @ np.kron(basis, basis).T
    tol = 5e-7 if precision == "fp32" else 3e-14
    for branch in hb.measurement_outcomes(psi, instrument, precision=precision):
        i, j = branch.outcome
        column = expected[:, 3 * i + j]
        norm = np.linalg.norm(column)
        assert branch.probability == pytest.approx(norm**2, rel=tol)
        assert_allclose(hb.matrix(branch.state).ravel(), column / norm, atol=tol, rtol=tol)
