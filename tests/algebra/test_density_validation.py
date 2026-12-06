import numpy as np
import pytest

from hilbera import (
    NATIVE, HilbertSpace, Instrument, Ket, coherent, density, density_diagnostics, evolve,
    expectation, identity, measurement_outcomes, operator, partial_trace, zero,
)
from hilbera.numerics import states


def test_external_density_checked_once_but_diagnostics_can_inspect_again(monkeypatch):
    a, b, c, d = (Ket() for _ in range(4))
    A, B = HilbertSpace(a, b), HilbertSpace(c, d)
    space = A & B
    rho = density(operator(np.eye(4) / 4, source=space, target=space))
    invalid = density(operator(np.diag([1.1, -0.1, 0, 0]), source=space, target=space))
    validate = states._minimum_eigenvalue
    calls = []

    def counted(coords):
        calls.append(coords.shape)
        return validate(coords)

    monkeypatch.setattr(states, "_minimum_eigenvalue", counted)
    assert expectation(rho, identity(space)) == pytest.approx(1)
    post = measurement_outcomes(rho, Instrument({0: (identity(space),)}))[0].state
    reduced = partial_trace(post, over=B)
    final = evolve(reduced, coherent(zero(A)), 0.25, backend=NATIVE)
    assert expectation(final, identity(A)) == pytest.approx(1)
    assert calls == [(4, 4)]
    assert density_diagnostics(final)["minimum_eigenvalue"] == pytest.approx(0.5)
    assert calls == [(4, 4), (2, 2)]
    with pytest.raises(ValueError, match="positive semidefinite"):
        expectation(invalid, identity(space))
