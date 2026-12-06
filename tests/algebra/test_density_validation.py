import numpy as np
import pytest

from hilbera import (
    NATIVE, HilbertSpace, Instrument, Ket, coherent, density, density_diagnostics, evolve,
    expectation, identity, measurement_outcomes, operator, partial_trace, zero,
)
from hilbera.numerics.execution import execution


def test_external_density_checked_once_but_diagnostics_can_inspect_again(monkeypatch):
    a, b, c, d = (Ket() for _ in range(4))
    A, B = HilbertSpace(a, b), HilbertSpace(c, d)
    space = A & B
    rho = density(operator(np.eye(4) / 4, source=space, target=space))
    invalid = density(operator(np.diag([1.1, -0.1, 0, 0]), source=space, target=space))
    runtime = type(execution().runtime)
    validate, diagnose = runtime.validate, runtime.lowest_eigenvalue
    calls = []

    def counted(engine, coords, pure, positivity, tol):
        if positivity:
            calls.append((coords.rows, coords.cols))
        return validate(engine, coords, pure, positivity, tol)

    def eigensolve(engine, coords):
        calls.append((coords.rows, coords.cols))
        return diagnose(engine, coords)

    monkeypatch.setattr(runtime, "validate", counted)
    monkeypatch.setattr(runtime, "lowest_eigenvalue", eigensolve)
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
