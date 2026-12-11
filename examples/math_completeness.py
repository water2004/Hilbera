"""Joint states, explicit weights, native spectra and structured linear algebra.

Run with ``python examples/math_completeness.py --precision fp64`` (or fp32).
The model uses dimensionless operators and angular frequencies in rad/us.
NumPy below only checks the small example's output; modeling and execution use
the ordinary Hilbera objects throughout.
"""

import argparse

import numpy as np

import hilbera as hb


def main(precision="fp64"):
    hb.configure(backend="native", precision=precision, cpu_threads=1, seed=17)
    tolerance = 3e-5 if precision == "fp32" else 1e-9

    A = hb.HilbertSpace(hb.Ket(), hb.Ket())
    B = hb.HilbertSpace(*(hb.Ket() for _ in range(4)))
    a0, a1 = A.basis
    b0, b1, b2, b3 = B.basis
    system = A & B

    P0, P1 = a0 @ hb.dag(a0), a1 @ hb.dag(a1)
    Xa, Za = a0 @ hb.dag(a1) + a1 @ hb.dag(a0), P0 - P1
    Zb = sum((value * (state @ hb.dag(state))
              for value, state in zip((-1, -.3, .3, 1), B.basis)), hb.zero(B))
    H_A, H_B = .4 * Xa + .2 * Za, .3 * Zb
    H = H_A + H_B + .08 * (Za @ Zb)

    # Independent systems have explicit states. joint() keeps existing internal
    # correlations, physical identities and weights; it does not normalize.
    psi_A = hb.normalize(a0 + (.3 + .4j) * a1)
    psi_B = hb.normalize(b0 + b3)
    psi = hb.joint(psi_A, psi_B)
    bra = hb.joint(hb.dag(psi_A), hb.dag(psi_B))
    rho_A = .6 * hb.density(a0) + .4 * hb.density(a1)
    rho_B = .7 * hb.density(b0) + .3 * hb.density(b3)
    rho = hb.joint(rho_A, rho_B)
    rho_with_pure_factor = hb.joint(hb.density(psi_A), rho_B)
    assert psi.space == rho.space == rho_with_pure_factor.space == system
    np.testing.assert_allclose(hb.scalar_value(bra @ psi), 1, atol=tolerance)

    # The complete congruence preserves density semantics even though K @ rho
    # alone is generally not positive. The branch weight remains explicit.
    K = .8 * P0 + .4 * P1
    ket_branch = K @ psi
    ket_weight = hb.norm(ket_branch)**2
    ket_conditional = hb.normalize(ket_branch)
    weighted = K @ rho @ hb.dag(K)
    assert isinstance(weighted, hb.DensityOperator)
    density_weight = hb.trace(weighted).real
    conditional = hb.normalize(weighted)
    np.testing.assert_allclose(density_weight, .448, atol=tolerance)
    np.testing.assert_allclose(hb.norm(ket_conditional), 1, atol=tolerance)
    np.testing.assert_allclose(hb.trace(conditional), 1, atol=tolerance)

    # evolve() retains its normalized-state contract. A linear evolution map
    # propagates the unnormalized branch without discarding its weight.
    conditional_after = hb.evolve(conditional, hb.coherent(H), .2)
    weighted_after = hb.evolution_map(hb.coherent(H), .2, space=system) @ weighted
    np.testing.assert_allclose(hb.trace(weighted_after), density_weight, atol=tolerance)
    np.testing.assert_allclose(hb.matrix(weighted_after),
                               density_weight * hb.matrix(conditional_after),
                               atol=tolerance)

    # An independent sum uses local spectra. Adding an interaction still returns
    # normalized Kets on the same physical system, ready for ordinary algebra.
    local_values, local_states = hb.eigh(H_A + H_B, space=system)
    energies, states = hb.eigh(H, space=system)
    assert len(local_values) == len(local_states) == len(states) == system.dim
    assert all(state.space == system for state in states)
    eigen_residual = max(hb.norm(H @ state - value * state)
                         for value, state in zip(energies, states))
    assert eigen_residual < 10 * tolerance

    # Here we deliberately select the two lowest eigenstates. A physical branch
    # selection can instead use overlaps. Within a degenerate eigenspace the
    # basis is not unique; selecting the whole eigenspace gives a unique Q.
    Q = states[0] @ hb.dag(states[0]) + states[1] @ hb.dag(states[1])
    omega = 1.7
    frame = hb.identity(system) - Q + hb.harmonic(-omega) * Q
    H_rot = H - omega * Q
    frame_at_time = hb.at_time(frame, .3)
    np.testing.assert_allclose(hb.matrix(hb.dag(frame_at_time) @ frame_at_time),
                               hb.matrix(hb.identity(system)), atol=5 * tolerance)
    rotated_state = hb.evolve(states[0], hb.coherent(H_rot), .1)
    np.testing.assert_allclose(hb.norm(rotated_state), 1, atol=tolerance)

    nonnormal = (.6 + .2j) * P0 + (.2 - .1j) * P1 + .3 * (a0 @ hb.dag(a1))
    complex_values, right_states = hb.eig(nonnormal)
    # General right eigenvectors need not be orthogonal or form a complete basis.
    general_residual = max(hb.norm(nonnormal @ state - value * state)
                           for value, state in zip(complex_values, right_states))
    assert general_residual < 10 * tolerance

    # Each interval is [start, end) in absolute time, with default zero elsewhere.
    # The second interval uses cos(5*t), not cos(5*(t-1.2)). No repeated boundary
    # list or prescribed integration step is needed for this native expression.
    pulse = hb.piecewise((1.1, 1.2, .7), (1.2, 1.4, .7 * hb.cos(5 * hb.t)))
    driven = hb.coherent(H + pulse * Xa)
    driven_state = hb.evolve(psi, driven, .6, start=1.0)
    np.testing.assert_allclose(hb.norm(driven_state), 1, atol=5 * tolerance)

    # R = q*T with a trace-preserving channel T and q < 1 gives a convergent
    # retry series. Solve the complete linear equation, then apply acceptance.
    # No protocol-specific solver, manual history loop or supermatrix is needed.
    retry_channel = hb.kraus_map(Xa, source=system, target=system)
    q = .25
    R = q * retry_channel
    accept = (1 - q) * hb.identity_map(system)
    rhs = .37 * rho
    equation = hb.identity_map(system) - R
    accumulated = hb.solve(equation, rhs, rtol=tolerance, atol=0)
    accepted = accept @ accumulated
    assert isinstance(accepted, hb.DensityOperator)
    assert accepted.space == system

    # T*T=I for this example, so the exact accepted state is (rhs+q*T(rhs))/(1+q).
    reference = (rhs + q * (retry_channel @ rhs)) / (1 + q)
    np.testing.assert_allclose(hb.matrix(accepted), hb.matrix(reference), atol=tolerance)
    np.testing.assert_allclose(hb.trace(accepted), .37, atol=tolerance)
    residual = np.max(np.abs(hb.matrix(equation @ accumulated - rhs)))
    assert residual < tolerance
    accepted_conditional = hb.normalize(accepted)
    np.testing.assert_allclose(hb.trace(accepted_conditional), 1, atol=tolerance)

    print(f"Precision: {precision}")
    print(f"Joint dimension: {system.dim}; ket norm: {hb.norm(psi):.8f}")
    print(f"Ket/density branch weights: {ket_weight:.8f}, {density_weight:.8f}")
    print(f"Hermitian/general eigen residuals: {eigen_residual:.3g}, {general_residual:.3g}")
    print(f"Selected projector trace: {hb.trace(Q).real:.8f}")
    print(f"Piecewise endpoint norm: {hb.norm(driven_state):.8f}")
    print(f"Accepted weight: {hb.trace(accepted).real:.8f}; equation residual: {residual:.3g}")
    # The linear residual is neither a forward solution-error guarantee nor the
    # remaining probability in a truncated retry history.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    main(parser.parse_args().precision)
