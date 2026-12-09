"""Independent factors, coherent collective jumps and weighted local readout.

Public objects own native mathematical handles from construction. Consecutive
calls reuse that graph and its numerical preparation automatically; no compile
or prepare call is needed. Numerical representation remains an internal choice.
"""

from math import sqrt

import numpy as np

import hilbera as hb


def main():
    hb.configure(backend="native", precision="fp64", cpu_threads=1, seed=17)
    A = hb.HilbertSpace(*(hb.Ket() for _ in range(64)))
    B = hb.HilbertSpace(*(hb.Ket() for _ in range(64)))
    a0, a1 = A.basis[:2]
    b0, b1 = B.basis[:2]
    h = np.diag(.01 * np.arange(64)) + .2 * (np.eye(64, k=1) + np.eye(64, k=-1))
    H_A, H_B = hb.operator(h, source=A), hb.operator(1.3 * h, source=B)
    L_A, L_B = a0 @ hb.dag(a1), b0 @ hb.dag(b1)
    local = hb.coherent(H_A + H_B)

    # Independent propagation keeps local values. The written order and
    # parentheses do not change their physical factor identities.
    psi = hb.evolve(a1 & b1, local, .3)
    psi = hb.evolve(psi, local, .2)
    np.testing.assert_allclose(hb.scalar_value(hb.dag(psi) @ psi), 1, atol=2e-10)

    # Sum amplitudes before computing a branch probability. The resulting
    # coherent products must retain their relative complex phase.
    plus, minus = (L_A + 1j * L_B) / sqrt(2), (L_A - 1j * L_B) / sqrt(2)
    branch = plus @ psi
    weight = hb.scalar_value(hb.dag(branch) @ branch).real
    conditional = branch / sqrt(weight)
    conditional = hb.evolve(conditional, local, .2)
    reduced_A = hb.partial_trace(conditional, over=B)
    np.testing.assert_allclose(hb.trace(reduced_A), 1, atol=2e-10)

    # The same complete channels participate in one joint stochastic process.
    # Their total loss separates, although their individual jumps interfere.
    open_model = local + hb.dissipator(plus) + hb.dissipator(minus)
    shot = hb.sample_evolution(psi, open_model, .4, rng=np.random.default_rng(17))
    np.testing.assert_allclose(hb.scalar_value(hb.dag(shot) @ shot), 1, atol=2e-10)

    # Products of local mixed operators use the same endpoint and placement
    # rules. No tensor-storage constructor is needed for an Operator.
    rho_A = .35 * hb.density(a0) + .65 * hb.density(a1)
    rho_B = .6 * hb.density(b0) + .4 * hb.density(b1)
    rho = hb.density(hb.identity(A & B) @ rho_A @ rho_B)
    independent = local + hb.dissipator(L_A) + hb.dissipator(L_B)
    rho = hb.evolve(rho, independent, .15)
    rho = hb.evolve(rho, independent, .15)
    np.testing.assert_allclose(hb.trace(rho), 1, atol=2e-10)

    # A local contraction keeps its branch weight and the complete remaining
    # physical endpoint. Explicit export is requested only after reduction.
    selected = hb.kraus_map(hb.dag(b0)) @ rho
    probability = hb.trace(selected).real
    assert selected.source == selected.target == A
    assert 0 <= probability <= 1
    # An evolution map keeps its complete mathematical domain even after an
    # application to a small supported input. Export and solve are full linear
    # problems; here a two-level system keeps the explicit example inexpensive.
    C = hb.HilbertSpace(hb.Ket(), hb.Ket())
    c0, c1 = C.basis
    H_C = .2 * (c0 @ hb.dag(c1) + c1 @ hb.dag(c0))
    E = hb.evolution_map(hb.coherent(H_C), .3, space=C)
    first = E @ hb.density(c0)
    different = .7 * (c0 @ hb.dag(c1)) + .2j * (c1 @ hb.dag(c0))
    restored = hb.solve(E, E @ different)
    np.testing.assert_allclose(hb.matrix(restored), hb.matrix(different), atol=2e-10)
    assert hb.matrix(E).shape == (4, 4)
    np.testing.assert_allclose(hb.trace(first), 1, atol=2e-10)

    print(f"Collective branch norm squared: {weight:.8f}")
    print(f"Local readout probability: {probability:.8f}")
    print(f"Reduced output matrix: {hb.matrix(selected).shape}")


if __name__ == "__main__":
    main()
