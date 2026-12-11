"""Exact outer factors, automatic Sylvester solve and partial Hermitian spectra.

Run from an installed CPU build: python examples/advanced_numerics.py
No solver, matrix layout or low-rank format is selected by the caller.
"""

import numpy as np

import hilbera as hb


def main():
    hb.configure(backend="native", precision="fp64", cpu_threads=1)
    system = hb.HilbertSpace(*(hb.Ket() for _ in range(8)))
    left = np.diag(np.linspace(1.0, 2.0, system.dim)).astype(complex)
    left += .15j * np.eye(system.dim, k=1)
    right = np.diag(np.linspace(2.0, 3.0, system.dim)).astype(complex)
    right += .12 * np.eye(system.dim, k=-1)
    A, B = hb.operator(left, source=system), hb.operator(right, source=system)

    u = hb.normalize(hb.ket(np.arange(1, 9) + .2j, space=system))
    v = hb.normalize(hb.ket(np.arange(8, 0, -1) - .3j, space=system))
    rho = .7 * hb.density(u) + .3 * hb.density(v)
    purity = hb.trace(rho @ rho).real
    overlap = abs(hb.scalar_value(hb.dag(u) @ v))**2
    np.testing.assert_allclose(purity, .7**2 + .3**2 + 2*.7*.3*overlap, atol=1e-13)

    equation = hb.operator_map(left=A) + hb.operator_map(right=B)
    rhs = A @ rho + rho @ B
    recovered = hb.solve(equation, rhs, rtol=1e-11, atol=0)
    np.testing.assert_allclose(hb.matrix(recovered), hb.matrix(rho), atol=1e-12)

    chain = hb.HilbertSpace(*(hb.Ket() for _ in range(128)))
    coordinates = 3*np.eye(chain.dim) + .1*np.eye(chain.dim, k=1) + .1*np.eye(chain.dim, k=-1)
    H = hb.operator(coordinates, source=chain)
    energies, states = hb.eigh(H, k=4, which="lowest", rtol=1e-10)
    expected = 3 - .2*np.cos(np.arange(1, 5)*np.pi/(chain.dim+1))
    np.testing.assert_allclose(energies, expected, atol=2e-10)
    assert all(state.space == chain for state in states)

    print(f"Two-term mixture purity: {purity:.12f}")
    print("Sylvester solve recovered the original operator.")
    print("Four lowest energies:", energies)


if __name__ == "__main__":
    main()
