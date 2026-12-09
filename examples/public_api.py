"""Shared spins across field configurations, coherent dynamics, and readout."""

from math import exp, sqrt

import numpy as np

import hilbera as hb


def main():
    hb.configure(backend="native", precision="fp64", seed=17)

    a0, a1, b0, b1 = (hb.Ket() for _ in range(4))
    spin_a, spin_b = hb.HilbertSpace(a0, a1), hb.HilbertSpace(b0, b1)
    spins = spin_a & spin_b
    assert spins == spin_b & spin_a
    np.testing.assert_allclose(hb.matrix(a1 & b0), hb.matrix(b0 & a1))
    raise_a, raise_b = a1 @ hb.dag(a0), b1 @ hb.dag(b0)
    excited_a, excited_b = a1 @ hb.dag(a1), b1 @ hb.dag(b1)

    # Equal local energies shift both one-excitation states by the same amount.
    # An exchange of 1 MHz creates equal populations in 125 ns.
    exchange = raise_a @ hb.dag(raise_b)
    H = hb.MHz(.3 * excited_a + .3 * excited_b + exchange + hb.dag(exchange))
    pulse = hb.coherent(H)
    pair = hb.evolve(a1 & b0, pulse, hb.ns(125))
    np.testing.assert_allclose(hb.expectation(pair, excited_b), .5, atol=1e-10)
    H_matrix = hb.matrix(H, space=spins)
    np.testing.assert_allclose(H_matrix, H_matrix.conj().T)

    # The vacuum and one-quantum sectors form a direct sum. Drive their
    # transition only when spin B is excited. Over one modulation period
    # the cosine integrates to zero and the pulse area is pi/2.
    vacuum, one = hb.Ket(), hb.Ket()
    vacuum_sector, one_sector = hb.HilbertSpace(vacuum), hb.HilbertSpace(one)
    field = vacuum_sector | one_sector
    create = one @ hb.dag(vacuum)
    envelope = hb.MHz(1.0) * (1 + .2 * hb.cos(hb.MHz(4.0) * hb.t))
    drive = hb.coherent(envelope * (excited_b @ (create + hb.dag(create))))
    field_vacuum = field.inclusion(vacuum_sector) @ vacuum
    field_one = field.inclusion(one_sector) @ one

    # Both field configurations contain the same two physical spins. The
    # factorization used to write the space changes neither identity nor data.
    joint = (spins & vacuum_sector) | (spins & one_sector)
    assert joint == spins & field
    assert hash(joint) == hash(spins & field)
    field_plus = (field_vacuum + field_one) / sqrt(2)
    superposed = field_plus @ pair
    np.testing.assert_allclose(
        hb.matrix(excited_b @ superposed),
        hb.matrix(field_plus @ (excited_b @ pair)),
    )

    # A physical sector projector restricts the same spin action to one
    # configuration. Tracing out the shared spins retains field coherence.
    occupied_spin = hb.identity(one_sector) @ excited_b
    np.testing.assert_allclose(
        hb.matrix(occupied_spin @ superposed),
        hb.matrix(field_one @ (excited_b @ pair)) / sqrt(2),
    )
    reduced_field = hb.partial_trace(hb.density(superposed), over=spins)
    np.testing.assert_allclose(hb.matrix(reduced_field), hb.matrix(hb.density(field_plus)))

    # A block-diagonal operator layout is an explicit restriction. The full
    # layout above includes the coherence between vacuum and one quantum.
    diagonal = hb.OperatorSpace(joint, blocks=(spins & vacuum_sector, spins & one_sector))
    assert diagonal.dim == 2 * spins.dim**2
    assert hb.OperatorSpace(joint).dim == (2 * spins.dim)**2

    insert_field = field_vacuum @ hb.identity(spins)
    remove_field = hb.dag(insert_field)
    with_field = field_vacuum @ pair
    np.testing.assert_allclose(hb.matrix(remove_field @ with_field), hb.matrix(pair))
    prepared_density = hb.kraus_map(field_vacuum) @ hb.density(pair)
    np.testing.assert_allclose(hb.matrix(prepared_density), hb.matrix(hb.density(with_field)))
    recorded = hb.evolve(with_field, drive, hb.ns(250), start=hb.ns(125))

    rate, wait = .7, hb.ns(200)
    decay = hb.dissipator(sqrt(rate) * hb.dag(create))
    ensemble = hb.evolve(recorded, decay, wait)
    realization = hb.sample_evolution(recorded, decay, wait)

    readout = hb.Instrument({"vacuum": hb.dag(field_vacuum), "one": hb.dag(field_one)})
    outcomes = hb.measurement_outcomes(ensemble, readout)
    label, conditional = hb.measure(realization, readout)
    one_result = next(result for result in outcomes if result.outcome == "one")
    probability = .5 * exp(-rate * wait)
    np.testing.assert_allclose(one_result.probability, probability, atol=2e-8)
    assert one_result.state.space == conditional.space == spins

    # The joint input supplies the space to both maps. The destructive
    # readout leaves a spin operator whose trace is the branch probability.
    branch = hb.instrument_map(readout, "one") @ hb.evolution_map(decay, wait)
    weighted = branch @ hb.density(recorded)
    np.testing.assert_allclose(hb.trace(weighted), probability, atol=2e-8)
    np.testing.assert_allclose(hb.matrix(weighted), probability * hb.matrix(one_result.state), atol=2e-8)

    # Solve (I - F/4) X = B on spin operators. F is unitary conjugation,
    # so this linear system is invertible for every right-hand side.
    F = hb.evolution_map(pulse, hb.ns(80))
    equation = hb.identity_map(spins) - .25 * F
    rhs = equation @ weighted
    solution = hb.solve(equation, rhs)
    np.testing.assert_allclose(hb.matrix(solution), hb.matrix(weighted), atol=2e-9)

    # A separate call can choose a different backend or precision. Later
    # calls inherit the returned state's storage. CUDA uses backend="cuda".
    single = hb.evolve(pair, pulse, hb.ns(10), backend="native", precision="fp32")
    assert hb.matrix(single).dtype == np.complex64
    print(f"One-quantum probability {one_result.probability:.6f}. Sampled outcome {label}.")


if __name__ == "__main__":
    main()
