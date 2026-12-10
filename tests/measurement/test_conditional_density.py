from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb


@pytest.fixture(params=[("native", "fp64"), ("native", "fp32"), ("cuda", "fp64"), ("cuda", "fp32")],
                ids=lambda pair: "-".join(pair))
def precision(request):
    backend, precision = request.param
    try:
        hb.configure(backend=backend, precision=precision)
    except RuntimeError as error:
        if backend == "cuda" and any(reason in str(error) for reason in (
            "this Hilbera build has no CUDA backend", "no CUDA-capable device",
            "driver version is insufficient", "NVIDIA driver supporting CUDA 13.2",
        )):
            pytest.skip(str(error))
        raise
    yield precision
    hb.configure(backend="native", precision="fp64")


class ZeroDraw:
    def random(self):
        return 0.


@pytest.mark.parametrize("trusted_input", [False, True], ids=["external", "stored"])
def test_conditioning_rejects_amplified_negative_population(precision, trusted_input):
    a, b, c = hb.Ket(), hb.Ket(), hb.Ket()
    hb.HilbertSpace(a, b, c)
    pa, pb, pc = (v @ hb.dag(v) for v in (a, b, c))
    delta = 5e-7 if precision == "fp32" else 5e-9
    rho = hb.density(pa + delta * (pb - pc))
    if trusted_input:
        spectator = hb.Ket()
        space = hb.HilbertSpace(spectator)
        joint = hb.density((rho @ hb.density(spectator)) @ hb.identity(rho.space & space))
        stored = hb.evolve(joint, hb.coherent(hb.zero(joint.space)), 0)
        rho = hb.partial_trace(stored, over=space)
        assert rho._positive_by_construction

    # The input passes the ordinary PSD tolerance, but the rare branch
    # has spectrum (0, 2, -1) after normalization.
    instrument = hb.Instrument({"rare": pb + sqrt(0.5) * pc, "common": pa + sqrt(0.5) * pc})
    with pytest.raises(ValueError, match="conditional density must be positive semidefinite"):
        hb.measurement_outcomes(rho, instrument)
    with pytest.raises(ValueError, match="conditional density must be positive semidefinite"):
        hb.measure(rho, instrument, rng=ZeroDraw())


def test_very_rare_mixed_outcome_preserves_spectator_coherences(precision):
    a, b, g, e = (hb.Ket() for _ in range(4))
    spectator = hb.HilbertSpace(a, b)
    hb.HilbertSpace(g, e)
    rho = hb.density(0.9 * hb.density((2 * a + b) / sqrt(5)) + 0.1 * hb.density(a))
    state = hb.density((rho @ hb.density(g)) @ hb.identity(spectator & g.space))
    amplitude = 1e-17 if precision == "fp32" else 1e-140
    instrument = hb.Instrument({
        "rare": amplitude * hb.dag(g),
        "common": (sqrt(1 - amplitude**2) * hb.dag(g), hb.dag(e)),
    })
    rare, _ = hb.measurement_outcomes(state, instrument)
    label, sampled = hb.measure(state, instrument, rng=ZeroDraw())
    assert rare.probability == pytest.approx(amplitude**2, rel=2e-6, abs=0)
    assert label == "rare"
    for result in (rare.state, sampled):
        assert isinstance(result, hb.DensityOperator)
        assert result.space is spectator
        assert result._positive_by_construction
        # This matrix is PSD but not diagonally dominant.
        assert_allclose(hb.matrix(result), [[0.82, 0.36], [0.36, 0.18]], atol=2e-6, rtol=0)


def test_reused_conditional_block_geometry_checks_each_new_density(precision):
    from hilbera.numerics.coordinates import upload_array
    from hilbera.numerics.execution import execution
    from hilbera.numerics.resident import CoordinateData, linear, validate_conditioned

    exe = execution()
    dimension = 12
    # One connected three-row block has absent corners; a disconnected scalar
    # block completes the trace. Missing entries remain exact zeros in its
    # eigenproblem, even though the connected component itself is not dense.
    matrix = np.zeros((dimension, dimension), complex)
    matrix[(0, 3, 7, 11), (0, 3, 7, 11)] = (.2, .3, .2, .3)
    matrix[0, 3] = matrix[3, 7] = .04 + .03j
    matrix[3, 0] = matrix[7, 3] = .04 - .03j
    positions = tuple(map(int, np.flatnonzero(matrix.ravel(order="F"))))

    def compact(values):
        selected = values.ravel(order="F")[list(positions)]
        return CoordinateData(upload_array(exe, selected[:, None]), positions, dimension, dimension)

    good = compact(matrix)
    tolerance = 2e-6 if precision == "fp32" else 2e-12
    before = exe.runtime.coordinate_expansion_count
    validate_conditioned(good, tolerance, exe)
    perturbation = np.zeros_like(matrix)
    perturbation[0, 3], perturbation[3, 0] = .4 + .1j, .4 - .1j
    # The numerical result is new, while linear preserves the first input's
    # coordinate object. Positive diagonals and unit trace must not hide its
    # now-negative eigenvalue behind a previous validation of the same shape.
    bad = linear((good, compact(perturbation)), (1, 1), exe)
    for value in (bad, bad):
        with pytest.raises(ValueError, match="conditional density must be positive semidefinite"):
            validate_conditioned(value, tolerance, exe)
    validate_conditioned(good, tolerance, exe)
    assert exe.runtime.coordinate_expansion_count == before
