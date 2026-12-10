"""Native proof ownership, exact arithmetic and bounded preparation storage."""

import gc
import math
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from weakref import ref

import numpy as np
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.algebra.expression import scalar_modes
from hilbera.numerics.coordinates import scalar_value
from hilbera.numerics.exact_coefficients import RationalComplex, exact
from hilbera.numerics.execution import execution


def _space(n):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(n)))


def test_exact_rational_binary64_rounds_once_including_ties_and_subnormals():
    from hilbera import _core

    # The reciprocal-square coefficient is the actual collective Fourier
    # drift that exposed separate numerator/denominator double rounding.
    examples = [
        -1 / Fraction(math.sqrt(2))**2,
        Fraction((1 << 53) + 1, 1 << 53),
        Fraction((1 << 53) + 3, 1 << 53),
        Fraction(1, 3),
        Fraction(10**300, 3),
        Fraction((1 << 13000) + 17, (1 << 12999) + 3),
        Fraction(1, 1 << 1075),
        Fraction(3, 1 << 1075),
        Fraction(5, 1 << 1075),
        Fraction((1 << 100) + 1, 1 << 1175),
        Fraction((1 << 100) - 1, 1 << 1175),
        Fraction((1 << 53) - 1, 1 << 1075),
        Fraction((1 << 53) - 1) * (1 << 971),
        Fraction(((1 << 54) - 1) * (1 << 970) - 1),
        Fraction(1, 1 << 13000),
    ]
    for value in examples:
        for signed in (value, -value):
            assert float(_core.ExactRational(signed)).hex() == float(signed).hex()

    # The existing native contract returns signed infinities for overflow.
    overflow_tie = Fraction((1 << 54) - 1) * (1 << 970)
    assert float(_core.ExactRational(overflow_tie)) == math.inf
    assert float(_core.ExactRational(-overflow_tie)) == -math.inf


def test_native_rational_complex_matches_independent_wide_fraction_arithmetic():
    a = Fraction(2**703 + 17, 2**521 - 1)
    b = Fraction(-(2**431 + 11), 2**607 + 3)
    c = Fraction(2**809 - 5, 2**613 + 7)
    d = Fraction(2**313 + 19, 2**409 - 1)
    left, right = RationalComplex(a, b), RationalComplex(c, d)
    product = left * right
    assert product.real == a*c - b*d
    assert product.imag == a*d + b*c
    quotient = left / right
    assert quotient.real == (a*c + b*d)/(c*c + d*d)
    assert quotient.imag == (b*c - a*d)/(c*c + d*d)
    assert quotient * right == left

    # Numeric underflow cannot establish an exact zero in the proof domain.
    tiny = exact(1e-300)
    assert tiny.real == Fraction.from_float(1e-300)
    assert bool(tiny*tiny)
    assert complex(tiny*tiny) == 0


def test_exact_proof_does_not_use_float_cancellation_and_can_decline_growth():
    coefficient = (1e16 + hb.cos(0)) - 1e16
    assert scalar_value(coefficient) == 0
    assert exact.constant(coefficient._expression) == 1

    # Expanding this exact binary rational power needs more than the bounded
    # proof arithmetic allows. The numerical mathematical object remains
    # usable by the general native execution path.
    large_proof = (hb.cos(0) + 2.**-1000)**32
    assert scalar_modes(large_proof._expression, arithmetic=exact) is None
    assert scalar_value(large_proof) == 1
    space = _space(2)
    h = large_proof * hb.operator([[0, .5], [.5, 0]], source=space)
    result = hb.evolve(space.basis[0], hb.coherent(h), .2)
    assert_allclose(hb.matrix(result).ravel(), [np.cos(.1), -1j*np.sin(.1)], atol=2e-13)


def test_operator_coefficient_grouping_preserves_signed_zero_complex_branches():
    space = _space(2)
    transition = space.basis[0] @ hb.dag(space.basis[1])
    envelope = hb.cos(hb.t)
    positive = hb.sqrt(complex(-1, 0.0)) * envelope
    negative = hb.sqrt(complex(-1, -0.0)) * envelope
    hamiltonian = positive*transition + negative*hb.dag(transition)
    assert_allclose(hb.matrix(hamiltonian, time=.17),
                    np.cos(.17)*np.array([[0, 1j], [-1j, 0]]), atol=2e-15)
    duration = .3
    result = hb.evolve(space.basis[0], hb.coherent(hamiltonian), duration,
                       rtol=1e-11, atol=1e-13)
    angle = np.sin(duration)
    assert_allclose(hb.matrix(result).ravel(), [np.cos(angle), -np.sin(angle)], atol=3e-11)


def test_local_loss_proof_owns_shared_nodes_and_is_safe_to_prepare_concurrently():
    def create():
        a, b = _space(4), _space(5)
        la = a.basis[0] @ hb.dag(a.basis[1])
        lb = b.basis[0] @ hb.dag(b.basis[2])
        coefficient = 1/np.sqrt(2)
        model = hb.coherent(hb.zero(a & b))
        model += hb.dissipator(coefficient*(la+lb))
        model += hb.dissipator(coefficient*(la-lb))
        bound = model._on(a & b)
        expressions = (*bound._coherent_terms, *bound._collapse_terms)
        references = [ref(expression) for expression in expressions]
        analysis = hb._core.LindbladAnalysis(
            bound.space._native, [e._native for e in bound._coherent_terms],
            [e._native for e in bound._collapse_terms])
        return analysis, references, coefficient

    analysis, references, coefficient = create()
    gc.collect()
    assert all(weak() is None for weak in references)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda _: analysis.factor_modes(), range(2)))
    expected = (([0], {0: {(1, 1): -coefficient**2}}),
                ([1], {0: {(2, 2): -coefficient**2}}))
    assert results[0] == results[1] == expected
    diagnostics = analysis.diagnostics
    assert diagnostics["factor_proof_ns_calls"] == 1
    assert diagnostics["exact_local_proof_ns_calls"] == 1
    assert diagnostics.get("exact_coordinate_proof_ns_calls", 0) == 0


def test_retained_analysis_metadata_accounts_for_lazy_proofs_once():
    a, b = _space(16), _space(17)
    model = hb.coherent(hb.zero(a & b))
    model += hb.dissipator(hb.operator(np.diag(np.arange(16)), source=a))
    model += hb.dissipator(hb.operator(np.diag(np.arange(17)), source=b))
    bound = model._on(a & b)
    analysis = hb._core.LindbladAnalysis(
        bound.space._native, [e._native for e in bound._coherent_terms],
        [e._native for e in bound._collapse_terms])
    key = "analysis_metadata_bytes_estimate"
    initial = analysis.diagnostics[key]
    assert initial > 0
    assert analysis.exact_drift_terms() is not None
    with_drift = analysis.diagnostics[key]
    assert with_drift > initial
    factors = analysis.factor_modes()
    assert len(factors) == 2
    for axes, modes in factors:
        assert axes in ([0], [1])
        dimension = (16, 17)[axes[0]]
        assert modes == {0: {(i, i): -.5*i*i for i in range(1, dimension)}}
    complete = analysis.diagnostics[key]
    # The retained factor tables alone contain 31 coordinate pairs and
    # complex doubles. Map links, frequencies and vector capacities add more.
    assert complete - with_drift >= 31 * (2*8 + 16)
    assert analysis.factor_modes() == factors
    assert analysis.exact_drift_terms() is not None
    assert analysis.diagnostics[key] == complete


def test_large_required_coordinate_indices_are_not_retained_in_the_cache():
    from hilbera.numerics.coordinates import export_array, upload_array

    space = _space(2)
    layout = hb._core.DensityCoordinates(space._native, [0])
    exe = execution("native")
    runtime = exe.runtime
    values = upload_array(exe, np.arange(8).reshape(4, 2, order="F"))
    small = layout.indices(runtime, 2)
    assert_allclose(export_array(exe, runtime.gather(values, small, 2, 1)).ravel(), [0, 4])
    retained = layout.storage_bytes
    # One legal gather exceeding the 16 MiB cache allowance still produces
    # all requested indices, without making later small operations retain it.
    large = layout.indices(runtime, 2**21 + 1)
    assert isinstance(large, hb._core.Indices)
    assert layout.storage_bytes == retained
    assert_allclose(export_array(exe, runtime.gather(values, layout.indices(runtime, 2), 2, 1)).ravel(), [0, 4])
