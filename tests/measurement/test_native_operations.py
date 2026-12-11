"""Coarse Native calls retain Python RNG and concurrent-call contracts."""

from concurrent.futures import ThreadPoolExecutor
import gc
import subprocess
import sys
from textwrap import dedent
import weakref

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb


def test_rng_reentry_and_exception_leave_native_runtime_usable():
    system = hb.HilbertSpace(hb.Ket(), hb.Ket())
    a, b = system.basis
    state = (a + 1j*b) / np.sqrt(2)
    instrument = hb.Instrument({"a": a @ hb.dag(a), "b": b @ hb.dag(b)})
    class Reentrant:
        calls = 0
        def random(self):
            self.calls += 1
            assert hb.expectation(state, hb.identity(system)) == pytest.approx(1)
            return .75
    rng = Reentrant()
    label, result = hb.measure(state, instrument, rng=rng)
    assert label == "b" and rng.calls == 1
    assert_allclose(hb.matrix(result), [[0], [1j]])

    class Failed:
        def random(self):
            raise RuntimeError("user stream failed")
    with pytest.raises(RuntimeError, match="user stream failed"):
        hb.measure(state, instrument, rng=Failed())
    assert hb.trace(hb.density(state)) == pytest.approx(1)
    assert hb.measure(state, instrument, rng=rng)[0] == "b"
    assert rng.calls == 2


def test_shared_native_instrument_preparation_is_safe_across_python_threads():
    active = hb.HilbertSpace(hb.Ket(), hb.Ket())
    spectator = hb.HilbertSpace(hb.Ket(), hb.Ket())
    a, b = active.basis
    s, t = spectator.basis
    state = ((hb.joint(a, s)) + 1j*(hb.joint(b, t))) / np.sqrt(2)
    instrument = hb.Instrument({"a": hb.dag(a), "b": hb.dag(b)})
    def compute(_):
        outcomes = hb.measurement_outcomes(state, instrument)
        return tuple((branch.probability, hb.matrix(branch.state).ravel()) for branch in outcomes)
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(compute, range(16)))
    for result in results:
        assert [p for p, _ in result] == pytest.approx([.5, .5])
        assert_allclose(result[0][1], [1, 0])
        assert_allclose(result[1][1], [0, 1j])


def test_measurement_cache_does_not_keep_instrument_or_state_wrappers_alive():
    system = hb.HilbertSpace(hb.Ket(), hb.Ket())
    state = hb.ket([1, 0], space=system)
    instrument = hb.Instrument({"all": hb.identity(system)})
    state_reference = weakref.ref(state)
    instrument_reference = weakref.ref(instrument)
    handle_reference = weakref.ref(instrument._native)
    result, = hb.measurement_outcomes(state, instrument)
    del instrument, state
    gc.collect()
    assert state_reference() is None and instrument_reference() is None
    assert handle_reference() is None
    assert hb.expectation(result.state, hb.identity(system)) == pytest.approx(1)


def test_dense_partial_trace_reuses_geometry_without_retaining_input_values():
    first, middle, last = (hb.HilbertSpace(*(hb.Ket() for _ in range(n))) for n in (2, 3, 2))
    system = first & middle & last
    rng = np.random.default_rng(3917)
    references = []
    for _ in range(2):
        amplitudes = rng.normal(size=12) + 1j*rng.normal(size=12)
        state = hb.ket(amplitudes, space=system)
        references.append(weakref.ref(state))
        reduced = hb.partial_trace(state, over=first & last)
        local = amplitudes.reshape(2, 3, 2).transpose(1, 0, 2).reshape(3, 4)
        assert_allclose(hb.matrix(reduced), local @ local.conj().T, atol=3e-14)
        # Reuse the same space geometry on an arbitrary, non-Hermitian input.
        entries = rng.normal(size=(12, 12)) + 1j*rng.normal(size=(12, 12))
        operator = hb.operator(entries, source=system)
        traced = hb.partial_trace(operator, over=first & last)
        # Both discarded indices agree; retained off-diagonal entries survive.
        expected = np.einsum("abcadc->bd", entries.reshape(2, 3, 2, 2, 3, 2))
        assert_allclose(hb.matrix(traced), expected, atol=3e-14)
        del state
    gc.collect()
    assert all(reference() is None for reference in references)


def test_bidirectional_precision_transfer_and_cross_runtime_callback_conflict():
    # Isolate the lock regression: a failure must time out this subprocess,
    # rather than leave the full local test process with blocked worker threads.
    source = dedent("""
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        import numpy as np
        import hilbera as hb

        system = hb.HilbertSpace(hb.Ket(), hb.Ket())
        initial = (system.basis[0] + 1j*system.basis[1]) / np.sqrt(2)
        model = hb.coherent(hb.zero(system))
        left = hb.evolve(initial, model, 0, precision="fp32")
        right = hb.evolve(initial, model, 0, precision="fp64")
        barrier = Barrier(2)
        def transfer(state, precision):
            for _ in range(24):
                barrier.wait(timeout=4)
                result = hb.transfer(state, precision=precision)
                np.testing.assert_allclose(hb.matrix(result), hb.matrix(initial), atol=2e-7)
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(transfer, left, "fp64"),
                       workers.submit(transfer, right, "fp32")]
            for future in futures:
                future.result(timeout=8)

        instrument = hb.Instrument({"all": hb.identity(system)})
        barrier = Barrier(2)
        class CrossRuntime:
            def __init__(self, other):
                self.other, self.calls = other, 0
            def random(self):
                self.calls += 1
                barrier.wait(timeout=4)
                assert abs(hb.trace(hb.density(self.other))-1) < 2e-7
                return .25
        streams = [CrossRuntime(right), CrossRuntime(left)]
        def measure(state, stream):
            try:
                hb.measure(state, instrument, rng=stream)
                return "completed"
            except RuntimeError as error:
                assert "cross-Runtime callback lock conflict" in str(error), str(error)
                return "conflict"
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(measure, state, stream)
                       for state, stream in zip((left, right), streams)]
            statuses = [future.result(timeout=8) for future in futures]
        assert "conflict" in statuses
        assert [stream.calls for stream in streams] == [1, 1]
        for state in (left, right):
            assert abs(hb.expectation(state, hb.identity(system))-1) < 2e-7
    """)
    subprocess.run([sys.executable, "-c", source], check=True, timeout=15)
