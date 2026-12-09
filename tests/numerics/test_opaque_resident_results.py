"""An adapter's approximate full output must not inherit a stronger zero proof."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb
from hilbera.dynamics.backend import Backend
from hilbera.numerics.support import support


@pytest.mark.parametrize("kind", ["coherent", "sample", "density", "map"])
def test_opaque_adapter_coordinates_survive_the_next_native_stage(kind):
    basis = tuple(hb.Ket() for _ in range(4))
    system = hb.HilbertSpace(*basis)
    # This adapter deliberately has a small numerical residual outside the
    # model's exact reachability graph. No storage contract makes it zero.
    vector = np.array([np.sqrt(1 - 1e-10), 1e-5j, 0, 0], dtype=complex)
    density = np.outer(vector, vector.conj())

    def prepare(model, *, execution):
        def uploaded(mixed):
            array = density if mixed else vector[:, None]
            return execution.runtime.upload(*array.shape, array.tobytes(order="F"))

        class Flow:
            def apply(self, columns, start, duration, **options):
                return uploaded(True).view(system.dim**2, 1)

        class Prepared:
            def coherent(self, state, start, duration, **options):
                return uploaded(False)

            def once(self, state, start, duration, *, mixed, **options):
                return uploaded(mixed)

            def operator_flow(self, layout, silent):
                assert not layout.restricted
                return Flow()

        return Prepared()

    backend = Backend("approximate full adapter", prepare)
    model = hb.coherent(hb.zero(system))
    if kind == "coherent":
        result = hb.evolve(basis[0], model, .1, backend=backend)
    elif kind == "sample":
        model += hb.dissipator(basis[2] @ hb.dag(basis[3]))
        result = hb.sample_evolution(basis[0], model, .1, backend=backend)
    elif kind == "density":
        result = hb.evolve(hb.density(basis[0]), model, .1, backend=backend)
    else:
        result = hb.evolution_map(model, .1, backend=backend) @ hb.density(basis[0])

    assert support(result._expression) is None
    expected = vector[:, None] if kind in ("coherent", "sample") else density
    assert_allclose(hb.matrix(result), expected, atol=2e-15)
    idle = hb.coherent(hb.zero(system))
    following = (hb.evolution_map(idle, .2) @ result if kind == "map" else
                 hb.evolve(result, idle, .2))
    assert_allclose(hb.matrix(following), expected, atol=2e-15)
