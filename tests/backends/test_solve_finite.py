import numpy as np
import pytest
from numpy.testing import assert_allclose

import hilbera as hb


@pytest.fixture(params=[("native", "fp64"), ("native", "fp32"), ("cuda", "fp64"), ("cuda", "fp32")],
                ids=lambda pair: "-".join(pair))
def max_real(request):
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
    yield float(np.finfo(np.float32 if precision == "fp32" else np.float64).max)
    hb.configure(backend="native", precision="fp64")


@pytest.mark.parametrize("pivot,phase", [(0.25, 1), (0.25, 1j), (0.25j, 1)],
                         ids=["real", "complex-rhs", "complex-factor"])
def test_coordinate_solve_rejects_nonfinite_solution(max_real, pivot, phase):
    space = hb.HilbertSpace(hb.Ket())
    layout = hb.OperatorSpace(space)
    mapping = hb.operator_map([[pivot]], source=layout)
    rhs = hb.operator([[phase * (max_real / 2)]], source=space, target=space)
    with pytest.raises(RuntimeError, match=r"nonfinite (CPU|CUDA) LU solution"):
        hb.solve(mapping, rhs)


def test_coordinate_solve_accepts_finite_complex_components(max_real):
    space = hb.HilbertSpace(hb.Ket())
    layout = hb.OperatorSpace(space)
    mapping = hb.operator_map([[0.5]], source=layout)
    rhs = hb.operator([[(0.4 + 0.4j) * max_real]], source=space, target=space)
    result = hb.trace(hb.solve(mapping, rhs))
    assert_allclose([result.real / max_real, result.imag / max_real], [0.8, 0.8], rtol=2e-7)
