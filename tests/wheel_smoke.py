"""Run with a clean interpreter after installing a repaired CPU wheel."""

import ctypes
import math
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

import hilbera as hb
from hilbera import _core


def verify(wheel):
    with ZipFile(wheel) as archive:
        files = archive.namelist()
    license_names = {Path(name).name for name in files if ".dist-info/licenses/" in name}
    assert {"OpenBLAS.txt", "LAPACK.txt", "Eigen-MPL-2.0.txt", "nanobind.txt"} <= license_names
    library, = (name for name in files if "openblas" in name.lower()
                and (name.lower().endswith(".dll") or ".so" in Path(name).name))
    assert not any(Path(name).name.startswith(("_cuda.", "cudart", "libcudart")) for name in files)
    package_dir = Path(hb.__file__).resolve().parent
    assert package_dir.is_relative_to(Path(sys.prefix).resolve())
    lib = (package_dir.parent / library).resolve()
    if sys.platform == "win32":
        module = ctypes.WinDLL("kernel32").GetModuleHandleW
        module.argtypes = [ctypes.c_wchar_p]
        module.restype = ctypes.c_void_p
        assert module(str(lib)), lib
    else:
        assert str(lib) in Path("/proc/self/maps").read_text(), lib
    blas = ctypes.CDLL(str(lib)).openblas_get_config
    blas.restype = ctypes.c_char_p
    config = blas().decode()
    assert "OpenBLAS 0.3.34" in config and "USE64BITINT" not in config, config

    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    P_g, P_e = g @ hb.dag(g), e @ hb.dag(e)
    instrument = hb.Instrument({"ground": (P_g,), "excited": (P_e,)})
    for precision, atol in (("fp64", 5e-9), ("fp32", 2e-5)):
        hb.configure(precision=precision, seed=23, cpu_threads=1)
        assert hb.cpu_threads() == 1
        model = hb.dissipator(g @ hb.dag(e))
        rho = hb.evolve(e, model, 0.4)
        assert abs(hb.measurement_outcomes(rho, instrument)[1].probability - math.exp(-0.4)) < atol
        label, state = hb.measure(hb.evolve_once(e, model, 0.4), instrument)
        assert label in ("ground", "excited") and state is not None
        X = g @ hb.dag(e) + e @ hb.dag(g)
        psi = hb.evolve(g, hb.coherent(hb.cos(hb.t) * X), 0.5)
        assert abs(hb.expectation(psi, P_e) - math.sin(math.sin(0.5))**2) < atol

    # Exercise LAPACK on a non-diagonal generator without depending on NumPy.
    runtime = _core.cpu_runtime(False, 23)
    csr = runtime.sparse(2, 2, [0, 1, 2], [1, 1], [1, -1])
    flow = _core.SpectralDensity(runtime, csr)
    initial = runtime.upload(2, 1, struct.pack("dddd", 0., 0., 1., 0.))
    endpoint = flow.apply(initial, 0.4, 1e-9)
    assert endpoint is not None
    ground, _, excited, _ = struct.unpack("dddd", runtime.download(endpoint))
    assert abs(ground + excited - 1) < 1e-12
    assert abs(excited - math.exp(-0.4)) < 1e-12
    print(sys.version.split()[0], config, lib)


if __name__ == "__main__":
    verify(sys.argv[1])
