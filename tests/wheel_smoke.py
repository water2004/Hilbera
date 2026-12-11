"""Run with a clean interpreter after installing a repaired CPU wheel."""

import ctypes
from ctypes import wintypes
from importlib.metadata import distribution
import math
from os import getpid
from pathlib import Path
import struct
import sys
from zipfile import ZipFile


def windows_threads():
    class ThreadEntry(ctypes.Structure):
        _fields_ = [
            (key, wintypes.DWORD) for key in ("size", "usage", "thread", "process")
        ] + [("base_priority", wintypes.LONG), ("delta_priority", wintypes.LONG),
             ("flags", wintypes.DWORD)]

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    snapshot = api.CreateToolhelp32Snapshot
    snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    snapshot.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    for step in (api.Thread32First, api.Thread32Next):
        step.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry)]
        step.restype = wintypes.BOOL
    pid = getpid()
    handle = snapshot(4, 0)  # TH32CS_SNAPTHREAD
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ThreadEntry(size=ctypes.sizeof(ThreadEntry))
        if not api.Thread32First(handle, ctypes.byref(entry)):
            raise ctypes.WinError(ctypes.get_last_error())
        threads = set()
        while True:
            if entry.process == pid:
                threads.add(entry.thread)
            if not api.Thread32Next(handle, ctypes.byref(entry)):
                return threads
    finally:
        api.CloseHandle(handle)


def library_loaded(path):
    if sys.platform == "win32":
        module = ctypes.WinDLL("kernel32").GetModuleHandleW
        module.argtypes = [ctypes.c_wchar_p]
        module.restype = ctypes.c_void_p
        return bool(module(str(path)))
    return str(path) in Path("/proc/self/maps").read_text()


def verify(wheel):
    if sys.platform == "win32":
        startup_threads = windows_threads()
    import hilbera as hb

    if sys.platform == "win32":
        assert windows_threads() <= startup_threads, "BLAS started its pool on import"
    hb.configure(cpu_threads=1)
    if sys.platform == "win32":
        assert windows_threads() <= startup_threads, "BLAS started its pool during one-thread configuration"
    from hilbera import _core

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
    assert library_loaded(lib), lib
    blas = ctypes.CDLL(str(lib)).openblas_get_config
    blas.restype = ctypes.c_char_p
    config = blas().decode()
    assert "OpenBLAS 0.3.34" in config and "USE64BITINT" not in config, config

    mkl_dist = distribution("mkl")
    mkl_name = "mkl_rt.3.dll" if sys.platform == "win32" else "libmkl_rt.so.3"
    mkl_file, = (file for file in mkl_dist.files if file.name == mkl_name)
    mkl_path = mkl_dist.locate_file(mkl_file).resolve()
    assert library_loaded(mkl_path) == _core.intel_cpu(), mkl_path
    mkl_max = ctypes.CDLL(str(mkl_path)).MKL_Get_Max_Threads if _core.intel_cpu() else None
    mkl_limit = mkl_max() if mkl_max else None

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
        label, state = hb.measure(hb.sample_evolution(e, model, 0.4), instrument)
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
    if sys.platform == "win32":
        assert windows_threads() <= startup_threads, "BLAS started workers with a one-thread limit"
    hb.configure(cpu_threads=2)
    if sys.platform == "win32":
        before_gemm = windows_threads()
        assert before_gemm <= startup_threads, "changing the limit started idle workers"
    if hb.cpu_threads() == 2:
        ones = runtime.full(512, 512, 1)
        product = runtime.matmul(ones, ones)
        assert struct.unpack_from("dd", runtime.download(product)) == (512., 0.)
        if sys.platform == "win32" and not _core.intel_cpu():
            assert len(windows_threads() - before_gemm) == 1, "parallel BLAS did not start its worker"
    if mkl_max:
        assert mkl_max() == mkl_limit, "Hilbera changed the shared oneMKL thread limit"
        print("selected Intel oneMKL", mkl_dist.version, mkl_path)
    print(sys.version.split()[0], config, lib)


if __name__ == "__main__":
    verify(sys.argv[1])
