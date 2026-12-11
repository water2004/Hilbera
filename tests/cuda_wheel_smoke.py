"""Verify installed Windows CPU and CUDA wheels, optionally without a GPU."""

import ctypes
from ctypes import wintypes
from importlib.metadata import distribution
from math import exp, sin, sqrt
from os import environ
from pathlib import Path
import sys

import hilbera as hb


def loaded_path(name):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel.GetModuleHandleW
    handle.argtypes = [wintypes.LPCWSTR]
    handle.restype = wintypes.HMODULE
    if not (module := handle(name)):
        return None
    filename = kernel.GetModuleFileNameW
    filename.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    filename.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    assert 0 < filename(module, buffer, len(buffer)) < len(buffer)
    return Path(buffer.value).resolve()


def verify(no_device):
    cpu, gpu = distribution("hilbera"), distribution("hilbera-cuda")
    assert cpu.version == gpu.version
    assert not {str(p).casefold() for p in cpu.files} & {str(p).casefold() for p in gpu.files}
    assert not any(p.suffix == ".dll" or p.parts[0] == "hilbera" for p in gpu.files)

    projects = ("nvidia-cublas", "nvidia-cusolver", "nvidia-cusparse", "nvidia-nvjitlink")
    modules = ("cublas64_13.dll", "cublaslt64_13.dll", "cusolver64_12.dll",
               "cusparse64_12.dll", "nvjitlink_130_0.dll")
    paths = {p.name.casefold(): d.locate_file(p).resolve()
             for project in projects for d in (distribution(project),)
             for p in d.files if p.name.casefold() in modules}
    assert paths.keys() == set(modules)
    hb.configure(backend="native", cpu_threads=1)
    g, e = hb.Ket(), hb.Ket()
    hb.HilbertSpace(g, e)
    P_g, P_e = g @ hb.dag(g), e @ hb.dag(e)
    assert hb.expectation(g, P_g) == 1
    assert "hilbera_cuda" not in sys.modules
    assert all(loaded_path(name) is None for name in (*modules, "nvcuda.dll", "nvcudart_hybrid64.dll"))

    try:
        hb.configure(backend="cuda", precision="fp64", seed=23)
    except RuntimeError as error:
        if not no_device or not any(message in str(error) for message in (
                "NVIDIA driver supporting CUDA 13.2", "no CUDA-capable device")):
            raise
        print("CUDA correctly refused to run without a compatible device:", error)
    else:
        assert not no_device, "this check was requested for an environment without a CUDA device"

    core = sys.modules["hilbera._core"]
    cuda = sys.modules["hilbera_cuda._cuda"]
    assert core.runtime_abi == cuda.runtime_abi
    assert Path(cuda.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    for name, path in paths.items():
        assert loaded_path(name) == path, (name, loaded_path(name), path)
    assert loaded_path("curand64_10.dll") is None
    if no_device:
        assert hb.expectation(g, P_g) == 1
        return

    driver_runtime = loaded_path("nvcudart_hybrid64.dll")
    assert driver_runtime and driver_runtime.is_relative_to(Path(environ["SystemRoot"]).resolve())
    X = g @ hb.dag(e) + e @ hb.dag(g)
    decay = hb.dissipator(g @ hb.dag(e))
    read = hb.Instrument({"g": P_g, "e": P_e})
    vacuum, photon = hb.Ket(), hb.Ket()
    hb.HilbertSpace(vacuum, photon)
    read_field = hb.Instrument({0: hb.dag(vacuum), 1: hb.dag(photon)})
    for precision, tolerance in (("fp32", 2e-5), ("fp64", 5e-9)):
        hb.configure(backend="cuda", precision=precision, seed=23)
        psi = hb.evolve(g, hb.coherent(hb.cos(hb.t) * X), 0.5)
        assert abs(hb.expectation(psi, P_e) - sin(sin(0.5))**2) < tolerance
        rho = hb.evolve(e, decay, 0.4)
        assert abs(hb.expectation(rho, P_e) - exp(-0.4)) < tolerance
        label, state = hb.measure(hb.sample_evolution(e, decay, 0.4), read)
        assert isinstance(state, hb.Ket) and label in ("g", "e")
        entangled = (hb.joint(g, vacuum) + hb.joint(e, photon)) / sqrt(2)
        click = hb.instrument_map(read_field, 1) @ hb.density(entangled)
        assert click.source == click.target == e.space
        assert abs(hb.trace(click) - 0.5) < tolerance
    print(sys.version.split()[0], "CUDA FP32/FP64 and pip DLL provenance verified")
    print("Driver-supplied CUDA runtime:", driver_runtime)


if __name__ == "__main__":
    verify("--no-device" in sys.argv[1:])
