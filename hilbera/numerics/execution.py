"""Select numerical storage, precision, and the continuing random stream."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from math import isfinite
from numbers import Integral
from os import environ, name
from pathlib import Path
from secrets import randbits
from threading import RLock


class Execution:
    def __init__(self, backend, device, precision):
        self.backend, self.device, self.precision = backend, device, precision
        self.fp32 = precision == "fp32"
        self.epsilon = 2.0**(-23 if self.fp32 else -52)
        core = _core_module()
        seed = randbits(64)
        if backend == "cuda":
            cuda = _cuda_module()
            self.runtime = core.device_runtime(cuda.runtime(self.fp32, device, seed))
        else:
            if backend == "qutip":
                try:
                    import_module("qutip")
                except ImportError as error:
                    raise RuntimeError("QuTiP is unavailable; install Hilbera[qutip]") from error
            self.runtime = core.cpu_runtime(self.fp32, seed)

    @property
    def tolerances(self):
        return (3e-5, 3e-7) if self.fp32 else (1e-9, 1e-11)

    def state_tolerance(self, dim):
        # Reductions use scaled sums; roundoff grows with their reduction depth.
        return max(1e-8, 16 * self.epsilon * max(1, dim.bit_length() / 4))

    def describe(self):
        target = f"cuda:{self.device}" if self.backend == "cuda" else self.backend
        return f"{target}/{self.precision}"

    def compatible(self, owner):
        # The optional QuTiP adapter uses the same host storage ABI. CUDA
        # arrays additionally belong to the stream that owns their storage.
        return owner is self or (self.device is None and owner.device is None and self.precision == owner.precision)


_dll_directories = []


@lru_cache(maxsize=1)
def _core_module():
    if name == "nt" and (directory := environ.get("HILBERA_BLAS_DLL_DIR")):
        from os import add_dll_directory

        _dll_directories.append(add_dll_directory(directory))
    return import_module("hilbera._core")


@lru_cache(maxsize=1)
def _cuda_module():
    try:
        companion = import_module("hilbera_cuda")
    except ModuleNotFoundError as error:
        if error.name != "hilbera_cuda":
            raise
        if name == "nt" and (toolkit := environ.get("CUDA_PATH")):
            from os import add_dll_directory

            for directory in (Path(toolkit, "bin"), Path(toolkit, "bin", "x64")):
                if directory.is_dir():
                    _dll_directories.append(add_dll_directory(str(directory)))
        try:
            cuda = import_module("hilbera._cuda")
        except ModuleNotFoundError as error:
            if error.name != "hilbera._cuda":
                raise
            install = 'install "hilbera[cuda]"' if name == "nt" else "rebuild with HILBERA_CUDA=ON"
            raise RuntimeError(f"this Hilbera build has no CUDA backend; {install}") from error
        except ImportError as error:
            raise RuntimeError("the Hilbera CUDA module could not load its toolkit libraries") from error
    else:
        cuda = companion._load()
    if getattr(cuda, "runtime_abi", None) != _core_module().runtime_abi:
        raise RuntimeError("Hilbera and its CUDA extension have different Runtime ABIs; install matching builds")
    return cuda


@lru_cache(maxsize=4)
def _execution(backend, device, precision):
    try:
        return Execution(backend, device, precision)
    except ModuleNotFoundError as error:
        if error.name != "hilbera._core":
            raise
        raise RuntimeError("Hilbera's native extension is not built; install the package before computing") from error
    except ImportError as error:
        if error.name != "hilbera._core":
            raise
        raise RuntimeError("Hilbera's native extension could not load its runtime libraries") from error


_selection = ("native", None, "fp64")
_selected = None
_lock = RLock()


def configure(*, backend="native", device=None, precision="fp64", seed=None, cpu_threads=None):
    """Select the defaults for subsequent calculations, optionally reseeding.

    Previously evaluated objects retain their original storage and precision.
    cpu_threads sets a process-wide limit for Hilbera's OpenBLAS instance.
    None leaves the current limit unchanged. Initially it follows OpenBLAS's
    startup default, capped at the number of available processors.
    The Windows wheel starts workers at the first parallel BLAS call, so set
    the limit before numerical work to control the initial pool size.
    """
    if backend not in ("native", "cuda", "qutip"):
        raise ValueError("backend must be 'native', 'cuda', or 'qutip'")
    if precision not in ("fp32", "fp64"):
        raise ValueError("precision must be 'fp32' or 'fp64'")
    if backend == "qutip" and precision != "fp64":
        raise ValueError("QuTiP supports fp64 only")
    if backend == "cuda":
        device = 0 if device is None else device
        if isinstance(device, bool) or not isinstance(device, Integral) or device < 0:
            raise ValueError("CUDA device must be a nonnegative ordinal")
        device = int(device)
    elif device is not None:
        raise ValueError("device is only specified for the CUDA backend")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64):
        raise ValueError("seed must be an unsigned 64-bit integer")
    if cpu_threads is not None and (isinstance(cpu_threads, bool) or not isinstance(cpu_threads, Integral)
                                    or not 0 < cpu_threads < 2**31):
        raise ValueError("cpu_threads must be a positive 32-bit signed integer")
    key = backend, device, precision
    global _selection, _selected
    with _lock:
        chosen = _selected if key == _selection and _selected is not None else _execution(*key)
    if cpu_threads is not None:
        _core_module().set_cpu_threads(int(cpu_threads))
    if seed is not None:
        # Do not hold the configuration lock while waiting for an active CPU
        # generator: its coefficient may inspect the current environment.
        chosen.runtime.seed(int(seed))
    with _lock:
        _selection, _selected = key, chosen


def cpu_threads():
    """Return Hilbera's current OpenBLAS thread limit, not an active worker count."""
    return _core_module().cpu_threads()


def execution(backend=None):
    global _selected
    with _lock:
        if _selected is None:
            _selected = _execution(*_selection)
        if backend is None or backend == _selected.backend:
            return _selected
        precision = _selected.precision
        if backend == "qutip" and precision != "fp64":
            raise ValueError("QuTiP supports fp64 only")
        return _execution(backend, 0 if backend == "cuda" else None, precision)


def synchronize():
    """Wait for queued numerical work in the selected environment."""
    execution().runtime.synchronize()


def uniform(rng):
    draw = float(rng.random())
    if not isfinite(draw) or not 0 <= draw < 1:
        raise ValueError("random stream must return values in [0, 1)")
    return draw
