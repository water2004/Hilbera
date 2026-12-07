"""Select numerical storage, precision, and the continuing random stream."""

from __future__ import annotations

from functools import cache
from importlib import import_module
from math import isfinite
from numbers import Integral
from os import environ, name
from pathlib import Path
from secrets import randbits
from threading import RLock

from ..backends import BUILTINS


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

    def state_tolerance(self, dim, *, single_history=False):
        # Reductions use scaled sums; roundoff grows with their reduction depth.
        epsilon = 2.0**-23 if single_history else self.epsilon
        return max(1e-8, 16 * epsilon * max(1, dim.bit_length() / 4))

    def compatible(self, owner):
        # The optional QuTiP adapter uses the same host storage ABI. CUDA
        # arrays additionally belong to the stream that owns their storage.
        return owner is self or (self.device is None and owner.device is None and self.precision == owner.precision)

    def import_array(self, owner, values):
        if self.compatible(owner):
            return values
        return self.runtime.copy_from(owner.runtime, values)


_dll_directories = []


@cache
def _core_module():
    if name == "nt" and (directory := environ.get("HILBERA_BLAS_DLL_DIR")):
        from os import add_dll_directory

        _dll_directories.append(add_dll_directory(directory))
    return import_module("hilbera._core")


@cache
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


@cache
def _execution(backend, device, precision):
    # Keep one continuing RNG and CUDA stream per available device/precision.
    # Unavailable device ordinals fail construction and are never cached.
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


_defaults = ("native", 0, "fp64")
_lock = RLock()


def backend_name(backend):
    if backend is None:
        return None
    if isinstance(backend, str) and backend in BUILTINS:
        return backend
    for name, builtin in BUILTINS.items():
        if backend is builtin:
            return name
    raise ValueError("backend must be 'native', 'cuda', or 'qutip' (or its backend constant)")


def validate_selection(backend, device, precision):
    name = backend_name(backend)
    if precision is not None and precision not in ("fp32", "fp64"):
        raise ValueError("precision must be 'fp32' or 'fp64'")
    if name == "qutip" and precision == "fp32":
        raise ValueError("QuTiP supports fp64 only")
    if device is not None:
        if name is not None and name != "cuda":
            raise ValueError("device is only specified for the CUDA backend")
        if isinstance(device, bool) or not isinstance(device, Integral) or device < 0:
            raise ValueError("CUDA device must be a nonnegative ordinal")
    return name


def configure(*, backend=None, device=None, precision=None, seed=None, cpu_threads=None):
    """Update only the supplied defaults, optionally reseeding the chosen stream.

    Previously evaluated objects retain their environment. cpu_threads sets a
    process-wide limit for Hilbera's own OpenBLAS instance.
    """
    name = validate_selection(backend, device, precision)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64):
        raise ValueError("seed must be an unsigned 64-bit integer")
    if cpu_threads is not None and (isinstance(cpu_threads, bool) or not isinstance(cpu_threads, Integral)
                                    or not 0 < cpu_threads < 2**31):
        raise ValueError("cpu_threads must be a positive 32-bit signed integer")
    global _defaults
    with _lock:
        update = name is not None or device is not None or precision is not None or seed is not None
        if update:
            name = name or _defaults[0]
            precision = precision or _defaults[2]
            validate_selection(name, device, precision)
            ordinal = _defaults[1] if device is None else int(device)
            chosen = _execution(name, ordinal if name == "cuda" else None, precision)
        if cpu_threads is not None:
            _core_module().set_cpu_threads(int(cpu_threads))
        if update:
            _defaults = name, ordinal, precision
    if seed is not None:
        # A CPU solver callback may inspect the current defaults while running.
        chosen.runtime.seed(int(seed))


def cpu_threads():
    """Return Hilbera's current OpenBLAS thread limit, not an active worker count."""
    return _core_module().cpu_threads()


def execution_defaults():
    return _defaults


def _inherit(attribute, value, owners, fallback):
    if value is not None:
        return value
    choices = {getattr(owner, attribute) for owner in owners}
    if len(choices) > 1:
        raise ValueError(f"conflicting numerical {attribute} values; specify {attribute}= explicitly")
    return next(iter(choices), fallback)


def execution(backend=None, *, device=None, precision=None, owners=(), defaults=None):
    """Resolve each unspecified attribute from resident inputs, then the defaults."""
    default_name, default_device, default_precision = _defaults if defaults is None else defaults
    if backend is device is precision is None:
        if not owners:
            with _lock:
                return _execution(default_name, default_device if default_name == "cuda" else None, default_precision)
        if len(owners) == 1:
            return next(iter(owners))
    name = backend_name(backend)
    name = _inherit("backend", "cuda" if name is None and device is not None else name, owners, default_name)
    precision = _inherit("precision", precision, owners, default_precision)
    validate_selection(name, device, precision)
    if name == "cuda":
        device = _inherit("device", device, tuple(o for o in owners if o.backend == "cuda"), default_device)
    with _lock:
        return _execution(name, None if device is None else int(device), precision)


def synchronize(*, backend=None, device=None, precision=None):
    """Wait for queued numerical work in the selected environment."""
    execution(backend, device=device, precision=precision).runtime.synchronize()


def uniform(rng):
    draw = float(rng.random())
    if not isfinite(draw) or not 0 <= draw < 1:
        raise ValueError("random stream must return values in [0, 1)")
    return draw
