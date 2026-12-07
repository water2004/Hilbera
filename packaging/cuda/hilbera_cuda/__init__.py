"""Load the CUDA companion against NVIDIA's installed Windows runtime wheels."""

from contextlib import ExitStack
import ctypes
from ctypes import wintypes
from functools import lru_cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution, version
import os
from pathlib import Path


# The order also covers dependencies that a vendor DLL can load on demand.
_DLLS = (
    ("nvidia-nvjitlink", ("nvJitLink_130_0.dll",)),
    ("nvidia-cublas", ("cublasLt64_13.dll", "cublas64_13.dll")),
    ("nvidia-cusparse", ("cusparse64_12.dll",)),
    ("nvidia-cusolver", ("cusolver64_12.dll",)),
)
_dll_directories = None
_libraries = ()


def _paths():
    for project, names in _DLLS:
        try:
            package = distribution(project)
        except PackageNotFoundError as error:
            raise RuntimeError(f'CUDA requires {project}; install "hilbera[cuda]"') from error
        files = package.files or ()
        for name in names:
            matches = [package.locate_file(file) for file in files if file.name.casefold() == name.casefold()]
            if len(matches) != 1 or not matches[0].is_file():
                raise RuntimeError(f"CUDA requires {name} from {project}; reinstall the NVIDIA runtime wheels")
            yield Path(matches[0]).resolve()


@lru_cache(maxsize=1)
def _load():
    if version("hilbera") != version("hilbera-cuda"):
        raise RuntimeError("Hilbera and Hilbera-CUDA versions differ; install matching wheels")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = api.GetModuleHandleW
    handle.argtypes = [wintypes.LPCWSTR]
    handle.restype = wintypes.HMODULE
    filename = api.GetModuleFileNameW
    filename.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    filename.restype = wintypes.DWORD

    def require_path(module, expected):
        path = ctypes.create_unicode_buffer(32768)
        length = filename(module, path, len(path))
        if not length or length >= len(path):
            raise ctypes.WinError(ctypes.get_last_error())
        if Path(path.value).resolve() != expected:
            raise RuntimeError(f"CUDA DLL {expected.name} is already loaded from {path.value}; "
                               f"restart Python with the Hilbera runtime wheels at {expected.parent}")

    paths = tuple(_paths())
    for path in paths:
        if loaded := handle(path.name):
            require_path(loaded, path)

    global _dll_directories, _libraries
    with ExitStack() as search:
        for directory in dict.fromkeys(path.parent for path in paths):
            search.enter_context(os.add_dll_directory(str(directory)))
        libraries = []
        for path in paths:
            try:
                loaded = ctypes.WinDLL(str(path))
            except OSError as error:
                raise RuntimeError(f"could not load NVIDIA runtime DLL {path}: {error}") from error
            require_path(loaded._handle, path)
            libraries.append(loaded)
        try:
            module = import_module("._cuda", __name__)
        except ImportError as error:
            raise RuntimeError("the Hilbera CUDA companion extension could not be loaded; "
                               "install matching Hilbera and Hilbera-CUDA wheels") from error
        _dll_directories = search.pop_all()
        _libraries = tuple(libraries)
    return module
