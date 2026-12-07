# Binary Distribution

## CPU wheel artifacts

[CPU wheel artifacts](../.github/workflows/cpu-wheel-artifacts.yml) builds one
CPU-only `cp311-abi3` wheel for each platform: Windows x86-64 and
`manylinux_2_28_x86_64` (glibc 2.28+). The same Hilbera wheel supports regular
CPython 3.11 and later on that platform, subject to availability of a
`nanobind-backend` wheel for the interpreter. Nanobind's
[split mode](https://nanobind.readthedocs.io/en/latest/split_mode.html) provides
the limited-API extension and a separate, interpreter-specific runtime. The
current matrix covers Windows and glibc Linux only, with no free-threaded or
PyPy builds.

- Windows: build the binding with MSVC and build the private LP64 OpenBLAS
  from source with MinGW, its native Win32 pool, and the C translation of
  LAPACK. The [pool patch](../packaging/openblas-win32-lazy-pool.patch)
  moves startup to the first parallel BLAS call. `configure(cpu_threads=1)`
  can therefore limit both execution and startup allocation without changing
  the environment. [delvewheel](https://github.com/adang1345/delvewheel)
  relocates the private DLL and bundles required non-system MSVC runtime
  libraries, such as `msvcp140.dll`.
- Linux: build OpenBLAS 0.3.34 within a digest-pinned
  [manylinux_2_28 image](https://github.com/pypa/manylinux).
  The build uses the bundled C translation of LAPACK, LP64, the native
  OpenBLAS thread pool, and runtime CPU dispatch. Its build-time capacity is
  64 threads, matching the Windows binary; the running process selects its
  actual limit. This avoids a dynamic Fortran or OpenMP runtime.
  [auditwheel](https://github.com/pypa/auditwheel)
  checks the platform policy and vendors OpenBLAS.
- Both OpenBLAS builds use the SHA-256-checked
  [upstream source release](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.34).
  Wheel notices under `.dist-info/licenses/` include Hilbera, Eigen,
  nanobind, OpenBLAS and Reference LAPACK. The
  [license texts](../packaging/licenses/) also carry the Windows
  compiler-runtime notices. Eigen is used as headers; the wheel does not
  install Eigen or a separate LAPACK library. The wheel's external Python
  runtime dependency is `nanobind-backend`.

The workflow audits the repaired wheel with `abi3audit --strict`. Two fresh
virtual environments install the same wheel as a binary on CPython 3.11
and 3.14, outside the checkout and without a build-time BLAS search path.
The smoke test checks that the loaded OpenBLAS is the copy inside the wheel
and exercises FP32/FP64 time-dependent evolution, trajectories, measurement,
FP64 spectral decomposition, and the CPU thread setting and query. The
Windows smoke test also checks worker creation before and after a parallel
matrix product. A source build still requires a compatible LP64 OpenBLAS
with LAPACK and a supported compiler and inherits that OpenBLAS's startup
behavior.

Use manual dispatch once the workflow is on the default branch. For an
explicit development-branch check, a maintainer can push a `wheel-check-*`
tag on the candidate commit. Ordinary branch pushes and pull requests do
not start the build. The workflow makes the validated wheels and a source
distribution available as artifacts. It has no release, index upload, or
Trusted Publishing permissions. A local
check of an artifact can use:

```sh
python -m pip install --only-binary=:all: ./hilbera-0.1.0-cp311-abi3-PLATFORM.whl
```

For a formal release, update the version in `pyproject.toml` before building.
Use one validated commit for the wheels, source archive, and `v<version>`
release tag. An authorized publish job should consume the verified artifacts
unchanged and use the exact workflow filename and GitHub Environment
already configured in PyPI Trusted Publishing.

## CUDA Packaging

CPU artifacts omit the CUDA extension and all NVIDIA dependencies. They
load on machines without an NVIDIA driver or toolkit. The optional CUDA
extension can be built from the same source. The following describes a
separate future binary artifact; installing the CPU wheel with runtime
packages alone cannot enable CUDA.

Use one tested toolkit family per binary. NVIDIA supplies runtime wheels
for CUDA 12 under `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`,
`nvidia-curand-cu12`, `nvidia-cusolver-cu12`, and `nvidia-cusparse-cu12`.
CUDA 13 uses the same names without `-cu12`; do not use `-cu13`
placeholders. Component major versions differ within a toolkit. Constrain
each package to a tested range that supplies the SONAME or DLL used by
the extension, including transitive components such as `nvidia-nvjitlink`
or `nvidia-cuda-nvrtc` when required. Check wheel availability per platform:
for example, `nvidia-cublas-cu12` 12.9.2.10 has a Windows wheel, whereas
12.9.3.13 has no Windows wheel.
[NVIDIA Linux pip packages](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#packages)
and [Windows pip packages](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/#packages)
describe both families.

- **Windows:** add the installed NVIDIA component directories with
  [`os.add_dll_directory`](https://docs.python.org/3/library/os.html#os.add_dll_directory)
  before importing the CUDA extension. Plain pip
  dependencies do not register sibling-package DLL directories. Inspect
  direct and transitive DLL imports and preserve the search handles while
  needed.
- **Linux:** check the NVIDIA wheel's ELF SONAMEs and use a relative
  `$ORIGIN` RUNPATH or load the required libraries by absolute path within
  their installed distributions, in dependency order. A RUNPATH is not
  inherited by transitive dependents. Plain runtime requirements do not by
  themselves make a wheel compliant with the
  [manylinux external-library policy](https://peps.python.org/pep-0600/).
  Keep direct NVIDIA ELF dependencies out of the CUDA extension with
  explicit runtime symbol loading if distributing a manylinux wheel that
  relies on NVIDIA pip packages. Otherwise use a platform-specific Linux
  artifact with documented system requirements, or vendor only NVIDIA
  libraries allowed under [Attachment A of the CUDA EULA](https://docs.nvidia.com/cuda/eula/).

A compact CUDA companion wheel can install only the CUDA extension and
its loader, declare the matching Hilbera version and NVIDIA runtime
requirements, and leave the CPU artifact unchanged. It needs a distinct
distribution name and its own publication setup if published. Python
ABI3 does not stabilize Hilbera's C++ Runtime contract, CUDA library ABI,
GPU code architecture, or driver support. Pin the companion to the CPU
build it was tested with, use the same nanobind split-mode ABI, and verify
the C++ platform ABI. Validate on a clean driver-only machine with no Toolkit
or CUDA library search paths. A compatible NVIDIA driver remains a system
requirement; check
[CUDA driver compatibility and PTX limitations](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
against the chosen toolkit and GPU code targets.
