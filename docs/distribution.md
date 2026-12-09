# Binary Distribution

## CPU wheel artifacts

[Wheel artifacts](../.github/workflows/cpu-wheel-artifacts.yml) builds one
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
  nanobind, Boost, OpenBLAS and Reference LAPACK. The
  [license texts](../packaging/licenses/) also carry the Windows
  compiler-runtime notices. Eigen is used as headers; the wheel does not
  install Eigen or a separate LAPACK library.
- The Windows and Linux x86-64 wheels also declare Intel's
  [oneMKL runtime](https://pypi.org/project/mkl/) as an install dependency,
  without copying Intel libraries into the Hilbera wheel. pip cannot select
  dependencies by CPU vendor, so the dependency is installed on AMD too.
  The runtime is opened only on Intel x86-64. No oneAPI toolkit is needed.

The workflow audits the repaired wheel with `abi3audit --strict`. Two fresh
virtual environments install the same wheel as a binary on CPython 3.11
and 3.14, outside the checkout and without a build-time BLAS search path.
The smoke test checks the packaged OpenBLAS and whether oneMKL is loaded
on the intended CPU. It exercises FP32/FP64 time-dependent evolution,
trajectories, measurement, FP64 spectral decomposition, and the CPU thread
setting and query. On Windows it also checks lazy OpenBLAS workers when
OpenBLAS is selected. A source build still requires a compatible LP64
OpenBLAS with LAPACK and a supported compiler.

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

## Native mathematical-core dependency

The source build additionally requires Boost.Multiprecision headers >=1.87,<2.
On Linux/macOS, `cmeel-boost` supplies them as a build dependency (the
reproducible build constraint pins 1.90.0). Its [published files](https://pypi.org/project/cmeel-boost/1.90.0/#files)
do not include Windows wheels, so Windows does not request that Python
package. Source builders set `BOOST_ROOT` or `HILBERA_BOOST_ROOT` to the
directory containing `boost/`. The existing Windows wheel workflow instead
extracts only the headers from the official [Boost 1.90.0 archive without documentation](https://archives.boost.io/release/1.90.0/source-nodocs/),
with SHA-256 `e3140d87a2907fafa5599fd9d4fe9edee88ee1fbddbc7cd0efde9953e95ce30b`
checked against the [upstream manifest](https://archives.boost.io/release/1.90.0/source-nodocs/boost_1_90_0.tar.bz2.json).
It does not build Boost binary libraries.
`cpp_int` and rational arithmetic preserve arbitrary symbolic dimensions and
exact binary-constant proofs; Runtime arrays still check addressability and
LP64 BLAS limits at numerical boundaries. There is no GMP dependency, new
Boost shared-library link, Python Fraction execution path, or extra numerical
runtime. Only the main `_core` target includes these headers. Boost Software
License 1.0 is included in the existing license bundle.

The required Multiprecision subset supports the existing C++17 MSVC and
GCC/Clang toolchains. The Native-core study built and tested Linux Release;
it did not build wheels, Windows or CUDA. Wheel sizes and hardware checks
below describe earlier distribution artifacts, not newly validated binaries.
The current Runtime transaction header changes the private C++ ABI, so an old
CUDA companion must be rejected and rebuilt from the same source/toolchain.
CMake fingerprints both `runtime.hpp` and `transaction.hpp`; the Runtime
capsule additionally includes the compiler/CRT or standard-library ABI identity.
Split nanobind and the cp311-abi3 target remain
unchanged. Header-only Boost remains a build dependency, not an installed
Hilbera runtime requirement.

## CUDA wheel

The CUDA companion is a Windows x86-64 `cp311-abi3` wheel for regular
CPython 3.11 and later, subject to `nanobind-backend` availability. Linux
CUDA remains a source build; there is no Linux CUDA wheel. The CPU wheels
are independent of both the companion and the NVIDIA driver.

Once the packages are on PyPI, use `pip install "hilbera[cuda]"`. Before
publication, put the matching Windows CPU and CUDA wheels in `wheelhouse`:

```powershell
python -m pip install --only-binary=:all: --find-links .\wheelhouse "hilbera[cuda]==0.1.0"
```

```python
import hilbera as hb

hb.configure(backend="cuda", precision="fp64")
```

The driver must report CUDA 13.2 or later (the corresponding NVIDIA branch
is [R595](https://developer.nvidia.com/blog/cuda-13-2-introduces-enhanced-cuda-tile-support-and-new-python-features/));
`nvidia-smi` shows the driver's CUDA version. Local tests used an RTX 2000
Ada with driver 596.36. The wheel contains SASS for `sm_75`, `80`, `86`,
`89`, `90`, `100`, and `120`, and `compute_120` PTX for compatible newer
devices. This targets Turing and newer, with native code on the listed
architectures and binary-compatible minor revisions; PTX JIT requires a
compatible driver. Only `sm_89` has been tested on hardware for this pair.
Both precisions are in the same wheel.

The build pins [CUDA 13.2.51](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components)
so the cuSOLVER spectral path stays enabled. The NVIDIA wheels below provide
the DLLs; no NVIDIA DLL is copied into either Hilbera wheel.

| pip dependency | DLLs |
| --- | --- |
| `nvidia-cublas==13.3.0.5` | `cublas64_13.dll`, `cublasLt64_13.dll` |
| `nvidia-cusolver==12.1.0.51` | `cusolver64_12.dll` |
| `nvidia-cusparse==12.7.9.17` | `cusparse64_12.dll` |
| `nvidia-nvjitlink==13.2.51` | `nvJitLink_130_0.dll` (cuSOLVER/cuSPARSE dependency) |

The [Windows hybrid CUDA runtime](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-compiler-driver-nvcc/index.html#cudart-none-shared-static-hybrid-cudart)
loads `nvcudart_hybrid64.dll` from the NVIDIA display driver. Device-side
Philox needs no host cuRAND DLL. The NVIDIA runtime wheels are redistributed
by NVIDIA on PyPI under their own terms. The companion includes the
[notices for compiled CUDA device code](../packaging/cuda/LICENSE-CUDA.txt)
and the nanobind license. The local CPU/CUDA wheels are about 15.46/1.58 MiB;
the NVIDIA wheels total about 733 MiB to download and 943 MiB installed.
With both Hilbera wheels and `nanobind-backend`, the installed files occupy
about 996 MiB on CPython 3.12, not including Python or the driver.

`hilbera` owns the Python API and `_core`; `hilbera-cuda` owns only
`hilbera_cuda`, including its loader and `_cuda`. Selecting CUDA loads the
DLLs from the installed distributions without relying on `CUDA_PATH` or
changing `PATH`. If a conflicting DLL is already loaded, use a fresh process
with compatible NVIDIA packages. Missing dependencies, an incompatible
driver, or an unavailable device produce an error. None of these conditions
falls back to CPU. For a source build without the companion installed,
`HILBERA_CUDA=ON` still builds the CUDA extension in the base package.

### Building and releasing the pair

Use the `cuda` input of [Wheel artifacts](../.github/workflows/cpu-wheel-artifacts.yml),
or push a `cuda-wheel-check-*` tag to check a development commit explicitly.
This builds only the Windows pair. It uses the same MSVC toolchain and audits
both with `abi3audit`. A separate Windows job installs the artifacts without
the Toolkit and checks DLL loading and the no-device error. On a GPU machine,
run `python -I tests/cuda_wheel_smoke.py` in the wheel-only environment.

For a manual wheel build, use the same x64 MSVC toolchain and nanobind build
inputs for both packages. Build and repair the CPU wheel as in the workflow
(`delvewheel --no-mangle msvcp140.dll` keeps the C++ runtime shared), then
build the companion from the same checkout with CUDA Toolkit 13.2.51:

```powershell
$env:PIP_BUILD_CONSTRAINT = (Resolve-Path packaging/wheel-build-constraints.txt).Path
python -m build --wheel --outdir wheelhouse packaging/cuda
```

The companion is a binary-only distribution, built from the base repository.
It depends on the exact base version. The two extensions must also agree on
the private Runtime C++ ABI: the binding checks both shared Runtime headers' fingerprint
and compiler/CRT ABI identifier before accepting a CUDA runtime capsule.
Python Stable ABI alone does not make independently built binaries compatible.

For an authorized release, update both versions and their reciprocal dependency
pins in the two `pyproject.toml` files. Use one verified commit for the
artifacts and release tag; do not rebuild during publication. The companion
needs its own PyPI project and Trusted Publisher. Upload the companion first,
then the matching base release so its CUDA extra can resolve immediately.
Use the configured workflow filename and GitHub Environment for each project.
The artifact workflow does not publish either package.
