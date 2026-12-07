# Hilbera

[中文](README.cn.md)

Hilbera is a finite-dimensional quantum mechanics library. The examples below put the physical equation next to the corresponding code.

## Install and configure

The CPU wheels for Windows and manylinux x86-64 include LP64 OpenBLAS and
LAPACK. Install with `pip install hilbera` once the release is on PyPI. No
CUDA components are installed for CPU use. The wheels use CPython's stable
ABI starting at 3.11 on regular (GIL-enabled) builds.

**CUDA wheels are Windows x86-64 only.** Install `pip install "hilbera[cuda]"`
and select `hb.configure(backend="cuda", precision="fp64")`. The extra pulls
in the matching CUDA companion and NVIDIA's runtime wheels. You need a
compatible NVIDIA GPU (Turing or newer) and a driver supporting CUDA 13.2
or later, but no CUDA Toolkit, compiler, or DLL search path setup. For
unpublished wheels, see the [artifact installation instructions](docs/distribution.md#cuda-wheel).

Build from source with `python -m pip install ".[arrays]"` (CPython 3.11+, a
C++17 compiler, CMake 3.26+, and LP64 OpenBLAS with LAPACK enabled).
Set CMake's `CMAKE_PREFIX_PATH` if OpenBLAS is outside its default search
path. For a source build on Windows, `HILBERA_BLAS_DLL_DIR` can point to the
OpenBLAS runtime DLL directory. The `arrays` extra enables NumPy array
inspection via `matrix`; it is optional for execution. Install `.[qutip]`
to use the optional FP64 QuTiP reference backend.

To build CUDA from source instead (including on Linux), use a compatible
NVIDIA driver and CUDA Toolkit:

~~~sh
python -m pip install ".[arrays]" --config-settings cmake.define.HILBERA_CUDA=ON --config-settings cmake.define.CMAKE_CUDA_ARCHITECTURES=native
~~~

On Windows use an MSVC toolchain supported by your CUDA toolkit and make its
DLLs available (usually via `CUDA_PATH`). For distributable builds replace
`native` with the target CUDA architecture list.

~~~python
import hilbera as hb

hb.configure(backend="native", precision="fp64", seed=7)
# hb.configure(backend="cuda", device=0, precision="fp32", seed=7)
# hb.configure(backend="qutip", precision="fp64", seed=7)
~~~

This sets the numerical environment, independent of the model. The native
CPU backend in FP64 is the default. Sampling advances the configured stream
across evolutions and measurements. CUDA retains evaluated states and maps
on the selected device. `matrix` explicitly exports a copy. After switching
devices or precision, use `hb.transfer(value)` to migrate an existing
numerical expression; the original keeps its storage and precision.

`hb.configure(cpu_threads=2)` sets the process-wide thread limit for the
OpenBLAS instance linked to Hilbera. `hb.cpu_threads()` reports the effective
limit. By default Hilbera keeps OpenBLAS's startup choice, capped by the process
CPU affinity where available. The Windows wheel starts its private BLAS pool
on the first parallel BLAS call. To run independent trajectories in several
processes, call `hb.configure(cpu_threads=1)` in each worker's initializer,
before any numerical work. This leaves other BLAS libraries and the process
environment unchanged. A source build linked to a system OpenBLAS uses that
library's own pool startup policy.

## Electron–nuclear hyperfine Hamiltonian

For two spin-$1/2$ degrees of freedom, define the electronic and nuclear spin operators in their own spaces. Use dimensionless spin operators and frequencies in MHz:

$$
\frac{H}{h} = \nu_e S_z + \nu_n I_z
+ A_\parallel S_z I_z + \frac{A_\perp}{2}(S_+ I_- + S_- I_+).
$$

~~~python
from hilbera import HilbertSpace, Ket, MHz, coherent, dag, evolve, matrix, ns

e0, e1 = Ket(), Ket()
electron = HilbertSpace(e0, e1)
n0, n1 = Ket(), Ket()
nucleus = HilbertSpace(n0, n1)

Sz = (e0 @ dag(e0) - e1 @ dag(e1)) / 2
Iz = (n0 @ dag(n0) - n1 @ dag(n1)) / 2
Sp = e0 @ dag(e1)
Ip = n0 @ dag(n1)
Sm, Im = dag(Sp), dag(Ip)

nu_e, nu_n = -5.0, -0.53
A_parallel, A_perp = 2.16, 2.70
H_mhz = (
    nu_e * Sz + nu_n * Iz
    + A_parallel * (Sz @ Iz)
    + A_perp / 2 * (Sp @ Im + Sm @ Ip)
)

psi0 = e1 & n0
psi = evolve(psi0, coherent(MHz(H_mhz)), ns(20))
H_matrix = matrix(H_mhz, space=electron & nucleus)
~~~

The input state $|e_1\rangle\otimes|n_0\rangle$ establishes the factor order. In that space, `Sz @ Iz` means $S_z\otimes I_z$, and `nu_e * Sz` means $\nu_e S_z\otimes\mathbb I_n$. `MHz(...)` converts $H/h$ in MHz to $H/\hbar$ in rad/µs.

Use `on(H_mhz, electron & nucleus)` to bind the joint space before a calculation. Space identity, rather than dimension, determines which factor an operator acts on. If the same space occurs twice, use an explicit placement such as `Sz & identity(electron)` to select the left factor.

## Independent decay channels

Take $L_e=\sqrt{\gamma_e}|e_0\rangle\langle e_1|$ and $L_n=\sqrt{\gamma_n}|n_0\rangle\langle n_1|$. The Lindblad equation is

$$
\dot\rho = -i[H/\hbar,\rho] + \mathcal D[L_e]\rho + \mathcal D[L_n]\rho,
\qquad
\mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L,\rho\}.
$$

~~~python
from math import sqrt
from hilbera import dissipator, evolve_once, expectation

L_e = sqrt(0.10) * (e0 @ dag(e1))  # Rate in inverse microseconds
L_n = sqrt(0.01) * (n0 @ dag(n1))
dynamics = coherent(MHz(H_mhz)) + dissipator(L_e) + dissipator(L_n)

rho = evolve(psi0, dynamics, ns(100))
Iz_mean = expectation(rho, Iz)
psi_shot = evolve_once(psi0, dynamics, ns(100))
~~~

Each `dissipator(...)` adds its own channel. `evolve` returns the deterministic ensemble state; `evolve_once` returns the endpoint of one realization. A mixed input stays in the density-operator representation. `expectation(rho, Iz)` computes $\operatorname{Tr}[\rho(\mathbb I_e\otimes I_z)]$ from the local nuclear observable.

For an envelope and a carrier, use the symbolic time `t` in microseconds.
Here $\omega$ is in rad/µs and $\Omega$ is in MHz:

~~~python
from hilbera import cos, exp, t

Sx = (Sp + Sm) / 2
Omega, omega, phi = 1.4, 8.0, 0.2
t0, sigma = 0.30, 0.08
H_drive_mhz = Omega * exp(-((t - t0) / sigma)**2 / 2) * cos(omega * t + phi) * Sx
psi_shot = evolve_once(psi_shot, dynamics + coherent(MHz(H_drive_mhz)), ns(500), start=ns(100))
~~~

Native CPU and CUDA evaluate these coefficients without Python calls during
integration. `time_coefficient(f)` remains available on CPU and QuTiP for
opaque callables. CUDA reports an error for such a callback. Use `start=`
for absolute time, `breakpoints=` for known discontinuities, and
`max_step=` to resolve short or fast features. FP32 and FP64 have separate
default tolerances; use FP64 when small rates, detunings, or tight tolerances
require it. Time and scalar phase remain double precision in both modes.

Repeated calls automatically reuse numerical preparations. Optional
`compile(dynamics, space=electron & nucleus)` prepares ahead of time or
binds an `OperatorSpace` layout for deterministic density evolution.

## Photon measurement and conditional state

For $|\Psi\rangle=(|e_0,0\rangle+|e_1,1\rangle)/\sqrt 2$, a photon-number measurement contracts only the field factor:

$$
|\widetilde\psi_m\rangle=(\mathbb I_e\otimes\langle m|)|\Psi\rangle,
\qquad p_m=\|\widetilde\psi_m\|^2.
$$

~~~python
from hilbera import Instrument, density, instrument_map, measure, trace

vacuum, photon = Ket(), Ket()
field = HilbertSpace(vacuum, photon)
joint = ((e0 & vacuum) + (e1 & photon)) / sqrt(2)
read_light = Instrument({0: dag(vacuum), 1: dag(photon)})

outcome, electron_after = measure(joint, read_light)

click = instrument_map(read_light, 1)
rho_click = click @ density(joint)
p_click = trace(rho_click).real
~~~

`measure` samples an outcome and normalizes the remaining electron state. In the last three lines, the input density supplies the joint space. The click map removes the field and returns $\rho_{\rm click}=\mathcal I_1(\rho)$ on the electron space, with trace $p_1=1/2$. Pass a single Kraus operator directly, or give a tuple for an outcome with several Kraus terms. The latter sums their contributions without sampling a Kraus index.

A follow-up decay acts on the electron space returned by `click`, with the click probability still in the trace:

~~~python
from hilbera import evolution_map

wait = evolution_map(dissipator(L_e), ns(20))
read_then_wait = wait @ click
rho_after_wait = read_then_wait @ density(joint)
~~~

The map retains its Kraus operators, evolution intervals, and composition. Once the context is known, `source` and `target` describe the Hilbert spaces without running a solver. `compile` prepares reusable actions; use `read_then_wait.matrix()` only when you explicitly need the superoperator matrix. For a square map, `E.solve(rhs)` uses a coordinate factorization. If the output cannot determine the input space uniquely, pass `space=` or `layout=`. An `OperatorSpace` selects coordinates, such as invariant direct-sum blocks.

## Optical driving across a direct sum

Let $G=\operatorname{span}\{|g\rangle\}$ and $E=\operatorname{span}\{|e_x\rangle,|e_y\rangle\}$. The dipole $D=|e_y\rangle\langle g|$ maps $G$ to $E$. In the declared direct sum $G\oplus E$, Hilbera places the dipole in the corresponding off-diagonal block:

$$
\widetilde D=J_e D J_g^\dagger,
\qquad \frac{H_{\rm opt}}h=\frac{\Omega}{2}(\widetilde D+\widetilde D^\dagger).
$$

~~~python
g, ex, ey = Ket(), Ket(), Ket()
G = HilbertSpace(g)
E = HilbertSpace(ex, ey)
optical = G | E

D = ey @ dag(g)
Omega = 10.0  # MHz
H_opt_mhz = Omega / 2 * (D + dag(D))
initial_optical = optical.left @ g
psi_exciting = evolve(initial_optical, coherent(MHz(H_opt_mhz)), ns(25))
~~~

The resonant pulse prepares $(|g\rangle-i|e_y\rangle)/\sqrt 2$. Here `initial_optical` supplies the direct-sum context; `D @ g` by itself still returns a ket in `E`. A local ground-state operator is zero on the other sectors, so `on(identity(G), optical)` is the ground-state projector. Use `H_ground | identity(E)` when the excited block should instead have an identity. If a space can be reached in more than one way, select the sector or factor explicitly.

## Development

Run `python -m pip install -e ".[tests]"` and `python -m pytest` (CUDA checks
run when the CUDA extension and device are available).
See [the architecture](docs/architecture.md) for the placement rules and backend contract.
Native evolution and measurement preserve sparse entries and local tensor
actions where the model supplies that structure. See [native performance and
accuracy](docs/performance.md) for measured CPU and CUDA timings, including
first-use costs for stiff sparse density flows.
Hilbera is distributed under the [MIT License](LICENSE).
