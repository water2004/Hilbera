# Hilbera

[中文](README.cn.md)

Hilbera describes finite-dimensional quantum systems with states, operators, generators and measurement instruments. Its C++17 core owns the mathematical objects, structure analysis and numerical execution; Python provides the public modeling interface. The examples below build a two-spin model and follow a measurement branch through its subsequent evolution.

[Public API reference (中文)](docs/public-api.cn.md) · [Runnable example](examples/public_api.py) · [Mathematical operations example](examples/math_completeness.py) · [Mathematical completeness study (中文)](docs/mathematical-completeness-study.cn.md)

[Shared mathematical structures (中文)](docs/systematic-structure-study.cn.md) · [Numerical core study (中文)](docs/numerical-core-study.cn.md) · [Measured performance](docs/performance.md)

[Exact low rank (中文)](docs/exact-low-rank-study.cn.md) · [Advanced numerics (中文)](docs/advanced-numerics-study.cn.md) · [Runnable example](examples/advanced_numerics.py)

## Install and configure

The CPU wheels for Windows and manylinux x86-64 include LP64 OpenBLAS and
LAPACK. On Intel x86-64, Hilbera automatically uses the LP64 Intel oneMKL
runtime installed as a dependency; other processors use OpenBLAS. Install
with `pip install hilbera` once the release is on PyPI. No CUDA components
are installed for CPU use. The wheels use CPython's stable ABI starting at
3.11 on regular (GIL-enabled) builds.

**CUDA wheels are Windows x86-64 only.** Install `pip install "hilbera[cuda]"`
and select `hb.configure(backend="cuda", precision="fp64")`. The extra pulls
in the matching CUDA companion and NVIDIA's runtime wheels. You need a
compatible NVIDIA GPU (Turing or newer) and a driver supporting CUDA 13.2
or later, but no CUDA Toolkit, compiler, or DLL search path setup. For
unpublished wheels, see the [artifact installation instructions](docs/distribution.md#cuda-wheel).

Build from source with `python -m pip install ".[arrays]"` (CPython 3.11+, a
C++17 compiler, CMake 3.26+, and LP64 OpenBLAS with LAPACK enabled).
On Linux and macOS, the isolated build installs the Boost headers used for
exact integer and rational arithmetic. On Windows, install Boost headers (`>=1.87,<2`)
and set `BOOST_ROOT` to the directory containing `boost/` (or supply CMake
`HILBERA_BOOST_ROOT`). No Boost libraries need to be compiled or installed
as runtime dependencies.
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

The initial defaults are native CPU and FP64. `configure` changes only the
arguments supplied. Each numerical call first uses any explicit
`backend=`, `device=` and `precision=`, then inherits unspecified settings
from its resident numerical inputs, then uses the defaults. Conflicting
inputs require the conflicting setting to be specified. A device ordinal
selects CUDA if no backend is named, including in `hb.configure(device=0)`.
QuTiP uses FP64. Custom solver adapters implement the extension contract in `hilbera.backends.Backend`.

An explicit change moves the data needed for that call. The original value
keeps its storage; switching FP32/FP64 on the same GPU stays on the device.
`hb.transfer(value, backend=..., device=..., precision=...)` moves resident
numerical data explicitly. With no options it targets the configured defaults.
Basis vectors and frozen input coordinates first take on a numerical environment
when a calculation evaluates them.
`matrix` exports coordinates to the host. Each runtime has a continuing
random stream shared by evolution and measurement. `configure(seed=...)`
restarts only the selected stream; simply switching environments does not.
Seed each environment you use to reproduce a mixed-backend run, or supply
an explicit `rng` to the sampling operations.

`hb.configure(cpu_threads=2)` sets Hilbera's BLAS thread limit for the process;
`hb.cpu_threads()` reports it. By default Hilbera takes the chosen library's
startup limit, capped by CPU affinity where available. Intel oneMKL uses a
thread-local limit scoped to Hilbera's calls. The Windows wheel's private
OpenBLAS pool starts at the first parallel call. To run independent
trajectories in several processes, call `hb.configure(cpu_threads=1)` in each
worker's initializer. A source build sharing a system OpenBLAS shares its
thread setting with other users of that same library.

## One shared native core

Spaces and expressions acquire their native representation when they are
created. The core keeps persistent physical identities, an exact configuration
Decision/Product DAG, real map endpoints and shared immutable expression nodes.
Adding local operators builds this same graph; evolution consumes its existing
handles directly. There is no public compilation step or second Python
mathematical execution engine.

The core also owns exact support and coefficient proofs, reachable coordinates,
compact resident arrays, finite sums of products, execution preparation and
bounded caches. Symbolic dimensions and configuration counts use arbitrary-size
integers: a legal symbolic space can exceed any array's addressable dimension.
Capacity checks occur when numerical coordinates or storage are requested.
CPU and CUDA use the same mathematics and execution decisions, with the
device-specific work confined to the numerical Runtime.

Python supplies operator syntax, public types, NumPy import/export, user
callbacks, arbitrary measurement labels and the QuTiP/custom-backend boundary.
Pure native work releases the GIL. Known resident owners are locked in a common
order for transfers and calls spanning runtimes; reentry into the same Runtime
is supported. An unforeseen cross-runtime callback that conflicts with an
opposite ongoing acquisition raises a recoverable exception. It does not retry
the callback or replay random draws. See the [execution contract](docs/public-api.cn.md#执行环境保存和错误)
and [architecture](docs/architecture.md) for ownership and lifecycle details.

The same native core supplies [stable QR/SVD and outer contractions](docs/stable-factorization-study.cn.md),
[certified structured preconditioned solves](docs/preconditioned-solvers-study.cn.md),
and [triangular exponentials and bounded stiff time-dependent propagation](docs/advanced-propagation-study.cn.md).
These are automatic numerical capabilities with explicit error and device boundaries;
they do not add rank truncation or require users to select internal solvers.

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

psi0 = hb.joint(e1, n0)
psi = evolve(psi0, coherent(MHz(H_mhz)), ns(20))
H_matrix = matrix(H_mhz, space=electron & nucleus)
~~~

The input state identifies the joint physical system. `electron & nucleus` and `nucleus & electron` are the same space, and `hb.joint(e1, n0)` and `hb.joint(n0, e1)` are the same physical state. In that system, `Sz @ Iz` means $S_z\otimes I_z$, and `nu_e * Sz` means $\nu_e S_z\otimes\mathbb I_n$. `MHz(...)` converts $H/h$ in MHz to $H/\hbar$ in rad/µs.

Each independent spin has its own persistent space identity. A Hilbert space is determined by its allowed configurations of these identities. Tensor products describe simultaneous independent degrees of freedom; direct sums describe orthogonal alternatives that can remain in quantum superposition. Order, parentheses and distributing a product over a sum do not change the space. `electron & electron` is rejected: a second physical spin requires a second space declaration. Repeating the same configuration in a direct sum also raises an error. The input supplies the complete system for evolution; `space=electron & nucleus` supplies it for matrix inspection. Independent local operators alone do not choose between a tensor product and a direct sum.

To start from numerical coordinates, use `hb.ket(amplitudes, space=electron)` or `hb.operator(entries, source=electron)`. A rectangular matrix also takes `target=`. Default coordinates follow a canonical factorization of the physical configuration family, with primitive basis vectors in declaration order; distributively equivalent constructions use the same coordinates. `hb.Basis(*vectors)` explicitly selects an ordered orthonormal basis. Export with `source_basis=` and `target_basis=`; import a ket with `basis=`, or an operator with `source_basis=` and `target_basis=`. Imports convert once to canonical resident coordinates. Space serialization uses schema 3 to preserve identities, the Native configuration DAG and original basis associations. Schemas 1 and 2 are explicitly rejected; export their coordinates with the previous code and import using their original explicit basis.

## Joint states, weights and normalization

`joint()` combines independent systems while preserving correlations already
inside each input. Use it for kets, bras or density operators:

~~~python
psi_e = hb.normalize(e0 + .5j * e1)
psi_n = hb.normalize(n0 + n1)
psi_product = hb.joint(psi_e, psi_n)
bra_product = hb.joint(dag(psi_e), dag(psi_n))

rho_e = .6 * hb.density(e0) + .4 * hb.density(e1)
rho_n = .7 * hb.density(n0) + .3 * hb.density(n1)
rho_product = hb.joint(rho_e, rho_n)
rho_with_pure_factor = hb.joint(hb.density(psi_e), rho_n)

K_filter = .8 * (e0 @ dag(e0)) + .4 * (e1 @ dag(e1))
filtered = K_filter @ rho_product @ dag(K_filter)
filter_weight = hb.trace(filtered).real
conditional = hb.normalize(filtered)

ket_branch = K_filter @ psi_product
ket_weight = hb.norm(ket_branch)**2
ket_conditional = hb.normalize(ket_branch)
~~~

Each input must have a complete physical space, and inputs cannot share a
physical degree of freedom. All inputs must be kets, all bras, or all densities;
`density()` makes the pure-to-density conversion explicit. `joint()` retains
exact products, finite product sums, compact coordinates and internal
correlations where present. It does not add correlations between its inputs or
change their weights. Ket/Bra `&` has been removed; space `&` and `|`, and the
existing Ket/Bra direct-sum `|`, remain.

`norm()` is the Hilbert norm of a Ket or Bra. `normalize()` divides a vector by
that norm, or a density by its positive real trace. It rejects zero norm, zero
trace, nonfinite input and invalid density data, using the selected precision
for numerical validation. A zero vector has `norm(...) == 0`. Ordinary Operators
have no inferred norm or normalization; use `density(X)` only when X is intended
as a density candidate. Both operations preserve resident precision/device and
use structured contractions, including all Gram cross terms. Balancing scales
helps with tiny weights; it cannot recover entries already lost to rounding.

The Native expression retains the density role and distinguishes exact proofs,
numerical validation, declarations and unknown properties. Positive sums,
nonnegative scales, complete congruences such as `K @ rho @ dag(K)`, joint
densities and proved completely positive maps preserve the relevant properties.
Unit trace is separate. General maps, subtraction and arbitrary complex scaling
do not automatically preserve density semantics. None of these operations
normalizes a branch. `evolve` and `expectation` retain their normalized-input
contract; use `evolution_map(...) @ filtered` to propagate its original weight.

A state on the electron space is not implicitly a state on electron plus
nucleus. Add the nuclear state with `joint()`, or use an explicit preparation
map. Ordinary local operators still extend in the physical context supplied by
an existing state, and valid preparation, contraction and local Kraus actions
continue to work.

## Eigenstates and selected eigenspaces

Native eigendecomposition returns Hilbera Kets with the original space identity:

~~~python
system = electron & nucleus
energies, states = hb.eigh(MHz(H_mhz), space=system)
Q = states[0] @ dag(states[0]) + states[1] @ dag(states[1])
omega_rot = 1.7
frame = hb.identity(system) - Q + hb.harmonic(-omega_rot) * Q
H_rot = MHz(H_mhz) - omega_rot * Q

complex_values, right_states = hb.eig(Sp + .2j * Sz)
~~~

Here the eigenvalues of H/ħ are angular frequencies in rad/µs. `eigh()` returns
ascending real values and normalized eigenstates as two tuples. It validates
Hermiticity at the selected precision; accepted rounding-sized defects use the
Hermitian part, with residuals checked against the original input. Independent
tensor sums and exact reducing blocks use local decompositions, retaining
product states or compact support. Unresolved expressions need `space=`;
rectangular maps are rejected. Freeze a timed operator with `at_time()` first.

Eigenvector phase and the basis within a degenerate eigenspace are not unique.
Selecting an entire eigenspace and summing its outer products gives a projector
independent of those basis choices. The selection of a physical branch remains
the caller's responsibility; close numerical eigenvalues are not merged into an
exact degeneracy. `eig()` returns complex values ordered by real then imaginary
part, with normalized right eigenvectors. They need not be orthogonal or linearly
independent for nonnormal or defective matrices. A small backward residual is
not a forward-error guarantee for a poorly conditioned eigenproblem.

Use `hb.eigh(H, k=4, which="lowest")` for the four lowest Hermitian eigenpairs,
or `which="highest"` for the highest; either result is sorted in ascending order.
Omitting `k` preserves the complete-spectrum call. Native sparse subspaces check
the true residual, orthogonality and a full-domain numerical count before
accepting global extrema. Independent tensor sums generate only needed state
combinations. A boundary degeneracy returns an orthonormal subset of the requested
size, not its entire eigenspace. Unconverged requests fail instead of returning
unmarked partial results. Interior targets, non-Hermitian partial spectra and
generalized eigenproblems remain unsupported; dense fallbacks have finite budgets.
See [the advanced numerics study](docs/advanced-numerics-study.cn.md) for accuracy
semantics and the supported global-count checks.

## Independent decay channels

Take $L_e=\sqrt{\gamma_e}|e_0\rangle\langle e_1|$ and $L_n=\sqrt{\gamma_n}|n_0\rangle\langle n_1|$. The Lindblad equation is

$$
\dot\rho = -i[H/\hbar,\rho] + \mathcal D[L_e]\rho + \mathcal D[L_n]\rho,
\qquad
\mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L,\rho\}.
$$

~~~python
from math import sqrt
from hilbera import dissipator, sample_evolution, expectation

L_e = sqrt(0.10) * (e0 @ dag(e1))  # Rate in inverse microseconds
L_n = sqrt(0.01) * (n0 @ dag(n1))
dynamics = coherent(MHz(H_mhz)) + dissipator(L_e) + dissipator(L_n)

rho = evolve(psi0, dynamics, ns(100))
Iz_mean = expectation(rho, Iz)
psi_shot = sample_evolution(psi0, dynamics, ns(100))
~~~

Each `dissipator(...)` adds its own channel. In a conditional `evolution_map`, `no_jump=L_e` selects the electronic decay if the amplitude names a unique channel. If an amplitude occurs twice, `no_jump=1` selects declaration index 1 (the second channel). `evolve` returns the deterministic ensemble state; `sample_evolution` returns the endpoint of one realization. A mixed input stays in the density-operator representation. `expectation(rho, Iz)` computes $\operatorname{Tr}[\rho(\mathbb I_e\otimes I_z)]$ from the local nuclear observable.

A numerical result carries its backend and precision into the next call.

~~~python
psi32 = sample_evolution(psi_shot, dynamics, ns(20), backend="native", precision="fp32")
psi32 = sample_evolution(psi32, dynamics, ns(20))
Iz_mean32 = expectation(psi32, Iz)
~~~

With the CUDA companion installed, use `backend="cuda"` on the first line to run all three operations on that GPU. Use `backend="native", precision="fp64"` on a subsequent call to move back to CPU. The Hamiltonian here is static. For a driven system, supply the absolute `start=` of each interval.

For an envelope and a carrier, use the symbolic time `t` in microseconds.
Here $\omega$ is in rad/µs and $\Omega$ is in MHz:

~~~python
from hilbera import cos, exp, t

Sx = (Sp + Sm) / 2
Omega, omega, phi = 1.4, 8.0, 0.2
t0, sigma = 0.30, 0.08
H_drive_mhz = Omega * exp(-((t - t0) / sigma)**2 / 2) * cos(omega * t + phi) * Sx
psi_shot = sample_evolution(psi_shot, dynamics + coherent(MHz(H_drive_mhz)), ns(500), start=ns(100))
~~~

Native CPU and CUDA evaluate these coefficients without Python calls during
integration. `time_coefficient(f)` remains available on CPU and QuTiP for
opaque callables. CUDA reports an error for such a callback. Native piecewise
expressions expose their interval boundaries directly:

~~~python
pulse = hb.piecewise((.20, .24, 1.5), (.24, .30, .7 * hb.cos(omega * hb.t)))
pulsed = coherent(MHz(H_mhz + pulse * Sx))
psi_pulsed = evolve(psi0, pulsed, .4, start=.1)
~~~

Each tuple is `(start, end, value)` on an absolute half-open interval
`start <= t < end`, in microseconds. Bounds must be finite and ordered with
`start < end`; intervals can be supplied in any order, may touch, and cannot
overlap. `default=0` applies outside them, including gaps. Values and the default
can be numbers or symbolic Scalars, evaluated at the original absolute time:
entering an interval does not reset a carrier's phase. Addition and multiplication
retain the combined boundaries and local constant/harmonic structure. The
example needs no repeated `breakpoints` or pulse-width `max_step` declaration.

`start=` remains physical time, `rtol=`/`atol=` specify numerical accuracy, and
`max_step=` remains optional advanced control. For an opaque callback, supply
known discontinuities through `breakpoints=` and any required step restriction;
Hilbera cannot infer all hidden jumps or fast features. Internal native time
boundaries preserve the single stochastic survival process and channel order.
FP32 and FP64 have separate
default tolerances; use FP64 when small rates, detunings, or tight tolerances
require it. Time and scalar phase remain double precision in both modes.

Repeated calls automatically reuse numerical preparations. Native execution
combines proved reachable coordinates with local tensor actions. Kets and
operators can keep compact Runtime arrays between calls; missing coordinates
mean exact zeros on the unchanged physical space. Evolution, Kraus operations,
local measurement and partial trace can continue from this storage, and a new
generator can enlarge it. Irregular support and cross-sector coherences remain
valid: a direct sum alone never implies a block-diagonal density operator.

For `psi = hb.joint(psi_A, psi_B)`, ordinary `evolve` can propagate the existing local
factors directly. Coherent sums of a few products, and products of local mixed
states, can also remain factored. Their norms and collective-jump weights
include all Gram cross terms. Sampled evolution still uses one joint survival
threshold and the original ordered channels; it does not sample independent
local trajectories. FP32 stochastic execution retains the established waiting
path where compressed survival errors would violate its phase accuracy.

The executor compares complete, restricted and locally restricted tensor
problems, including preparation, batch width and data movement. It expands a
product sum when its management and contraction costs exceed the ordinary
representation. No small nonzero term or Schmidt coefficient is truncated.
`matrix` explicitly exports the full mathematical object; `matrix(E)` and
`solve(E, rhs)` keep the complete map domain. There is no public layout or
storage switch. See the [Native core study](docs/native-core-study.cn.md)
for ownership, preparation and end-to-end results. The earlier
[structured execution study](docs/structured-execution-study.cn.md) retains its
historical measurements. Run the generic
[structured execution example](examples/structured_execution.py).

## Photon measurement and conditional state

For $|\Psi\rangle=(|e_0,0\rangle+|e_1,1\rangle)/\sqrt 2$, a photon-number measurement contracts only the field factor:

$$
|\widetilde\psi_m\rangle=(\mathbb I_e\otimes\langle m|)|\Psi\rangle,
\qquad p_m=\|\widetilde\psi_m\|^2.
$$

~~~python
from hilbera import Instrument, density, instrument_map, measure, measurement_outcomes, trace

vacuum, photon = Ket(), Ket()
field = HilbertSpace(vacuum, photon)
joint = hb.normalize(hb.joint(e0, vacuum) + hb.joint(e1, photon))
read_light = Instrument({0: dag(vacuum), 1: dag(photon)})

outcome, electron_after = measure(joint, read_light)
branches = measurement_outcomes(joint, read_light)

click = instrument_map(read_light, 1)
rho_click = click @ density(joint)
p_click = trace(rho_click).real
~~~

`measure` samples one label and returns the normalized electron state. `measurement_outcomes` evaluates every branch. Here both probabilities are $1/2$. The click map takes its input space from the density operator, removes the field and returns the weighted electron operator $\rho_{\rm click}=\mathcal I_1(\rho)$. Its trace is $p_1=1/2$. Give a single Kraus operator for a resolved outcome, or a tuple for a coarse outcome that sums several Kraus contributions.

A follow-up decay acts on the electron space returned by `click`, with the click probability still in the trace:

~~~python
from hilbera import evolution_map, solve

wait = evolution_map(dissipator(L_e), ns(20))
read_then_wait = wait @ click
rho_after_wait = read_then_wait @ density(joint)
recovered = solve(wait, rho_after_wait)
~~~

The product applies the click and decay stages in order, leaving `trace(rho_after_wait)` at $1/2$. Solving $\mathrm{wait}(X)=\rho_{\rm after}$ recovers the weighted input to the decay. For a general map, `solve(E, rhs)` requires a square, nonsingular map on its complete mathematical operator domain. A sparse right-hand side does not restrict that domain. Use `apply(E, rho, precision="fp64")` to choose the result environment. Explicit settings on individual stages continue to apply.

### Linear equations for repeated retries

For a retry map R and acceptance map A, a convergent retry series is
$A\sum_{n\geq0}R^n\rho=A(I-R)^{-1}\rho$. It uses the ordinary map identity and
linear solve:

~~~python
retry = .25 * hb.kraus_map(Sp + Sm)
accept = .75 * hb.identity_map(electron)
retry_input = .2 * hb.density(e1)
accumulated = hb.solve(hb.identity_map(electron) - retry, retry_input,
                       rtol=1e-9, atol=0)
accepted = accept @ accumulated
accepted_weight = hb.trace(accepted).real  # 0.2; the input weight is retained
~~~

Here retry is one quarter of a unitary channel, so its series converges on the
complete operator space. Native `solve` selects shared local tensor factors,
sparse blocks including one-way coupling, proved Sylvester equations, complete sparse LU, certified
matrix-free iteration, or a bounded dense factorization, reusing preparations.
CPU dense and sparse factors include numerical conditioning and residual checks;
an exact symbolic inverse proof is not required for general direct solving.
Its matrix-free route requires a
complete-domain contraction certificate; convergence for one right-hand side
alone does not prove invertibility. A singular inactive block is still an error,
and unsupported large problems fail explicitly rather than choosing a
pseudoinverse. Common identity spectators in sums and compositions are proved
once for map application and solving. An arbitrary sum of tensor maps need not
have a factored inverse.

`solve(..., rtol=None, atol=None)` defaults to `rtol=1e-9` in FP64 or `3e-5` in
FP32 and `atol=0`, so small branch weights are not hidden by a default absolute
tolerance. These controls concern numerical residual and iteration checks.
Retained product sums check the complete original-map residual in the Frobenius
norm, including all cross terms. The Sylvester path also checks the original
equation in Frobenius norm; general array paths use maximum-magnitude residuals.
Residual, solution error and remaining retry probability are different quantities;
conditioning or a proved contraction bound is needed to relate them. `solve`
does not normalize its result or generally assert positivity. When a positive
inverse is proved, density evidence is retained. See the
[numerical core study](docs/numerical-core-study.cn.md) for algorithms, retained
factor budgets, sparse fill limits and measured first-use, reuse and memory costs.

`matrix(read_then_wait, space=joint.space)` exports a $4 \times 16$ NumPy array. Its columns act on all column-stacked operators on the four-dimensional input, and its rows describe operators on the two-dimensional electron. Applying the two stages directly avoids allocating this array. To import superoperator coordinates, use `hb.operator_map(entries, source=joint.space, target=electron)`. Its matrix must cover the complete declared input and output operator spaces. Applying a map to one specially supported input never changes later `matrix(E)`, `solve(E, rhs)` or other applications of that map.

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
initial_optical = optical.inclusion(G) @ g
psi_exciting = evolve(initial_optical, coherent(MHz(H_opt_mhz)), ns(25))
~~~

The resonant pulse prepares $(|g\rangle-i|e_y\rangle)/\sqrt 2$. Here `initial_optical` supplies the direct-sum context; `D @ g` by itself still returns a ket in `E`. A local ground-state operator is zero on the other sectors: `Jg @ dag(Jg)` is the ground-state projector, where `Jg = optical.inclusion(G)`. `identity(optical)` is the full identity. Thus extending a local zeroth power and taking the zeroth power after extension remain different operations. A rotation `U_ground + identity(E)` preserves the excited sector.

The same nucleus can accompany both electronic configurations:

~~~python
shared = (G & nucleus) | (E & nucleus)
assert shared == (G | E) & nucleus
assert hash(shared) == hash((G | E) & nucleus)

common_nuclear = matrix(Iz, space=shared)
ground_nuclear = matrix(hb.identity(G) @ Iz, space=shared)
rho_electronic = hb.partial_trace(hb.density(hb.joint(psi_exciting, n0)), over=nucleus)
~~~

`Iz` acts on the one physical nucleus in both configurations. `identity(G) @ Iz`
restricts that action to the ground sector. The partial trace preserves the
electronic ground/excited coherence. Automatic numerical reduction also keeps
that coherence whenever present or reachable. `S.inclusion(A)` is available on
any space containing A's configurations, even when S was written as a product.

If the intended physical operation removes coherence between G and E, declare
that operation with sector projectors:

~~~python
Jg, Je = shared.inclusion(G & nucleus), shared.inclusion(E & nucleus)
Pg, Pe = Jg @ dag(Jg), Je @ dag(Je)
dephase = hb.kraus_map((Pg, Pe))
rho_dephased = dephase @ hb.density(hb.joint(psi_exciting, n0))
~~~

This map explicitly applies $\mathcal P(X)=P_gXP_g+P_eXP_e$. It retains
within-sector coherence and trace, and is defined on all of End(shared).
Its full matrix is singular, so it cannot be inverted by choosing a
block-diagonal right-hand side. The former public `OperatorSpace`, layout
arguments and encode/decode operations have been removed. Maps genuinely
defined only on a restricted operator subspace need an explicit mathematical
extension or the previous version; no zero extension is inferred. See the
[migration table](docs/public-api.cn.md#旧手动布局接口迁移).

### Local maps and measurement records

For a matter transition `D` and a record update `write = photon @ dag(vacuum)`,
`dissipator(D @ write)` acts on the declared matter and field space. Two
indistinguishable emission paths enter the same amplitude before squaring,
as in `dissipator(D_A @ write_A + D_B @ write_B)`. Two separate calls to
`dissipator` define two ordered channels.

Kets and bras are opposite directions of the same local mapping rule. A ket
inserts an independent degree of freedom, while its bra contracts it:

~~~python
matter = electron & nucleus
psi_joint = vacuum @ psi0
psi_matter = dag(vacuum) @ psi_joint
J = vacuum @ hb.identity(matter)
K = hb.dag(J)
rho_joint = hb.kraus_map(vacuum) @ hb.density(psi0)
rho_branch = hb.kraus_map(hb.dag(photon)) @ rho_joint
~~~

`J` maps matter to matter plus field, and `K` is its adjoint. Every spectator
amplitude and coherence survives. The branch trace is its probability; here
the photon branch of vacuum is zero. These are ordinary linear expressions,
with no tensor-axis or placement command. Explicit endpoint identities also
express a rectangular action as `identity(output) @ D @ identity(source)`.
The scalar tensor unit is distinct from every declared one-dimensional space.
A complete contraction returns a scalar, inspected with `scalar_value`.
Automatic insertion requires the field to be absent in every input configuration;
automatic contraction requires it to be a complete common factor. If its presence
depends on the configuration, supply the mathematical input and output of the
desired operation. A declared local composite endpoint is never silently reduced
to only the configurations found in a larger system. See [local map rules](docs/operator-binding.cn.md)
and [physical configurations](docs/physical-configurations.cn.md).

## Development

Run `python -m pip install -e ".[tests]"` and `python -m pytest` (CUDA checks
run when the CUDA extension and device are available).
See [the architecture](docs/architecture.md) for the placement rules and backend contract.
The `_core` extension owns the shared mathematics, proofs, numerical states and
execution plans. The optional `_cuda` companion supplies CUDA Runtime operations
and must match the private C++ Runtime ABI as well as the build toolchain.
Native evolution and measurement preserve sparse entries and local tensor
actions where the model supplies that structure. See [native performance and
accuracy](docs/performance.md) for measured CPU and CUDA timings, including
first-use costs for stiff sparse density flows.
Hilbera is distributed under the [MIT License](LICENSE).
