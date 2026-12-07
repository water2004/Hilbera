# Architecture

Hilbera implements finite-dimensional quantum mechanics. A model supplies
the spaces, Hamiltonian terms, collapse decomposition, and instruments. The
caller supplies time intervals and decides what to do with a measurement
result. A new experiment should compose these parts using ordinary Python.

## Modules and Dependencies

| Module | Owns | Depends on inside Hilbera |
| --- | --- | --- |
| `algebra/expression.py` | Typed symbolic nodes, scalar programs, exact scalar modes | Space types for annotation only |
| `algebra/linear.py` | Kets, bras, maps, scalar expressions and algebra | Expressions and contextual placement for mismatched endpoints |
| `algebra/spaces.py` | Primitive spaces, composites, bases, tensor traversal and explicit space maps | Linear maps |
| `algebra/placement.py` | Space placement, active support and disjoint tensor components | Spaces and expressions |
| `algebra/states.py` | Density designation and structural positivity | Linear maps |
| `numerics/execution.py` | Default settings, input-based environment selection, migration and continuing random streams | Built-in adapter names and lazy native runtime factories |
| `numerics/coordinates.py`, `lowering.py` | Coordinate import/export, typed expression evaluation and storage ownership | Algebra and execution |
| `numerics/operator_action.py`, `sparse_coordinates.py` | Shared lowering to Hilbert-space actions and bounded symbolic sparse coordinates | Bound expressions, basis order and execution |
| `numerics/fourier.py` | Separate scalar coefficients from constant terms; retain exact frequencies | Algebra |
| `numerics/lindblad_structure.py`, `tensor_drift.py` | Analyze Fourier drift, Hamiltonian Hermiticity, layout leakage and exact tensor support | Placed operators and bounded coordinates |
| `numerics/states.py`, `subsystems.py` | State validation, expectations, density diagnostics and partial trace | Algebra and coordinates |
| `numerics/basis_order.py`, `operator_space.py` | Basis permutations; full and blocked density coordinates and grouping | Spaces and execution |
| `maps.py` | Operator-map expressions, layout binding, application and solve interfaces | Algebra, instruments and numerical map execution |
| `numerics/map_execution.py` | Stage environments, streamable actions, explicit endpoint matrices and factorizations | Bound map terms, prepared density flows and Kraus actions |
| `dynamics/model.py` | Coherent terms and individual Lindblad terms | Algebra |
| `dynamics/backend.py`, `preparation.py` | Backend contract, binding, channel selection and reuse of prepared generators and flows | Dynamics model, layouts and built-in adapter factories |
| `backends/native.py`, `native_generator.py` | Implement the native adapter contract, assemble scalar programs and prepare numerical actions | Bound model and common numerical structure |
| `backends/structured_density.py` | Choose, prepare and reuse native density flows | Common layout analysis and the native propagation API |
| `backends/qutip.py` | Optional deterministic and sampled adapter | Backend contract and QuTiP |
| `cpp/` | Runtime array operations, CPU/CUDA storage, native integration, propagation and sampling | nanobind, Eigen, OpenBLAS/LAPACK and optional CUDA libraries |
| `dynamics/evolution.py` | Public evolution, time boundaries and normalized state checks | Preparation, maps and numerical states |
| `measurement/instrument.py` | Typed groups of Kraus operators and optional refinement | Algebra |
| `measurement/channels.py`, `operations.py` | Kraus preparation and layout checks; probabilities, conditional states and sampling | Instrument, shared operator actions and numerical states |

There is no runtime dependency from algebra to numerical code. Measurement
does not import evolution. The root `__init__.py` collects the public names;
internal imports target the defining module. Extensions load when an execution
is selected. Pure mathematical definitions need no numerical package. NumPy
is optional for explicit array input and output; QuTiP is an optional solver
adapter. The scalar program format, array handles and solver objects are private.

## Space Context

An expression carries concrete endpoints, or records an unresolved
square expression with the original endpoints of its terms. Combining terms
does not invent a new composite space or commit to a smaller inferred one.
Binding uses the input state or operator, an explicit space, or a unique
existing enclosing space. Tensor axes are matched by identity and in local
order. Tensor extension adds spectator identities. Direct-sum extension
uses the canonical inclusions to zero-fill all blocks outside the selected
sectors, with the source and target allowed to be different sectors.

Exact compositions between typed endpoints keep their original meaning.
A rectangular map with an exact input tensor subtree can replace that
subtree; a bra can remove it. If the context is a square generator term,
both endpoints must belong to an allowed square placement in that space.
States are never embedded implicitly. Missing or ambiguous placements fail,
including repeated axes or sectors. Binding neither permutes the declared
factors nor distributes tensor products over direct sums. A resolved tensor
lift retains the local term and its ordered ambient axes. Direct-sum
extensions retain explicit inclusion maps. Active support analysis combines
proven tensor supports through addition and composition without inspecting
matrix entries. The same analysis handles a sum inside one Hamiltonian term
or the same sum written as separate coherent contributions. A sum inside a
collapse term stays one channel. Partial trace shares tensor traversal with
placement, and does not descend into a direct-sum leaf.

## Linear Density Maps

An `OperatorMap` is an expression: a Kraus group or instrument outcome,
an evolution interval with its model and selected collapse channels,
identity, a composition, a sum or difference, or explicit coordinates.
Binding checks the source and target spaces and chooses layouts. It passes
the resulting target of one map to the next, so a destructive measurement
can remove a tensor factor without normalizing the surviving operator.
Arithmetic branches must agree on the Hilbert endpoints. Composition may
embed a blocked output into a wider input layout and arithmetic can use a
shared wider output layout. No implicit narrowing drops coordinates. A
difference of maps need not be positive. A no-jump selection keeps loss
and omits only the selected recycling terms.

The Hilbert endpoints, numerical layouts, and executable preparations are
separate. `source`, `target`, `source_layout`, and `target_layout` do not
lower operators or construct solvers. An `OperatorSpace` may specify an
ordered direct-sum partition; its numeric indices are generated only when
needed. `map.on(space=..., layout=...)` binds the source without preparing
numerics. Kraus maps,
instruments, and ordinary operator application use the same rectangular
Hilbert-space action as dynamics. Evolution maps use the backend's linear
density flow. A blocked layout is checked on the entire selected operator
space, including cancellations between Kraus terms. Local Kraus actions
group spectator indices without expanding identity factors, even when a
measurement removes a factor.

`map.matrix()` explicitly constructs the coordinate matrix.
`map.solve(rhs)` uses the right-hand side to infer the source when the
endpoint relation permits it. For ambiguous relations, such as an
unbound destructive operation, the caller supplies the source. Explicit
materialization and solves can reuse combined endpoint matrices and LU
factorizations on the selected device. Heterogeneous stages keep their own
settings. A composition forwards packed coordinates to each stage without
building its matrix. Addition and subtraction apply both branches to the
same input and resolve a common destination; explicit settings on
`apply`, `matrix`, or `solve` resolve conflicts and supplement stage settings
where they are not pinned. Explicit matrices of heterogeneous maps apply
the stages to batches of basis operators and are not substituted for
ordinary application. Their error includes any intermediate FP32 rounding.
A full local map can act on joint operator blocks indexed
by spectator pairs, preserving their coherences; a reduced block layout
does not define an action on discarded coordinates.

The symbolic time `t` is absolute and in microseconds. Solvers carry the
interval length separately from the absolute start, so rounding the end
time does not change a constant propagator. Time-dependent intervals must
have a representable interior time. Scalar arithmetic and elementary
functions share one register program. `harmonic(omega)`
lowers to `exp(1j * omega * t)`. Fourier analysis recognizes declared affine
phases, then combines modes through supported algebra, including direct sums
and integer operator powers. It never samples a Python callback to infer a
spectrum. At a boundary, `at_time` fixes scalars while retaining the operator
expression. A change of coordinates in a physical model must transform the
state, Hamiltonian and collapse terms consistently.

## Numerical Boundary

`configure` changes only explicitly supplied defaults. Each operation
resolves backend, CUDA ordinal, and precision from explicit settings, then
unique resident input settings, then defaults. A device ordinal without a
named backend selects CUDA for both configuration and per-call settings.
Conflicts require the relevant explicit setting; unsupported
backend/precision combinations fail. Symbolic models
are unchanged by selection. Numerical leaves retain their owner and dtype.

An explicit target authorizes migration when needed. Compatible CPU
storage is reused, including FP64 host coordinates shared with the QuTiP
adapter. A same-device CUDA cast orders the two runtime streams with events
and converts the array on the device. CPU/CUDA transfers and transfers
between distinct CUDA devices use native host staging where necessary.
`transfer` can select a target explicitly; `matrix` requests host export.
Moving data does not normalize it or change its Hilbert space. A precision
change revalidates normalized states when they are used as states, with a
tolerance that accounts for earlier FP32 roundoff. Absolute time, scalar
registers, and probability control use double precision.

Each available backend/device/precision tuple retains its runtime and
continuing random stream. A seed resets only the selected stream; binding,
preparation, and migration do not draw random numbers. An explicit
`rng.random()` overrides the runtime stream for that operation.

`configure(cpu_threads=...)` sets a limit on Hilbera's linked OpenBLAS
instance. It is not part of the execution cache key and is not stored on
models or runtimes. Initialization keeps OpenBLAS's environment and default
choice, capped by the process affinity where available; the library then
selects the workers for each call. A shared lock allows concurrent BLAS calls
but excludes thread-limit changes during a call. Sparse actions and tiny
products do not take that lock. Other BLAS instances are not configured by
Hilbera; a source build that shares a system BLAS with another extension
necessarily shares its setting. On Windows the wheel's private OpenBLAS
defers worker creation until the first parallel BLAS call, so an initial
`configure(cpu_threads=...)` also controls pool allocation. The loader
does not change the process environment.

Ordinary calls bind and prepare automatically. Each runtime has a bounded
model cache keyed by symbolic generator, space and adapter; density flows
are cached separately by layout and selected collapse indices within that
preparation. Switching defaults does not clear these caches. Lowered
coordinates, native endpoints and explicit matrix or LU caches have their
own size limits. A prepared generator supplies `coherent` for ket endpoints,
`once` for sampled endpoints, and `operator_flow(layout, silent)` for linear
density propagation. A custom `Backend` factory takes the bound dynamics
and the selected `execution=`. The density action is shared by evolution and maps.
`silent` contains indices in the original collapse list: it removes
recycling only. Endpoint caches are separate from preparation; they include
absolute phase and solver options where necessary. Opaque callbacks can
change their result at the same time, so cache only their preparation,
never the endpoint or a factorization derived from it. A constant generator
and an exactly separated feed-forward block can cache by duration alone.
An explicit coordinate evaluation reuses shared submaps for the lifetime of
that calculation, including matrices too large for the persistent cache.
Explicitly computed constant endpoints are also reusable by later state
applications, with a byte-limited cache; application alone does not populate it.

### Native execution

CPU and CUDA run the same algorithms in `_core`; the selected Runtime supplies
storage, scalar evaluation, linear algebra, reductions and random draws.
The dependency proceeds from the adapter through prepared actions and quantum
dynamics to generic propagation and the Runtime, never from the Runtime
back to a solver.

| Native module | Role |
| --- | --- |
| `cpp/bindings/` | Bind the native objects and compare the CPU/CUDA Runtime ABI |
| `cpp/runtime/` | Storage, CPU/CUDA kernels and libraries, scalar bytecode execution, random draws |
| `cpp/operators/` | Structured Hilbert-space actions, density products, numerical state checks and Kraus outcomes |
| `cpp/dynamics/scalar_program.cpp`, `lindblad.cpp` | Prune unused registers, resolve CPU callbacks, check and evaluate the Hamiltonian and ordered collapse groups |
| `cpp/dynamics/evolution.cpp`, `trajectory.cpp` | Select propagation for coherent and density endpoints; use one survival threshold and sample the original collapse channels |
| `cpp/dynamics/no_jump.cpp` | Prepare disconnected and tensor-local drifts, compose their actions on the joint state and locate threshold crossings |
| `cpp/propagation/` | Adaptive Dormand–Prince integration, dense and sparse exponential actions, spectrum checks, harmonic feed-forward and period powers |

Operator lowering preserves CSR, direct sums, products, adjoints and tensor
placement. It does not download device arrays to discover sparsity. The
native scalar program retains one register per used expression; CPU callback
instructions are replaced upstream of the Runtime. The CUDA adapter rejects
opaque Python coefficients. In a collapse group, $L(t)$ is summed before
applying $L(t)^\dagger$, so intra-channel cross terms are retained.

### Selection and fallback

**Deterministic endpoints.** The adapter first uses independent factors or
common spectator axes where the placed generator proves this is legal.
Each density spectator pair is kept as a column, including coherences.
For bounded full or invariant blocked layouts the common analysis accumulates
each retained input column before checking off-layout leakage. A closed
unitary block is used on its own only after the whole layout is checked and
all other coordinates of the actual input have zero weight.

- A diagonal Fourier generator integrates its coefficients exactly. Other
  small finite-mode generators use a dense harmonic flow. A proved
  one-way feed uses an augmented-block exponential, including at spectral
  coincidences. A general periodic dense flow can try checked period
  powers; otherwise the adaptive integrator limits its steps by the band.
- A constant sparse flow can use a residual-checked FP64 eigenbasis when
  the runtime supports it, the layout has at most 2,048 active coordinates,
  and the expected work is large enough. The spectral check accounts for
  the inverse defect, residuals, decay and
  phase roundoff. Rejected or unavailable spectra fall back to the
  restarted Arnoldi action, which does not require diagonalizability.
  Timed sparse flows use adaptive integration unless a requested endpoint
  has prepared a bounded exact feed with disjoint source and sink closures.
- With no usable finite structured plan, the same Lindblad evaluator
  applies the full or projected equation. The constant path tries diagonal
  action, a bounded exponential, a proved sparse amplitude action when
  applicable, and a matrix-action Taylor path for materialized groups.
  The adaptive path uses the same action on timed operators. A projected
  fallback checks the full declared layout, including when sparse
  preparation stopped at its storage budget. QuTiP supports full layouts.

**Trajectories.** Use exact diagonal waiting where available. Otherwise use
a proved block or tensor drift, a bounded constant exponential, a proved
constant sparse amplitude action, or adaptive waiting, in that order.
Sparse constant waiting uses scaled Taylor when the contraction error
budget permits it, and otherwise restarted Arnoldi. Exact-block and
periodic waiting reuse the harmonic action, matrix exponential, spectrum
and period-power routines in `propagation/`. A coarse/fine period check
must pass before skipping whole periods above the survival threshold;
event probes do not evict accepted endpoints. Jump localization brackets
the crossing and bisects when interpolation stalls.

A proved product of local drifts acts on the full ket. Cross terms within
one collapse group must be included or have disjoint output support;
summed diagonal selectors must have exactly uniform coverage. Periodic
rebasing changes only the waiting clock and is checked against the original
phases. Collapse operators are still evaluated at the original absolute
event time. Neither factorization nor periodic reuse changes the channel
list or consumes additional random draws.

**Limits.** Mathematical conditions such as disjoint support, phase
agreement and invariant layouts are independent of storage choices.
The 96-dimensional dense Hilbert-action preference is distinct from the
96-coordinate dense density-plan preference. Structured density assembly
retains the existing 256-level and 350,000-entry preparation bounds.
Timed group materialization and the simplest dense exponential each have
their own 64-coordinate cutoff; larger already-dense no-recycling
amplitude problems can use a separate 8 MiB working estimate. No-jump
block preparation checks both the dimension (192) and total mode entries
(512 Ki entries). For an unstructured dense periodic flow, the period
shortcut is tried at up to 32 coordinates and at least four full periods;
phase and endpoint error still decide acceptance. The waiting-preparation
threshold of 24 radians and the spectral-work cutoff
`duration * generator_norm >= 128` are heuristics. The choice between dense
and CSR density plans uses fixed dimensions and entry budgets, so two
representations with equivalent structure need not select the same
acceleration. No implicit dense expansion is added to overcome those
limits.

### Cache ownership

| Owner | Lifetime and key |
| --- | --- |
| `dynamics/preparation.py` | Bounded generator cache per runtime, by model, space and adapter; flows by layout and silent-channel indices within each generator |
| Lowering and generator evaluation | Bounded reusable coordinates/actions in the lowerer; group matrices and registers in the prepared Lindblad kernel; per-call integrator and application scratch. Opaque callbacks invalidate timed values at each operation |
| Native constant and harmonic flows | Duration-keyed endpoints within a prepared flow, including recycling or spectral-budget checks where applicable. Feed matrices store the phase-free action; the absolute phase is applied at use |
| Native periodic waiting | Up to four recent period preparations per waiting flow, keyed by phase/start, cycle budget and solver options |
| Structure-based density execution | Separate bounded caches for explicitly requested feed plans, dense constant endpoints (256 MiB estimate), closed-sector endpoints and two recent sparse spectral bases. Applying a state does not construct a dense superoperator as a cache side effect |
| `numerics/map_execution.py` | Explicit operator-map matrices and LU factors have their own size and entry limits. Numerical stage settings are part of the key; callback-derived endpoints and factors are not retained |

The spectral and dense density caches span runtimes, so alternating many
models can evict useful entries. Native duration/period caches and Python
operator-map solve caches own different objects; their limits are not a
single process memory budget.

### Runtime and ABI

CPU uses LP64 OpenBLAS with LAPACK and Eigen; CUDA supplies cuBLAS,
cuSPARSE, cuSOLVER and native kernels through `cpp/runtime/`.
CMake watches and hashes the normalized contents of
`cpp/runtime/runtime.hpp`. Relocating that header does not change the hash.
The Windows optional `hilbera-cuda` wheel still supplies only `_cuda` and
its DLL loader; `_core` owns the shared solver. Both extensions use
nanobind split mode and separately identify the private C++ Runtime ABI.
See [binary distribution](distribution.md#cuda-wheel) for distribution details.

The evolution layer splits at caller-supplied absolute breakpoints and checks
the returned state on every segment. Its trace/norm and Hermiticity correction
is limited to numerical drift. It does not hide arbitrary invalid states or
project an evolved density onto the positive cone. The state layer validates
an external density's positivity on first use and caches that check for the
immutable state. Results of known state maps skip repeated eigensolves;
`density_diagnostics` is the explicit way to inspect numerical positivity.

Sampling advances a continuing stream (C++ on CPU, device Philox on CUDA).
Preparation consumes no draws. Calls on the same runtime serialize access
to its resources; for reproducibility use a fixed order of stochastic
calls. The host receives sampled labels or scalar acceptance decisions,
not a downloaded state. A coarse Kraus outcome retains its mixed conditional
state. For a ket input, normalize the selected Kraus amplitudes before forming
their density. This avoids underflow in the raw density of a rare outcome.

When a trajectory is split at a breakpoint, the next numerical segment starts
from the sampled conditional state. Reinitializing the survival threshold at
that boundary uses the memorylessness of the exponential threshold; the
distribution is unchanged, although a seeded realization can differ with a
different partition or backend.

## Adding Features

Add a symbolic operation where its spaces and meaning can be checked. Add a
numerical implementation in lowering, native runtime operations or an adapter
as appropriate. Test common solver semantics against the native CPU and
optional CUDA/QuTiP backends; keep tests of adapter behavior separate. Counters, optical routing, detector
gates, data acquisition and repeated attempts remain in the caller's model
and experiment code, even when those models motivate a new general operation.
