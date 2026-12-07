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
| `numerics/states.py`, `subsystems.py` | State validation, expectations, density diagnostics and partial trace | Algebra and coordinates |
| `numerics/basis_order.py`, `operator_space.py` | Basis permutations; full and blocked density coordinates and grouping | Spaces and execution |
| `maps.py` | Operator-map expressions, layout binding, application and solve interfaces | Algebra, instruments and numerical map execution |
| `numerics/map_execution.py` | Stage environments, streamable actions, explicit endpoint matrices and factorizations | Bound map terms, prepared density flows and Kraus actions |
| `dynamics/model.py` | Coherent terms and individual Lindblad terms | Algebra |
| `dynamics/backend.py`, `preparation.py` | Backend contract, binding, channel selection and reuse of prepared generators and flows | Dynamics model, layouts and built-in adapter factories |
| `backends/` | Native solver preparation, structure-based representations and the QuTiP adapter | Backend contract, bound model and numerical analysis |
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

`operator_action.cpp` applies dense or sparse matrices and structural
products, direct sums, adjoints and tensor placements to columns. It can use
CSR from symbolic coordinates, or retain independent action nodes when
materialization would exceed the sparse budget. It never downloads a
device array to look for zeros. The coordinate visitor caches bounded local
subexpressions and does not retain each prefix of a large operator sum.
`generator.cpp` consumes these actions and the ordered scalar-weighted
collapse groups. It implements Lindblad and conditional dynamics, including
survival and channel sampling. In a group, $L(t)$ acts before $L(t)^\dagger$;
terms inside one channel are never passed as independent dissipators.
Jump localization brackets the survival threshold and bisects whenever
interpolation stalls; reaching an iteration count does not establish a jump.
Constant dense Hilbert-space trajectories can reuse an exponential based on
its working storage, independently of the operator-lowering threshold.
`density_ops.cpp`, `runtime_ops.cpp` and `measurement.cpp` hold shared density
products, numeric validation and Kraus mathematics. `bindings.cpp` only
binds the native interface, including the named scalar instructions.
For a mixed input, validate a measured density at the conditional scale
before trusting it, since normalization of a rare branch can amplify
roundoff. A coarse result computed as a Gram matrix from a ket does not
need this positivity check.

`integration.hpp` implements adaptive Dormand–Prince steps for general time
dependence. `exponential.cpp` and `sparse_exponential.cpp` implement matrix
and matrix-exponential actions; `linear_flow.cpp` uses them for dense,
blocked, and finite-harmonic propagation. Structurally constant sparse ket
drift uses a scaled Taylor action when its norm and a contraction-based
remainder bound give a tractable step count. A trajectory searches for a
survival crossing within the enclosing polynomial step, with a tighter
error budget for the event time. A bounded FP64 no-jump model with exactly
disconnected drift blocks can also use block exponentials for constant
generators. Each constant block can reuse an eigenbasis across different
jump-time probes. A bound using the inverse defect, eigenvector residuals,
mode lifetimes, and phase roundoff controls when to use the spectral action;
the general block exponential remains valid for defective or poorly
conditioned blocks. This happens before a stiff constant trajectory can take
the restarted Arnoldi path. Channel selection still uses the original collapse
operators and the norm of the joint state. Constant FP64 drift also admits
a tensor product of local exponentials when `tensor_drift.py` proves that
its sum of Hamiltonian and loss terms acts on disjoint axes. The proof uses
only local coordinates: cross terms inside one collapse group must either
be included or have disjoint output support, and summed diagonal selectors
must have exactly uniform coverage. No nonzero term is dropped by tolerance.
All local exponentials act on the joint ket before the same survival test
and channel selection; this is not independent sampling on reduced states.
General constant sparse density
propagation uses restarted Arnoldi with the [EXPOKIT local error estimator](https://doi.org/10.1145/285861.285868),
without assuming diagonalizability. Known finite modes can also enable
diagonal action, bounded dense propagators, feed-forward blocks and periodic
reuse. Sparse density modes are accumulated per retained input coordinate,
including cancellations before the storage limit and invariance check.
When a dense endpoint is requested, disjoint harmonic source and sink
closures under the constant mode can use the same augmented-block
exponential as small dense flows. The extra matrices are bounded relative
to the requested endpoint, and phases use the absolute start time.
Arbitrary time dependence still uses matrix-free commutator and Kraus
products. For a blocked layout, nonzero off-block coupling is not treated as
zero to make the optimization applicable. A closed Hamiltonian sector can
be propagated alone only if the entire layout has been checked and all
other sectors have exactly zero input weight.
QuTiP supports full layouts only.

CPU storage, scalar execution and sampling live in `cpu_runtime.cpp`, with
factorizations, CSR products, and eigenbasis preparation in `cpu_linalg.cpp`
and `cpu_eigenbasis.cpp`. CUDA resources and kernel implementations are
separated from runtime dispatch (`cuda_resources.cuh`, `cuda_kernels.cuh`,
and `cuda_runtime.cu`). CPU builds require LP64 OpenBLAS with LAPACK enabled.
Eigen uses its BLAS for matrix products; general CPU eigensolves use its
LAPACK directly. CUDA uses cuBLAS, cuSPARSE, cuSOLVER and native kernels.
On Windows the optional `hilbera-cuda` wheel supplies only `_cuda` and its
DLL loader. The loader runs only when CUDA is selected; `_core` still owns
the shared algorithms. Both extensions use nanobind split mode and identify
their private C++ Runtime ABI separately from the Python Stable ABI. See
[binary distribution](distribution.md#cuda-wheel) for toolkit, driver, and
packaging requirements.

Both runtimes share the trajectory and
integration algorithms and execute the same scalar programs. CPU can call an
opaque Python coefficient; CUDA rejects it without transferring the model.

A stiff, constant FP64 sparse density generator can additionally prepare an
eigenbasis, up to 2,048 active coordinates, with LAPACK on CPU or cuSOLVER
with CUDA 13.2+.
The shortcut checks the eigenvector and inverse residuals against the original
operator. For a few input columns it checks the actual reconstruction and
weights each mode's trace-norm residual by its amplitude and decay. A poorly
conditioned or insufficiently accurate candidate uses the Arnoldi action on
the same device. Two recent factorizations
are retained independently of the input state and elapsed time. They are
built when an eligible propagation first needs them. The FP32 path uses
the sparse flow directly.

On independent tensor factors the deterministic propagators commute at all
times, so they can act consecutively on the joint state. Common spectator
indices are batched as columns, including all pairs of spectator indices
for density evolution. No reduced-state factorization is used. Sampled
evolution keeps one joint trajectory and the declared channel order.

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
