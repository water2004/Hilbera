# Architecture

Hilbera implements finite-dimensional quantum mechanics. A model supplies
the spaces, Hamiltonian terms, collapse decomposition, and instruments. The
caller supplies time intervals and decides what to do with a measurement
result. A new experiment should compose these parts using ordinary Python.

## Public mathematical boundary

The public mathematical interface is collected in `hilbera.__all__`. Spaces
carry physical identity. Dirac expressions carry their local domains and
codomains. A state or explicit calculation space supplies the complete
system for local actions. Primitive spaces are declared with
`HilbertSpace(*kets)`, ordered composites with `&` and `|`, and
alternative coordinates with `Basis(*vectors)`. Both composite types
expose `left` and `right` child spaces. A direct sum supplies its canonical
injections through `inclusion(0)` and `inclusion(1)`.

Numerical imports use `ket(entries, space=H)`,
`operator(entries, source=H, target=K)`, and
`operator_map(entries, source=H, target=K)`. Omitting the target uses the
source. An explicit `OperatorSpace` can select a full or block-restricted
domain and codomain for the last operation. The resulting mathematical
objects expose their endpoints. Expression nodes, positivity proofs and
ordered generator node lists are private.

`matrix(value)` exports a two-dimensional host NumPy array.
Hilbert-space values accept basis and instantaneous time options. Finite
operator maps accept operator-coordinate layouts and carry their own
evolution intervals. Inapplicable options raise an error. Scalar
inspection uses `scalar_value`, and operator-coordinate vectors use
`OperatorSpace.encode/decode`.

`coherent(H) + dissipator(L)` constructs a `Dynamics` generator.
Its `hamiltonian` and ordered `channels` expose mathematical operators.
`evolve` computes an ensemble endpoint. `sample_evolution` computes
one sampled endpoint, retaining the input's ket or density representation.
`evolution_map` produces a linear action that retains branch weights.
All three accept absolute start times, breakpoints and solver tolerances.

`on(value, space, target=..., axes=...)` fixes a mathematical scope and
occurrence. Its public dispatch covers ordinary operators, bras and
operator maps, while Hilbert placement remains in the algebra layer.
`E @ X` and `apply(E, X, **settings)` share one numerical implementation.
`solve(E, B)` solves the linear equation in operator coordinates.
Map execution prepares automatically.

General map results are ordinary operators. A full identity map can return its
input unchanged when no environment override is requested, preserving a density
input's designation. `density(X)` designates a
density candidate and retains its trace. State computations validate
normalization and positivity at use. `partial_trace` contracts arbitrary
square operators linearly and retains their weights. The returned
representation is a density for ket or density inputs, and an ordinary
operator for an ordinary operator input.

Built-in numerical environments are selected by `"native"`, `"cuda"`
and `"qutip"`. An advanced custom solver extension uses
`Backend` from `hilbera.backends`. The user reference and complete
review decisions are documented in [public API](public-api.cn.md) and
[API review](public-api-audit.cn.md).

## Modules and Dependencies

| Module | Owns | Depends on inside Hilbera |
| --- | --- | --- |
| `algebra/expression.py` | Typed symbolic nodes, scalar programs, exact scalar modes | Space types for annotation only |
| `algebra/linear.py` | Kets, bras, maps, scalar expressions and algebra | Expressions and contextual placement for mismatched endpoints |
| `algebra/spaces.py` | Primitive spaces, composites, bases, tensor traversal and explicit space maps | Linear maps |
| `algebra/occurrences.py`, `algebra/placement.py` | Occurrences in ordered space trees, common spectators, endpoint constraints and structural binding | Spaces and expressions |
| `numerics/tensor_support.py` | Active axes and independent Hamiltonian contributions, preserving each collapse amplitude | Concrete, bound operators |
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

A primitive basis belongs to one Hilbert space. A composite records the ordered
sum or tensor tree of those identities. A position is a path in that tree. The
same primitive may occupy several positions. Only spaces and vectors have
public `&` and `|` operations. Linear maps carry their domain and codomain,
including maps imported from sparse coordinates or resident arrays.

For a map $A:H_s\to H_t$ on declared endpoints $K_s,K_t$, binding selects
an ordered occurrence of each local endpoint and a common spectator space $R$.
The selected coordinates define isometries $J_s:H_s\otimes R\to K_s$ and
$J_t:H_t\otimes R\to K_t$. The resulting map is

$$
\widetilde A=J_t(A\otimes I_R)J_s^\dagger
$$

An occurrence has one path per local tensor factor. A sum selects a sector,
and a tensor node partitions the ordered factors between its children. An
untouched tensor subtree contributes all its coordinates to the spectator.
Source and target keep the same ordered spectator identities. Changed runs of
local factors lie in the same gaps between spectators. Their lengths may
differ. An explicit permutation or inclusion specifies a different wiring.
In a common ambient space, an endomorphism uses the same site twice. A
rectangular map can cross a sum boundary. Distinct paths count separately
even for a zero matrix or equal output spaces.

For example, a dipole $D:E\to G$ sends a ket on $E$ to $G$. In $E\oplus G$
it fills the off-diagonal block, and on $E\otimes R$ it can produce
$G\otimes R$. Exact input endpoints give the ordinary map when acting on a
state. `on(D, source, target=output)` fixes both ends. Pure tensor replacement
preserves the input grouping when replacing a subtree or replacing the same
number of ordered factors. A destructive bra removes its selected factors.
The adjoint of that bound map reinserts them in the same positions. For a
repeated tensor factor, `on(op, pair, axes=(0,))` specifies the input
occurrence. For repeated sectors use their inclusions, e.g.
`joint.inclusion(0) @ op @ dag(joint.inclusion(0))`.

Addition on matching endpoints and composition on a shared endpoint produce
concrete maps. A combination of different local actions can instead carry
open endpoints. A state, `on`, or the input passed to an evaluation supplies
the enclosing system. Every summand must share the final endpoints. Products
act from right to left, passing the output of one action to the next.
Declared outer endpoints also constrain which intermediate is possible.
A locally composable sequence may use its own known intermediate. If an
enclosing intermediate requires a new declaration, bind the adjacent
stages explicitly. Each bound operand retains its own endpoints on subsequent
extensions. In a direct sum, lifting a local zeroth power gives a sector
projector. Taking the zeroth power of the lifted map gives the full identity.

`matrix(expr, space=...)` uses the scope for that evaluation. `on` returns
a map with concrete endpoints. A density operand also supplies its declared
space for inspection, including the middle of `K @ rho @ dag(K)`. A scope
on one operand can supply the enclosing space only when all operands fit.
Memoization reuses the binding of a shared node at the same endpoints. Lowering keeps ordered tensor lifts, sum blocks, or the required
structural inclusions. Recovery of numerical support consumes the resulting
concrete maps.

The implementation review and independent reference cases are recorded in
the [space binding study](operator-binding.cn.md).

## Linear Density Maps

An `OperatorMap` retains the mathematics of a Kraus group or instrument outcome,
an evolution interval with its model and selected collapse channels,
identity, a composition, a sum or difference, a scalar multiple, or explicit coordinates.
Binding checks the source and target spaces and chooses layouts. It passes
the resulting target of one map to the next, so a destructive measurement
can remove a tensor factor without normalizing the surviving operator.
Arithmetic branches must agree on the Hilbert endpoints. Composition may
embed a blocked output into a wider input layout and arithmetic can use a
shared wider output layout. No implicit narrowing drops coordinates. A
difference of maps need not be positive. A no-jump selection keeps loss
and omits only the selected recycling terms. A declaration's zero-based slot
in the ordered collapse list identifies the physical channel. An operator
selector must match one slot by amplitude identity and occurrence after
binding. Use slots for duplicate declarations, e.g. `no_jump=(1,)` for the
second occurrence of a reused amplitude. Explicit placement and storage
transfer preserve the identifying information. Freezing a genuinely
time-dependent amplitude produces another amplitude. Jointly serializing a
symbolic model and its selectors preserves their relationship.

The Hilbert endpoints, numerical layouts, and executable preparations are
separate. `source`, `target`, `source_layout`, and `target_layout` do not
lower operators or construct solvers. An `OperatorSpace` may specify an
ordered direct-sum partition; its numeric indices are generated only when
needed. `on(mapping, space)` fixes its mathematical domain. An
`OperatorSpace` can be passed as that context. For a map with known local
endpoints, `on(mapping, joint, axes=(0, 2))`
fixes its input occurrence. For equal input and output tensor ranks, selected
nonadjacent axes receive the ordered output factors. For an arity change,
group the local input into a subtree or qualify the original Kraus maps with
their output space. Kraus maps,
instruments, and ordinary operator application use the same rectangular
Hilbert-space action as dynamics. Evolution maps use the backend's linear
density flow. A blocked layout is checked on the entire selected operator
space, including cancellations between Kraus terms. Local Kraus actions
group spectator indices without expanding identity factors, even when a
measurement removes a factor.

`matrix(mapping)` explicitly constructs the coordinate matrix.
`solve(mapping, rhs)` uses the right-hand side to infer the source when the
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
For a full local map $F$, the compressed input is $J_s^\dagger X J_s$.
Apply $F$ to each block indexed by a pair of spectator coordinates. The
result $Y$ enters the selected output as $J_tYJ_t^\dagger$. This applies also to
imported coordinate maps without a Kraus decomposition. A reduced block layout
defines the action only on its retained coordinates. Binding a local
Hamiltonian and then evolving the entire sum includes free evolution of the
other sectors. Extending an already bound local density map to one sector
projects the input onto that sector.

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

Host linear algebra selects Intel oneMKL on Windows or Linux Intel x86-64
and OpenBLAS otherwise, once before numerical execution. Eigen's BLAS
calls and LAPACK's general eigensolver use that same provider. The sparse
and structured kernels are unchanged. `configure(cpu_threads=...)` is a
process-level policy, independent of models, precision, and runtime caches.
The library's initial choice is capped by available CPU affinity. A shared
lock excludes limit changes during an active call. Intel oneMKL applies the
limit only to the calling thread for each Hilbera kernel and restores the
previous setting. The private Windows OpenBLAS pool starts on its first
parallel call; system OpenBLAS builds follow the shared library's policy.

Small CPU projections onto a tall basis and the corresponding single-vector
updates stream the basis on the caller when its stored matrix fits the L2
cache size reported by Eigen and the BLAS limit exceeds one. Square basis
changes and multiple right-hand sides retain BLAS dispatch. Indexed CPU CSR
streams four RHS columns per coefficient load, with a single-column tail and
a separate contiguous-row dot kernel. Each output is accumulated in row
order on the caller. These operations add no worker pool or thread setting.

Ordinary calls bind and prepare automatically. Each runtime has a bounded
model cache keyed by symbolic generator, space and adapter; density flows
are cached separately by layout and selected collapse indices within that
preparation. Switching defaults does not clear these caches. Lowered
coordinates, native endpoints and explicit matrix or LU caches have their
own size limits. A prepared generator supplies `coherent` for ket endpoints,
`once` for sampled endpoints, and `operator_flow(layout, silent)` for linear
density propagation. A custom `Backend` factory from `hilbera.backends`
takes the resolved dynamics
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

Operator lowering separates tensor placement from the execution of the local
action. Compact factors may fuse to a dense matrix or CSR when their batch
can amortize preparation. Structured products, adjoints, direct sums and
noncontiguous lifts pack row slabs or transpose a whole batch at a time.
Kraus and Lindblad sandwiches preserve the full set of spectator coherences. It does not download device arrays to discover sparsity. The
native scalar program retains one register per used expression; CPU callback
instructions are replaced upstream of the Runtime. The CUDA adapter rejects
opaque Python coefficients. In a collapse group, $L(t)$ is summed before
applying $L(t)^\dagger$, so intra-channel cross terms are retained.

### Native solver selection

Let $d$ be the Hilbert dimension, $n$ the number of retained operator coordinates
and $b$ the number of input columns. The amplitudes obey $\dot\psi=-iH\psi$
or $\dot{\tilde\psi}=G\tilde\psi$, with
$G=-iH-\tfrac12\sum_k L_k^\dagger L_k$. The linear density action is
$G\rho+\rho G^\dagger+\sum_{k\notin S}L_k\rho L_k^\dagger$.
The selected silent channels $S$ still contribute to $G$.

**Structure and representation.** The adapter resolves tensor support,
Hermiticity, constant or finite Fourier modes, and the declared layout.
A product waiting drift requires a proof about the full sum of losses.
Its local propagators act on every amplitude of the joint ket, or on both axes of the complete mixed state. Spectator
pairs form separate columns for density evolution. An invariant block proof
sums all contributions to each retained input coordinate at each frequency
and checks outgoing coefficients. The closed-unitary shortcut checks input
occupancy only after establishing closure on the entire declared sector.

Hilbert-space actions preserve diagonal, sparse, direct-sum and local tensor
structure. Where both CSR and dense storage are possible, preparation compares
actual nonzeros, forward/adjoint copies, row pointers and complex scalar
width. A 4 KiB tiny-array preference covers the minimum useful allocation.
For density evolution, applying a full collapse mode as $L\rho L^\dagger$
takes order $2d\,\mathrm{nnz}(L)$ operations. Its Kronecker term may contain
$\mathrm{nnz}(L)^2$ products. A full-layout preflight compares this work
with the factored right-hand side before expanding. Assembly merges
coordinates before charging retained entries. Host estimates for symbolic
tables, frequency-pair work and device CSR payload have independent roles.
A declined sparse preparation leaves the original action and layout checks
available.

| Object and request | Execution and selection | Numerical acceptance |
| --- | --- | --- |
| Diagonal drift or diagonal Fourier density modes | Integrate the diagonal entries and multiply each row by its exponential. A constant no-recycling density uses the two-sided amplitude action $U\rho U^\dagger$. | Diagonality is proved on the generator. Each nonzero Fourier mode uses its integrated phase over the requested absolute interval. |
| Constant dense exponential | Choose a polynomial degree and scaling that minimize matrix products including squarings. Evaluate polynomial blocks using precomputed powers. A repeated constant amplitude interval can amortize the matrix over subsequent calls. | The induced one-norm and storage precision determine scaling. A dominant common imaginary shift can be removed analytically before squaring. The radius limits the Taylor truncation defect in exact arithmetic. Roundoff and conditioning still affect forward error. |
| Constant linear action on one or more columns | Scaled Taylor and, for a known CSR numerical range, Chebyshev polynomials share each matrix action across columns. Restarted Arnoldi builds a basis per column. The measured first cycle can switch the remaining columns to a common polynomial. | Polynomial plans bound truncation in exact arithmetic. Arnoldi reorthogonalizes twice, scales its absolute budget by the initial column magnitude and checks a projected error estimate together with an upper bound on the transported defect when growth data are available. |
| Constant contractive density state or explicit endpoint | Skip a triangular generator with a proved Jordan coupling. Price the current direct action or materialization against preparation and spectral execution. Compare streaming CSR work with blocked dense products, including squarings for a full exponential. One expensive request can fund setup. Smaller requests can accumulate savings. Model-scoped caches retain the preparation across durations, including failed decompositions. | Check the inverse defect, generator residual, modal decay and phase roundoff. If the whole-space bound fails, batch the basis transforms within the workspace budget and test each RHS individually. A requested spectral matrix must pass the whole-space check. A rejected basis leaves the exponential action available. |
| Finite harmonics and genuine periodicity | Proved one-way transfer uses the off-diagonal block of an augmented exponential. Dense and CSR modes can use the same period-power algorithm. Price integration of two full one-period bases and powering against propagating the actual columns for all cycles. | Check the phase of each mode over the skipped cycles and compare coarse/fine powered endpoints on the input, including the tail. Retain absolute phase at jumps. Unproved or rejected timed shortcuts use adaptive Dormand–Prince with frequency and user step limits. |
| Explicit matrix or linear solve | With no recycling the full endpoint is $\overline U\otimes U$. For a recycling flow compare full dense exponentiation with batched factored or sparse actions. The sparse builder writes batches directly into the output. A solve factors the resulting matrix and reuses LU for further right-hand sides. | A common polynomial bounds the truncation defect in an induced norm across the entire sparse matrix in exact arithmetic. Independent column integrations only establish their own endpoint checks. State application continues to use the solver's whole-space or input-specific checks. |
| Stochastic waiting | Use the proven waiting generator's actual frequency band, including cancellation of collapse phases. Diagonal, independent-factor, invariant-block and constant sparse actions all use the same joint survival threshold. For diagonal drift, reduce bright population or loss directly in double precision. A declined sparse Krylov trial can localize the crossing within a Taylor step. Other crossings use safeguarded survival interpolation and bisection. | Use the norm squared of the joint ket or the trace of the unnormalized mixed state. Evaluate every original collapse channel at the absolute event time and sample from its weight. A prepared basis or period consumes no random draw. |

A scalar imaginary identity shift cancels from $G\rho+\rho G^\dagger$.
Full no-recycling densities can subtract this shift from a static Hamiltonian
before converting the Hilbert operator. FP32 diagonal density propagation
forms paired level differences before upload. If separated bands still merge
distinct energies in FP32, preparation can use a bounded coordinate
generator that forms the differences on the host. If both representations
reach their precision or resource limits, the ordinary FP32 Hilbert action
has the level resolution of its stored inputs. The original ket evolution
and jump operators retain their phases. A static FP32 coordinate generator can
subtract a common imaginary origin on each connected component of its exact
nonzero graph before upload. The final diagonal phase uses double-precision
frequencies, including for a full matrix request.

For a constant host-assembled CSR flow, duplicate coordinates are combined
before centering frequencies and converting coefficients to storage precision.
For each unordered off-diagonal pair, the absolute values of
$(A_{ij}+\overline{A_{ji}})/2$ and $(A_{ij}-\overline{A_{ji}})/2$
give separate Gershgorin radii for the Hermitian and skew-Hermitian parts.
An absent transpose entry contributes zero to the pair. The real and imaginary
bounds enclose the numerical range, and the largest real upper bound controls
transient growth. These estimates drive the Chebyshev ellipse, Arnoldi defect
transport and the work estimate for spectral preparation. With ordered rows
the search costs $O(\mathrm{nnz}\log(1+d_{\max}))$ with $O(n)$ temporary storage,
where $d_{\max}$ is the largest row occupancy. Noncanonical input additionally
uses an ordered CSR copy during preparation.

The exponential kernels, their cost estimates and the checked period algorithm
live in `cpp/propagation/`. Dynamics supplies the actual action, its proof of
contractivity where applicable, the interval and RHS dimensions. The adapter
can supply a CSR norm and count directly from host assembly. New constant
representations can use the same exponential action with an unknown norm.
Runtime implements scalar-type-specific primitives on its own storage.

For the generic action with a known induced one-norm bound $a$, write
$h=t/s$ and $x=|h|a$ for $s$ Taylor steps of degree $m$. The exact-arithmetic
relative defect per step is bounded by
$\|e^{-hA}T_m(hA)-I\|_1\le e^{2x}x^{m+1}/(m+1)!$.
The defects commute with $A$, so the accumulated relative defect is at
most $\exp(s\,\|e^{-hA}T_m(hA)-I\|_1)-1$. The planner minimizes $sm$
over candidate degrees under the tolerance and a precision-dependent
limit on $x$. A proved contraction also admits a smaller integral
remainder. Dense full exponentiation instead prices blocked polynomial
matrix products and squarings at degrees 2, 4, 8, 12 and 18, using a
precision-scaled backward-error target. Restarted Arnoldi compares candidate
basis sizes 12, 20, 32, 48 and 64, capped at the state dimension. Its
extended Hessenberg estimate guides trial steps. A logarithmic norm or
physical semigroup bound controls the effect of errors outside the projected
space. Difficult nonnormal matrices can require many restarts or a return
to the bounded polynomial. Derivations, cross-checks and measured limits are
in the [second-stage solver study](solver-study.cn.md).

Related analyses include [Al-Mohy and Higham on the exponential action](https://doi.org/10.1137/100788860)
and [Sidje on Krylov exponential propagation](https://doi.org/10.1145/285861.285868).

### Storage lifetimes

| Owner | Retention and workspace |
| --- | --- |
| Model and layout preparation | Each execution retains up to 32 prepared generators. Each prepared model retains eight layout/channel flows. Symbolic coefficients and native operators are reusable across intervals. Host coordinate and mode-pair budgets limit optional proof construction. |
| Native propagation | Integration stages, Arnoldi bases, polynomial terms and matrix batches are operation workspace. Speculative square exponentials have an 8 MiB working estimate that counts simultaneous matrices and element width. Explicit full requests separately own the output. Both sparse and factored recycling flows budget 256 MiB for dense exponential scratch on an explicit request. |
| Waiting and harmonic flows | Fixed endpoints are kept within their flow's entry and byte limits. A contracting amplitude basis is prepared on demand when another uncached duration can use it. Root-search probes and random event delays have temporary endpoints. Coarse/fine period matrices are keyed by phase, cycle budget and solver options. Every new input still gets the endpoint check. |
| Constant density flows | Each execution has separate 256 MiB payload budgets for spectral bases and explicitly generated constant endpoints. Keys identify the model, layout and silent channels across flow recreation without owning expired model operands. A closed-sector flow retains its last requested duration. A timed sparse flow can release its host coefficient dictionaries after uploading CSR. |
| Operator maps | Per execution, matrix payloads share up to 192 MiB and LU payload estimates up to 256 MiB. Bindings and plans follow the lifetime of the expression. A solve-only request retains its LU. A byte admission failure still returns the computed result. A materialization retains repeated subexpressions through their last use in that evaluation even when they exceed a persistent budget. Heterogeneous applications retain stage ordering and rounding. |
| Opaque Python coefficients | Cache mathematical binding and compiled evaluation machinery. Evaluate mutable coefficients on each new operation. Exclude callback-dependent endpoints and derived LU factors from persistent and single-evaluation result reuse. |

Byte figures describe individual pools or workspace estimates. They exclude
Python object headers, model data held by live expressions, allocator reserves,
external references and the Runtime's linear-algebra workspace.
A Runtime may also impose method-specific capability limits. The FP64 general eigensolver currently accepts up to
2,048 coordinates on the CPU and on supported CUDA builds. Other precisions
and larger orders can use the constant-action kernels.

### Runtime and ABI

CPU uses LP64 BLAS/LAPACK and Eigen; CUDA supplies cuBLAS,
cuSPARSE, cuSOLVER and native kernels through `cpp/runtime/`.
CMake watches and hashes the normalized contents of
`cpp/runtime/runtime.hpp`. Relocating that header does not change the hash.
The Windows optional `hilbera-cuda` wheel still supplies only `_cuda` and
its DLL loader; `_core` owns the shared solver. Both extensions use
nanobind split mode and separately identify the private C++ Runtime ABI.
See [binary distribution](distribution.md#cuda-wheel) for distribution details.

Direct evolution and evolution maps split at caller-supplied absolute
breakpoints. Direct state evolution checks its endpoint on every segment.
A finite map composes the same ordered continuous segments while retaining
the trace of conditional operators. Its trace/norm and Hermiticity correction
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

Independent repetitions can run in separate spawned processes. Each process
retains its own prepared model, numerical scratch and BLAS limit. When the
number of workers uses the CPU budget, configure one BLAS thread per process.
Assign the random stream by repetition ID and pass the same `rng=` through
all stochastic operations in that repetition. A worker can then take another
ID without changing the draws assigned to either history. The per-preparation
density-flow cache synchronizes its LRU bookkeeping and evaluates a miss
outside the cache lock, so callbacks can reenter. Concurrent misses may each
prepare an equivalent flow.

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
