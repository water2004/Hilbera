# Architecture

Hilbera implements finite-dimensional quantum mechanics. Models supply physical
spaces, linear maps, Hamiltonians, ordered collapse channels and instruments.
Callers choose intervals and interpret measurement results. Numerical arrays
are coordinates of these mathematical objects, not their physical identities.

## Public mathematical boundary

The public interface is collected in `hilbera.__all__`. A primitive
`HilbertSpace(*kets)` declares an independent physical identity and an
orthonormal basis. A space is the family of its legal physical configurations:
each configuration specifies independent primitive degrees of freedom that
coexist, and distinct configurations span orthogonal sectors of one quantum
space. Tensor `&` combines independent configurations; sum `|` combines disjoint
configuration families. Commutativity, associativity and distributivity follow
from this one definition. In particular, `(G | E) & N == (G & N) | (E & N)`.
Configuration sectors retain arbitrary quantum superpositions and coherences.
Their `.parts` describe a canonical factored execution view, not the user's
construction tree. Every Space exposes `S.inclusion(subspace)` for an actual
configuration subspace. There is no public configuration manager, axis selector,
reordering map or generic `on`.

The scalar field is the internal tensor unit `UNIT`, a true Space with dimension
one and no physical degree of freedom. A declared one-dimensional Hilbert
space is different. Every Hilbert linear expression has a source and target:
kets `UNIT -> H`, bras `H -> UNIT`, operators `H -> K`, scalars `UNIT -> UNIT`.
`OPEN` denotes missing mathematical context, never a scalar endpoint.
Scalar arithmetic and time programs stay symbolic; numerical scalar arrays
are only required by operations that actually use coordinate storage.

Numerical imports are `ket(entries, space=H, basis=...)`,
`operator(entries, source=H, target=K, source_basis=..., target_basis=...)`,
and `operator_map(entries, source=H, target=K)`. The omitted target is the
source. `Basis(*vectors)` chooses explicit Hilbert coordinates. Operator maps
use full column-stacked coordinates on End(H) and End(K). Imports convert
alternative Hilbert bases to canonical resident coordinates. `matrix` explicitly
exports host coordinates and `scalar_value` evaluates scalars. Numerical
coordinate compression is private; no public OperatorSpace or layout parameter
is required or accepted.

`coherent(H) + dissipator(L)` builds a generator. `evolve` returns an ensemble
endpoint, `sample_evolution` returns one sampled endpoint, and `evolution_map`
retains the full linear operator action and branch weights. Symbolic absolute
time, breakpoints, tolerances and execution settings retain their existing
contracts. `Dynamics.channels` preserves original declaration order.

`Instrument` and `kraus_map` accept all Hilbert linear maps, including kets
and scalars. A complete contraction returns a Scalar. A complete destructive
measurement returns the normalized unit scalar for a possible outcome, and
None for a zero-probability outcome. OperatorMap remains a linear map on
operator spaces, not an ordinary Hilbert-space operator.

## Modules and dependencies

| Module | Responsibility | Internal dependencies |
| --- | --- | --- |
| `algebra/space_base.py` | Physical space protocol and the scalar tensor unit | No numerical code |
| `algebra/configurations.py` | Exact compressed configuration families and their set/product operations | No numerical code |
| `algebra/spaces.py` | Persistent primitive identities, canonical factored views, inclusions and Basis | Configuration families and linear expressions |
| `algebra/expression.py` | Immutable endpoint nodes and scalar programs | Space protocol |
| `algebra/linear.py` | Typed views of Hilbert linear maps and ordinary algebra | Expressions and endpoint resolution |
| `algebra/occurrences.py`, `placement.py` | Complete local endpoint contexts, common spectators and expression endpoints | Configuration spaces and expressions |
| `algebra/states.py` | Density designation and construction-time positivity | Linear maps |
| `numerics/basis_order.py`, `coordinates.py`, `lowering.py` | Canonical coordinates, explicit basis conversion, storage ownership and numerical evaluation | Algebra and execution |
| `numerics/operator_action.py`, `sparse_coordinates.py`, `tensor_support.py` | Shared structured actions, sparse coordinates and physical support lowering | Concrete expressions and numerical basis order |
| `numerics/density_coordinates.py` | Private full or arbitrary effective density coordinates, packing and tensor batches | Physical spaces and execution |
| `numerics/support.py`, `effective_space.py` | Boolean expression support, input reachability and bounded proof reuse | Concrete expressions and existing coordinate budgets |
| `numerics/resident.py` | Exact coordinate payloads and shared Runtime operations at representation boundaries | Existing support, coordinate maps, lowering and Runtime |
| `numerics/factor_states.py` | Finite product views of existing tensor/add expressions, Gram contractions and local dispatch | Existing linear expressions, support and numerical leaves |
| `numerics/fourier.py`, `lindblad_structure.py`, `tensor_drift.py`, `exact_coefficients.py` | Scalar modes, bounded exact coefficient proofs and factored waiting drift | Concrete maps and bounded coordinates |
| `maps.py`, `numerics/map_execution.py` | Operator-map algebra, endpoints, staged application, matrix/LU caches and solves | Algebra, instruments and numerical flows |
| `measurement/` | Kraus grouping, completeness, branch probabilities and conditioning | Shared Hilbert actions and state validation |
| `dynamics/` | Generators, preparation, ordered collapse selectors and public evolution | Algebra, effective coordinates and backend contracts |
| `backends/` | Native CPU/CUDA and optional QuTiP adapters | Shared numerical structures and native runtime |
| `cpp/` | Existing structured actions, propagation, storage, BLAS and sampling | Eigen, nanobind, LP64 BLAS/LAPACK and optional CUDA |

Algebra does not import NumPy, Runtime, CUDA or solver implementations. Internal
imports target owning modules, not the public entry point. Backend selection,
precision, device and random streams are numerical concerns.

## Physical spaces and local maps

A primitive identity is a persisted namespace plus a declaration counter, not
an address or a hash of numerical coordinates. The configuration family is the
sole physical equality rule. A canonical decomposable configuration decision DAG
stores that family exactly. Zero-suppressed decision nodes distinguish absent
and present primitive identities, while product nodes retain maximal independent
factors. Set operations first extract common independent factors; they do not
force a product into a plain decision tree. Canonical factored Space objects
are execution views of the same family. Shared subgraphs and bounded caches
avoid expanding every configuration of an independent product of alternatives.
Exact structural comparison follows hash checks, so a hash collision cannot identify different
spaces. Dimension, support, intersections, differences and projections are
computed from the symbolic structure without listing joint basis vectors.

A tensor product requires disjoint primitive identity supports. `A & A` and
`(A | B) & A` fail even if only some configuration pairs conflict. A direct sum
requires disjoint configuration families: `A | A` and
`((A | B) & N) | (A & N)` fail instead of losing a repeated sector's dimension.
Distinct exclusive configurations may share identities. In
`(G & N) | (E & N)`, N is one common factor and the canonical view recovers
`(G | E) & N`. Independent same-dimensional spaces remain distinct. UNIT is
the family containing the empty configuration, and can itself be a sum sector.

For `A:Hs -> Ht`, the union of primitive identities in its two endpoints is the
active support. Removing that support from an ambient configuration identifies
its spectator context. A valid context contains each required local endpoint
configuration, with the same spectator identities on the input and output.
The complete extension is

$$
\widetilde A = \sum_R J_{t,R}(A\otimes I_R)J_{s,R}^\dagger
$$

The sum is one linear amplitude. All contexts are represented together by a
factored spectator space, rather than separate runtime channels. This rule
covers square operators, rectangular transitions, kets, bras and scalars.
There is no search for positions in the original sum/product tree. A bare N
operator in either expression for the space above means `I_(G|E) tensor Nop`.
`identity(G) @ Nop` restricts it to the G configuration; its completed composite
endpoints retain that restriction on later extension.

A square local action may be zero on unrelated configurations, but an entirely
absent local endpoint is an error. An operator already declared on a composite
local endpoint is not compressed when the ambient system contains only some
of its required configurations. Such a projection needs explicit inclusion
maps. With explicit ambient endpoints, complete source and target contexts are
intersected: a context in which one endpoint is wholly absent contributes zero.
For example, `D:E->G` on `EN|GN|EF` connects EN to GN and vanishes on EF; a
partially present composite endpoint is still rejected. No common complete
context is an error. True endpoint choices remain mathematical information
rather than a request for an axis or a construction-tree path.

An input state supplies an actual system. For disjoint F and M,
`f @ psi_matter` inserts F and `dag(f) @ psi_joint` contracts it. The reusable
map `J = f @ identity(M)` has source M and target M&F; `dag(J)` reverses the
endpoints. Inferred insertion requires F to be absent from every input
configuration; inferred contraction requires F to be a complete common tensor
factor. Mixed presence is rejected instead of deciding whether unrelated
configurations survive or disappear. Fixed mathematical endpoints can express
conditional transitions between the empty configuration and an occupied one.
A true bra-ket inner product requires matching physical identity.
`a @ dag(b)` is a rank-one map from b.space to a.space, even when those spaces
are different. Arbitrary incompatible products cannot invent missing input
factors or undeclared sum sectors.

Concrete matching endpoints compose directly. Different local endomorphisms
can retain an open expression until an input, a coordinate request with a
space, or explicit mathematical endpoints determine tensor versus sum structure.
Coordinate imports declare endpoints, as do identities and inclusions;
their containing expressions can therefore supply a joint scope. Completed
product/sum states, successfully resolved insertion/contraction and resident
results retain their actual endpoints for the same purpose. These supply
candidates, never a priority that suppresses another valid interpretation.
Composition preserves right-to-left order; a local contracted intermediate
can exist even when absent from the final sum. Extending a completed local
composition is not assumed equal to first projecting each operand into an
ambient space that lacks its intermediate sector. Independent supports determine
their intermediate by physical membership. Resolution memoizes shared DAG
nodes and rejects genuinely different output endpoints.

Explicit identity maps and inclusions can supply the outer endpoints of a
product, for example `identity(T) @ X @ identity(S)`. If a shorter expression
still permits different mathematical maps, it remains ambiguous: a sector
projector is directly `J @ dag(J)`. `matrix(X, space=S)` resolves a single
coordinate request without changing X. A concrete subexpression retains its
own endpoints on later extension. Thus local `X**0` extends to a sector
projector, while taking the zeroth power after constructing the whole-system
operator gives the whole-system identity.

## Coordinates, serialization and caches

Primitive coordinates follow basis declaration order. Composite coordinates
follow the canonical factored view recovered from the configuration family,
ordered by persistent identities and exact symbolic structure. Equal families
therefore have equal default coordinates, including distributively equivalent
expressions. Structural numerical kernels consume the canonical parts and
resolved numerical axes; no binary view of a physical construction tree remains.
Joint coordinate indices are computed from dimensions and primitive basis labels when numerical
preparation needs them; no global list of configurations or basis vectors is
stored. Tensor expressions calculate row and column permutations separately,
which matters for rectangular maps. Default canonical cases require no
permutation. A reordered symbolic vector is prepared once; resident arrays
always use their endpoints' canonical coordinates. Ordinary local operators
keep native tensor lifts without expanding a full dense joint matrix. Changing
the written factor order does not introduce repeated resident-coordinate
conversions. Existing noncontiguous native kernels can still require their
usual gather/restore operations. General nonlocal tensor expressions can
require a cached internal coordinate permutation.

A `Basis` may explicitly export B-before-A coordinates of the same physical
A&B space. Importing with that Basis converts back to canonical coordinates.
Numerical coordinate permutations are not physical gates. The removed old
`swap(A,B)` merely changed coordinates. A real SWAP is expressed with actual
paired basis vectors and their Dirac maps; equal dimension supplies no such
correspondence by itself.

A `DensityCoordinates` selection is an internal execution object on the
unchanged physical space. Its indices can describe block-diagonal matrices,
unions of off-diagonal rectangles, or irregular coordinate sets. It does not
supply an OperatorMap domain. Coordinate ordering belongs to its numerical
cache key, and full selections use canonical column stacking. A recognized
union of diagonal blocks can still use the existing closed-unitary shortcut.
There is no user-directed projection during packing. A mathematical projection
is an ordinary Kraus map, for example sum_i P_i X P_i with P_i = J_i J_i†.
Old maps defined only on restricted operator subspaces are not automatically
extended; the current general map import requires its complete matrix on End(H).

`partial_trace(X, over=F)` first proves that the input Hilbert space equals
`R & F`. It contracts local product factors or the resident coordinate selection
when available, and otherwise uses the existing full-array contraction. Every
path includes off-diagonal configuration blocks. Tracing N from
`(G & N) | (E & N)` returns an operator on G|E and preserves G/E coherence.
A factor present in only some configurations fails this proof; no sector
projection, weighted contraction or new trace convention is inferred.

Space serialization schema 2 retains persistent identities and canonical
coordinate associations. Related serialized expressions and amplitude selectors
preserve their object graph. Earlier space schema 1 is rejected because this
refactor can change composite default coordinates; it is never silently
reinterpreted. Export its coordinates with the original code and import them
through an explicit Basis.
Resident Runtime resources remain non-serializable; export arrays and save them
with the physical declarations and their coordinate basis. Caches are rebuilt.

Compressed symbolic size is the relevant complexity measure. Independent
product factors remain compact even when their primitive identities interleave;
arbitrary correlated configuration families can still require exponential space.
No polynomial bound is claimed for all legal families. Explicit numerical
arrays and requested coordinate index vectors necessarily scale with their
Hilbert or operator dimensions. The implementation and measured boundaries are
documented in [physical configurations](physical-configurations.cn.md).

## Linear density maps

An OperatorMap retains a Kraus group, an instrument outcome, an evolution
interval, identity, a linear combination, a composition or explicit coordinates.
Constructors supply mathematical Hilbert endpoints: `kraus_map(..., source=,
target=)`, `instrument_map(..., source=, target=)`, `operator_map(..., source=,
target=)` and `evolution_map(..., space=)`. Ordinary application takes
its context from the input operator. There is no additional public binding stage.

All Kraus terms must reach the same physical output. `kraus_map(f) @ rho_M`
prepares F while preserving every M coherence; `kraus_map(dag(f)) @ rho_MF`
returns the weighted contracted branch. Complete contraction returns a scalar
weight on UNIT. The latter can be used by another preparation map or a general
operator-map solve. Conditional measurement states are separately normalized.

Extending a finite map already constructed on one sum sector projects onto that
sector. Evolving a local Hamiltonian on the whole sum leaves its complementary
sector evolving with the identity, including the appropriate cross-sector
coherences. These are distinct mathematical operations and keep distinct
constructor endpoints. A full local map applies to every pair of spectator
coordinates, including off-diagonal pairs. The general map interface currently supports complete End(H) domains. An old
restricted operator-subspace equation needs its original domain and constraints;
a full-domain projection is not an equivalent invertible extension.

Applications execute heterogeneous stages in order without materializing a
superoperator. Composition carries input-specific support between stages, and
addition takes a conservative support union. Explicit `matrix(E)` and
`solve(E,B)` use the complete declared domains, can materialize matrices and
reuse bounded matrix/LU caches. Stage settings, absolute evolution intervals,
solver tolerances and callback-dependent cache restrictions remain unchanged.

A no-jump selector removes only the selected recycling terms and keeps their
losses. The original collapse declaration order determines integer channel
indices. An operator selector identifies a unique declared amplitude and its
physical placement. Physical factor commutativity does not reorder channels,
change coherent interference within one amplitude or split the joint survival
threshold. Models and selectors can be serialized together.

The current mathematical contract and validation are in
[physical configurations](physical-configurations.cn.md), the endpoint rules in
[local linear maps](operator-binding.cn.md), and the public signatures in
[API reference](public-api.cn.md).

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
are cached separately by effective coordinates and selected collapse indices within that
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

### Automatic effective evolution coordinates

The proof is separate from numerical propagation. For
G = -i H - (1/2) sum_j L_j† L_j, a coordinate (i,j) can reach (k,j) through
G[k,i], (i,l) through conj(G[l,j]), and (k,l) through one complete amplitude
L_a[k,i] conj(L_a[l,j]). All loss terms remain when `no_jump` removes selected
recycling terms. Shared output rows of a single L connect its input columns in
L†L; summands or Fourier modes within that L are never separate channels.

`support.py` follows the already resolved mathematical expression: basis
vectors, inclusions, direct sums, tensor identities, local lifts, compositions,
and coherent sums. Matrix products use boolean relational composition. No
floating point product or cancellation is used to delete an edge. Immutable
input host coordinates can provide exact zero information within a scan budget.
Resident arrays are never inspected or downloaded to discover zeros. Unknown
support and full support share one compact sentinel, so a fully occupied
product state does not generate a redundant d²-element support table.

`effective_space.py` caches the generator relations and separately closes each
input support. It first groups the undirected support components of G; a
Cartesian pair of such components is closed under the two drift actions.
Recycling closes the reachable pairs in its original direction, independently
for each complete L. Isolated Hilbert indices remain implicit singletons. The
resulting rectangular coordinate count is checked before enumeration; a full
result immediately uses the original executor. No full d²-by-d² Liouvillian
or graph is constructed for this proof. G components are not independent
Lindblad systems. This is a conservative coordinate-invariant subspace, not
the smallest coordinate closure or minimal linear invariant space. Existing independent tensor-generator and one-way Fourier
propagation proofs continue to select their own execution paths.

The input and output of every numerical operation retain their actual Hilbert
endpoints. Numerical buffers additionally carry a proved support upper bound.
Evolution, ordinary symbolic algebra, Kraus maps, measurement, partial trace,
map composition and transfers propagate that information where it can be
proved. A new generator can expand the closure. Full matrix export and solves
never bind to the support used in a previous application. General complex,
non-Hermitian and unnormalized OperatorMap inputs remain linear; only direct
state evolution performs its existing state normalization. Its proof includes
transpose partners before the Hermitian roundoff correction, using a bounded
cache. A previously validated buffer is not assumed to have exact symmetric
support: zero-duration validation and measurement need not symmetrize it.

For symbolic time programs, Fourier modes and scalar Python callbacks, support
is the union of all possible terms, without sampling coefficients. Breakpoints
retain the same conservative proof on every segment and the existing absolute
time contract. No interval-local support is inferred from a coefficient which
happens to vanish at an endpoint. Mutable callbacks continue to be evaluated on
every numerical call and are excluded from endpoint and LU caches.

Optional proof work uses the existing host-coordinate and product-work budgets.
Expression-support retention is bounded by 16 MiB of estimated coordinate
payload and 512 weakly referenced nodes. Generator relations and per-input
closures each use a separate 16 MiB estimated budget, with 32 and 128 entry
limits respectively. Expired generator expressions release their associated
entries; pure-coordinate normalization proofs expire by their byte and entry
budgets. Numerical
preparation remains keyed by execution environment, model, retained coordinate
order and silent-channel selection; no input-specific proof narrows a cached
mathematical map. An unknown or over-budget proof uses the full existing action.
QuTiP and custom adapters retain their full-coordinate execution contract.

### Exact resident state and execution representations

Three layers remain distinct. The Expression carries the complete mathematical
endpoints. `support.py` and the shared closures carry conservative mathematical
proofs. Numerical leaves carry Runtime arrays, either complete or selected by
`CoordinateData`. Its ordered canonical indices map a k-by-1 Runtime array to
the complete rows-by-columns shape; omitted entries mean exact zero. The
payload cannot change a Space or an OperatorMap domain.

Tensor products and coherent sums retain the existing tensor/add/scale nodes,
whose leaves can themselves be compact. `ProductTerms` is a temporary execution
view of these nodes, not a new public state type or a second expression graph.
It groups factors by physical endpoints, independently of written parentheses
and factor order. Immutable shared factors are reused. No numerical SVD of an
arbitrary imported array is used to infer product structure.

For deterministic evolution and evolution maps, if the state contains an
opaque entangled AB leaf times C, finer independent
generator groups A/B/C are coarsened to AB/C by their physical intersections.
The same local solver then propagates AB. The reverse case, a coupled AB
generator acting on separate A/B/C input factors, also merges the necessary
groups. Coarsening is only attempted after ordinary alignment fails and is
shared by deterministic state evolution and linear evolution maps.

`DeviceLowerer.resident` uses the existing bounded lowerer cache. Its ordinary
call is an explicit full-array boundary for consumers which need an array.
State reading, staged maps, trace, inner products, local actions, Kraus maps,
normalization and partial trace first use resident storage. Compact actions
reuse Runtime gather/place/linear/SpMM and existing Hilbert operators. General
PSD validation, an unsupported linear action and explicit `matrix` export may
materialize complete coordinates. These are fallbacks in the same execution
system, not separate algebra or solver implementations.

Density normalization includes transpose partners before the Hermitian
correction. Compact normalization can then check and correct stored entries
without creating the full matrix. A precision transfer moves only stored
values and preserves the coordinate relation; underflow does not delete an
index from its proof. A full opaque backend result receives no narrower
certificate inferred solely from its ideal generator. Its small numerical
residuals remain present at the next stage. Native selected propagation can
certify zeros because those coordinates do not exist in its output storage.

`evolution_map` keeps its full endpoints while each input obtains its own
coordinate selection. Consecutive evolution leaves consume compact values
directly and retain their outputs. `matrix(E)` still acts on a complete basis,
and `solve(E, rhs)` materializes/factors the complete mathematical map. The
support of one rhs never licenses a restricted general linear solve.

### Local effective density coordinates

An effective selection no longer disables `LocalDensityFlow` or
`ProductDensityFlow`. `RestrictedDensityBatch` resolves each joint coordinate
into an active bra/ket pair and a spectator bra/ket pair. All actual slices
participate, including different spectator indices and non-Hermitian inputs.
The shared closure proves that every distinct slice is invariant under each
local generator. Reduced density matrices are not used as support proofs.

The union of local rows and occupied spectator columns supplies a rectangular
cover. Missing entries receive exact zeros; a complete cover is only a
permutation. Failure to prove each slice closed returns to the global restricted
flow. Optional geometry analysis is bounded and visits only coordinates touched
by the selection, not the whole joint Hilbert basis.

`_TensorDensityChoice` compares the global restricted flow, local restricted
flows on this cover, and the existing full local tensor flows. Costs include
local nonzeros, norm/frequency bounds, duration/tolerance, batch width,
preparation reuse and gather/zero-fill traffic. A page-sized dense problem
skips optional slice planning. A cover without any size reduction has no
separate compact candidate; a reduction in spectator columns alone can still
justify compact tensor execution. Existing native solvers still select and verify
the actual Taylor, Chebyshev, Arnoldi, spectral or Fourier algorithm.
These are operation estimates, not a guarantee of fastest execution on every
processor. Measured losing cases and limits are reported in the
[structured execution study](structured-execution-study.cn.md).

### Finite product sums and joint trajectories

For K coherent products, inner products and jump weights sum all K-by-K Gram
cross terms with the original complex coefficients. The entire state is
normalized. Rescaling a local factor compensates its coefficient; no term
probabilities are substituted for a coherent sum. Severe cancellation or
nonfinite intermediate Gram arithmetic uses the complete existing array
calculation. Coarse measurement combines distinct Kraus branches as densities
after normalization of their complete amplitudes, retaining the rare-outcome
underflow protection.

Independent deterministic local evolution propagates unique local leaves and
rebuilds the same expression structure. Local mixed operators use the same
linear density flows; general complex sums do not acquire a positivity or
normalization assumption. Product management is chosen by stored entries,
Gram work and the number of local dispatches. An expensive sum becomes ordinary
joint coordinates once, so later calls do not repeatedly factor and expand it.
Exact symbolic duplicates can merge; no nonzero Schmidt coefficient is dropped.

Compact ket preparation uses the same amplitude closure as density support
analysis. It restricts the complete G, including the full L†L losses, and all
original jumps on a safe closure for the interval. It does not replace an
outgoing L with PLP and then recompute its loss. An unsafe selection is rejected.
The next call can enlarge the closure under its new generator.

The native trajectory loop accepts ordinary coordinates or finite products.
Both representations use its single survival threshold, event root search,
ordered complete jump amplitudes and RNG draws. Local factors can carry local
effective coordinates. A jump may grow the number of products; the same loop
then switches to ordinary joint coordinates, restricted to its proved safe
closure when available. This changes the state action, not the sampled process.
FP32 stochastic product/reduced-ket execution remains protected: small survival
errors can shift an event enough to violate fast conditional-phase accuracy.
FP32 coherent and density reductions remain supported.

### Proving a common time-dependent waiting factorization

The finite-Fourier proof forms every pair of modes within each original L
before summing its contribution to G. It then proves a common factor grouping
for all resulting difference frequencies. Distinct factors need to commute
at arbitrary two times; a single factor need not commute with itself at
different times. A bounded exact coefficient domain treats declared binary
constants as Gaussian rationals from the leaves, before multiplication or
addition. No rounded cancellation or underflow can certify a missing edge.

`LindbladStructure.exact_drift_modes` shares that proof among tensor grouping,
time-independence detection and the waiting-frequency bound. This also fixes
the previous case where floating mode cancellation could remove a real fast
cross loss and silently reduce the event integrator's frequency protection.
Unsupported exact constants and over-budget analysis retain conservative
general execution. Numerical propagation still uses the selected Runtime
precision; exact arithmetic is restricted to preparation proofs.

For non-Fourier models with independently local complete channels and proved
local Hermitian H, NoJumpFlow wraps the existing Generator no-jump amplitude
action. This reuses its scalar VM, callbacks and adaptive integration, with
the original absolute-time interval. Mutable callback values are evaluated
again on each call. Unknown collective callback cross-loss cancellation is
not established by time sampling; such a model remains joint.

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
Hermiticity, constant or finite Fourier modes, and the automatically proved input closure.
A product waiting drift requires a proof about the full sum of losses.
Its local propagators act on retained state factors when available, or on
every spectator column of a joint ket. Mixed states retain both bra/ket axes.
Spectator pairs form separate columns for density evolution. Boolean reachability proves
closure from all possible Hamiltonian and whole-channel amplitude entries.
The existing coefficient assembly additionally verifies outgoing coefficients.
For non-Fourier projected actions the native executor accepts a private boolean
certificate from this proof, avoiding a repeated basis sweep at every RK stage;
uncertified internal selections retain the numerical leakage checks. The
non-Fourier projected fallback still scatters each RHS into a full d² workspace
before calling the existing Hilbert actions; its solver vector is compressed,
but that fallback's temporary arrays are not. The
closed-unitary shortcut still checks occupancy after proving its sector closed.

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
| Model and coordinate preparation | Each execution retains up to 32 prepared generators. Each prepared model retains eight effective-coordinate/channel flows. Symbolic coefficients and native operators are reusable across intervals. Host coordinate and mode-pair budgets limit optional proof construction. |
| Exact coordinate state | Numerical leaves own only their stored Runtime values. Canonical indices and support can be shared with a layout. Geometry plans share a 16 MiB estimated budget and 256-entry limit; they do not retain whole numerical states. The lowerer's existing 16 MiB/512-entry cache accounts for compact indices as well as value payload. |
| Product expression views | Existing expressions own local numerical leaves. Weak bounded analysis caches retain structural successes and failures without owning expired input states. Operation-local dictionaries reuse identical factor propagation and Gram overlaps. Full expansion releases the need for future product dispatch. |
| Native propagation | Integration stages, Arnoldi bases, polynomial terms and matrix batches are operation workspace. Speculative square exponentials have an 8 MiB working estimate that counts simultaneous matrices and element width. Explicit full requests separately own the output. Both sparse and factored recycling flows budget 256 MiB for dense exponential scratch on an explicit request. |
| Waiting and harmonic flows | Fixed endpoints are kept within their flow's entry and byte limits. A contracting amplitude basis is prepared on demand when another uncached duration can use it. Root-search probes and random event delays have temporary endpoints. Coarse/fine period matrices are keyed by phase, cycle budget and solver options. Every new input still gets the endpoint check. |
| Constant density flows | Each execution has separate 256 MiB payload budgets for spectral bases and explicitly generated constant endpoints. Keys identify the model, exact retained coordinate order and silent channels across flow recreation without owning expired model operands. A closed-sector flow retains its last requested duration. A timed sparse flow can release its host coefficient dictionaries after uploading CSR. |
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
