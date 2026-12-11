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

`joint(*states)` combines independent Ket, Bra or density inputs using those
same expression and space DAGs. Inputs have one common mathematical kind;
mixed pure/density input requires an explicit `density` conversion. It retains
each input's internal correlations and weight. Ket/Bra `&` is removed; their
existing direct-sum `|` remains. Space `&` and `|`, ordinary operator algebra
and delayed endpoint resolution are unchanged. A density acting as a physical
state supplies its complete system; consuming it cannot invent an identity or
maximally mixed spectator. Actual preparation and contraction maps can change
the system through their mathematical endpoints.

Numerical imports are `ket(entries, space=H, basis=...)`,
`operator(entries, source=H, target=K, source_basis=..., target_basis=...)`,
and `operator_map(entries, source=H, target=K)`. The omitted target is the
source. `Basis(*vectors)` chooses explicit Hilbert coordinates. Operator maps
use full column-stacked coordinates on End(H) and End(K). Imports convert
alternative Hilbert bases to canonical resident coordinates. `matrix` explicitly
exports host coordinates and `scalar_value` evaluates scalars. Numerical
coordinate compression is private; no public OperatorSpace or layout parameter
is required or accepted.

The same `operator_map` constructor also accepts `left=A, right=B` for the
mathematical action `X -> A X B`. Either omitted factor is the identity; the
written right factor is not implicitly adjointed. This represents a general
bilateral map through the existing Native map DAG, including genuine rectangular
Hilbert endpoints. It is not a solver or storage selection. Ordinary map algebra
can now express Sylvester and Lyapunov equations without expanding coordinates.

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

## Native ownership and module boundaries

The production mathematical representation is owned by `_core`. Python objects
hold shared Native handles; an expression is not rebuilt from a Python DAG at
evolution time. Native mathematics does not depend on Runtime, NumPy, Python
objects, a device, or a solver. Foreign callback owners are binding adapters.

| Native owner | Responsibility | Python boundary |
| --- | --- | --- |
| `cpp/algebra/configurations.*`, `spaces.*` | Persistent identities, exact Decision/Product DAGs, set/product operations, arbitrary integer dimensions, canonical coordinates | Space declarations, Basis labels, versioned serialization |
| `cpp/algebra/expression.*`, `placement.*` | Shared immutable linear/scalar expressions, real endpoints, local extension, Fourier symbols | Typed Ket/Bra/Operator/Scalar views and operator overloads |
| `cpp/algebra/time.*`, `properties.hpp` | Native piecewise branches and property evidence on the same immutable mathematical nodes | Scalar interval tuples and existing typed views |
| `cpp/algebra/models.*` | Dynamics, ordered channels, finite intervals, OperatorMap algebra, Instrument amplitude groups | Parameter conversion, arbitrary hashable outcome labels, external Backend selection |
| `cpp/structure/` | Conservative relations, exact coefficient proofs, local drift cancellation, reachable coordinates and tensor factorization | Read-only internal diagnostics and explicit coordinate export |
| `cpp/execution/coordinates.*`, `products.*`, `contractions.*` | Full/compact arrays, exact finite product sums and outer-factor contractions, representation fallback | Import/export and thin internal protocol views |
| `cpp/execution/context.*`, `model_plan.*`, `density_plan.*` | Native preparation, shared actions, automatic execution choice, bounded Runtime-dependent caches | Backend/device/precision selection |
| `cpp/execution/maps.*`, `operations.*`, `evolution.cpp` | Ordinary map application/solve, state validation, measurement, partial trace, deterministic and sampled entry points | Python callbacks, RNG adapters, labels, external solver adapters |
| `cpp/execution/state_operations.cpp`, `spectral.*` | Scale-balanced state reductions and eigenplans retaining physical state structure | `norm`, `normalize`, `eig`, `eigh` |
| `cpp/operators/`, `dynamics/`, `propagation/` | Shared Hilbert actions, joint trajectory loop, integration, exponentials and spectral propagation | Nanobind argument/result adaptation only |
| `cpp/runtime/` | CPU/CUDA storage and numerical primitives; ordered resource transactions | Runtime construction and explicit array interchange |

Python `numerics/` and Native backend modules are compatibility views for the
existing Backend protocol, explicit coordinate access and diagnostics. They do
not own another space DAG, expression evaluator, support graph, closure engine,
product-state executor, map executor or numerical planning cache. The separate
QuTiP/custom Backend preparation cache holds language-defined adapter objects
only. Runtime selection and Python callback dispatch remain language concerns.

Native nodes use shared ownership; exposed roots use `enable_shared_from_this`
to preserve the Native control block across nanobind conversions. Weak alias
records preserve live Python views; each live view owns its Native root, whose
children remain solely Native-owned.
Typed linear objects can directly hold the existing Native expression handle;
the Python `Expression` inspection view is created only when an adapter requests
it. This does not defer mathematical construction. Simple endpoint-known sums,
Dirac composition, scale and dagger use the existing immutable endpoints.
Primitive basis expressions are created in one binding call. A cached public
dimension is only an immutable language view of the Native integer.
Weak/bounded internal caches do not constitute a permanent identity registry.
Hashes select candidates in configuration/space interning and relation caches;
exact structure and physical metadata decide equality. This does not intern all
expressions by formula or merge separately declared amplitude identities.

The [Native performance audit](native-performance-audit.cn.md) documents the
measured reuse boundaries, cache ownership, numerical-work attribution and
remaining platform/cost limitations of this implementation.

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

An immutable `Coordinates` object owns one ordered selection, its canonicality
and range checks, and a stable hash. Shape geometry is attached to that object:
support relations, transpose permutation, diagonal slots and coordinate
selections are reused across different numerical states. A Resident, its
ResidentLeaf proof and a compatible DensityCoordinates plan share this geometry.
Shape is part of preparation: viewing the same flattened selection with a
different number of rows cannot reuse the wrong transpose or trace plan.
CoordinateRelation entries are immutable and their hashes are computed once;
identity is an acceleration, with exact equality still required for other nodes.

Generic immutable `IndexPlan` descriptions contain host indices only. Each
Runtime retains its own uploaded indices in a bounded 16 MiB / 256-entry pool.
The host description never owns a Runtime or device allocation. Compact
transpose uses one conjugating gather; compact trace widens entries before
the indexed reduction in both precisions. Hermiticity and normalization
checks remain, and a symmetric compact normalization reuses its temporary
defect array only after the existing check has passed.
Connected Hilbert components and conditional-PSD gather slots are prepared
lazily in the same shape geometry, under the same geometry budget. Density
planning and conditional validation share that graph, while each new numerical
state still undergoes its required trace, Hermiticity and PSD checks.

`partial_trace(X, over=F)` first proves that the input Hilbert space equals
`R & F`. It contracts local product factors or the resident coordinate selection
when available, and otherwise uses the existing full-array contraction. Every
path includes off-diagonal configuration blocks. Tracing N from
`(G & N) | (E & N)` returns an operator on G|E and preserves G/E coherence.
A factor present in only some configurations fails this proof; no sector
projection, weighted contraction or new trace convention is inferred.

Space serialization schema 3 retains persistent identities and canonical
coordinate associations. Related serialized expressions and amplitude selectors
preserve their object graph. Earlier space schemas 1 and 2 are rejected because this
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
addition takes a conservative support union. Explicit `matrix(E)` exports the
complete declared domains. `solve(E,B)` uses those same domains but first tries
proved local factors, complete sparse block/direct factorization or a certified
matrix-free inverse; it need not export the superoperator. These preparations
share the existing bounded MapPlan cache. Stage settings, absolute evolution
intervals and callback-dependent cache restrictions remain unchanged.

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

## State roles and mathematical evidence

Native expressions separately record a density's physical role and evidence
for Hermiticity, positive semidefiniteness/definiteness, isometry, unitarity,
projection and normalization. Native maps record complete positivity and trace
preservation/nonincrease. Evidence is unknown, declared, numerically validated
or algebraically proved. This is not a collection of public optimization flags.
`density(X)` declares a candidate without changing X or its trace; an ordinary
positive operator need not acquire a physical state role.

`structure/properties.*` infers from whole immutable DAGs. For example, the
nonpositive intermediate `K @ rho` retains the expression needed to prove the
complete congruence `K @ rho @ dag(K)`. Exact nonnegative coefficients, sums,
tensor products, adjoints, powers and CP map applications carry only their
justified conclusions. An unknown general coordinate map, subtraction or an
arbitrary complex multiplier does not inherit density positivity. Normalized
and positive are distinct: every weighted branch keeps its weight.

Expression and map nodes cache their evidence atomically. Shared composition
DAGs are not expanded per occurrence; bounded exact matching returns unknown
when its work/depth limit is reached. Foreign callback ownership traverses
shared map nodes once. A physical amplitude identity may survive precision
conversion for jump-channel selection, but that identity does not prove exact
matrix equality or adjoint pairing. Changed numerical leaves invalidate
normalization/isometry evidence; composite results are re-inferred from the new
children instead of restoring an old precision's validation. Serialization
retains the evidence attached to mathematical expressions.

Execution outputs, partial traces and proved CP maps restore justified state
roles on existing resident/compact/product expressions. A numerical tolerance
never proves a coordinate absent, an eigenvalue exactly degenerate, or a map
invertible on an omitted domain. Strict contraction-based inverse selection
uses only `proved` evidence. Direct state validation may use established
numerical evidence under its precision contract.

`norm` is the Hilbert norm of a Ket/Bra. `normalize` divides a vector by that
norm or a density candidate by its positive real trace. Ordinary Operator
norms are not guessed. Both use the existing product/Gram/coordinate execution
and balance magnitudes before contractions; normalization is explicit and does
not replace a branch's probability by one during unrelated algebra. Direct
`evolve`, sampled evolution and expectation retain their normalized-input
contract; `evolution_map @ branch` remains the weighted linear operation.
Conditional measurement retains its separately documented normalized output.

## Native time intervals

`piecewise((start,end,value), ..., default=0)` stores finite absolute half-open
intervals in the scalar DAG. Intervals cannot overlap; omitted times use the
default. Values remain scalar expressions in absolute `t`. Addition,
multiplication and composition naturally retain all known boundaries. The
conservative union may contain redundant boundaries, but never relies on
sampling a callback to discover a discontinuity.

`time_branch` removes only interval selection, preserving local scalar algebra,
harmonics, amplitude identity and physical endpoints. Existing constant,
finite-Fourier, periodic and adaptive propagation then see the actual local
problem. It does not freeze a general function at an interval midpoint. Only
strictly zero scalar terms are removed from an interval's term program. Native
expression application, column batches and explicit evolution-map matrices
all use the same interval machinery. Inactive branches, including callbacks
and undefined inactive expressions, are not evaluated.

One private trajectory continuation spans all internal boundaries of a Native
public sampled call. If no event has occurred, the conditional survival fraction is
carried into the next interval after state scaling; no new survival draw is
made. A real event consumes the usual channel draw and starts the next waiting
period. Absolute phases and the original channel order are retained. Manual
breakpoints in the Native path now obey this same continuation rule.

External deterministic backends receive boundaries computed by Native code.
Their current sampled protocol has no survival continuation. A sampled call
with collapse channels and either Native piecewise expressions or multiple
manual intervals is rejected before backend preparation or RNG access.
Unsegmented external sampling retains its existing contract.
Opaque Python callbacks still require caller information about their internal
discontinuities or bandwidth. Finite windows are not assumed globally periodic.

## Structured linear equations and eigensystems

`solve(L,B)` retains the complete End(H) equation and unique-inverse contract.
An invariant support inferred only from B cannot establish that contract.
The MapPlan first handles identity, square local factors and invertible square
compositions through existing map actions and multi-column local solves.
Arbitrary tensor sums are never inverted factor by factor.

For sparse maps, the same conservative support and exact coefficient machinery
assembles the complete action graph. Iterative strongly connected component
analysis includes every d-squared coordinate, even one absent from B. Each
diagonal block is checked and factored with the Runtime; dependency layers of
singleton blocks use batched diagonal actions and other blocks use forward
substitution. This is a reordering of the full equation. Compact output support
is allowed only after all blocks establish full invertibility.

A matrix-free route is available when exact rational arithmetic proves
`L = a(I-R)` and an induced trace-norm bound `q < 1`. CP trace-nonincreasing
maps have bound one; a general Kraus map may obtain a conservative bound from
the Hilbert-space effect `sum K†K`, without constructing d-fourth-power
superoperator coordinates. Addition and composition combine these bounds.
Failure to obtain this sufficient certificate does not imply singularity.
The shared restarted FGMRES core uses Runtime actions, reorthogonalization and true
residual checks; RHS scaling preserves tiny probability weights. The inverse
bound amplifies the residual when q approaches one. If R is CP and a positive,
the Neumann inverse also preserves density positivity, without unit trace.

Structured and iterative array solve results, and general array solves with
explicit tolerances, are checked against the original staged map action, not
only an assembled CSR matrix. Recursive square/local inverse stages share one
outer check. Retained product inverses form local original-action residuals,
then check the complete product sum in the Frobenius norm, including every Gram
cross term. The corresponding array rechecks use the same complete Frobenius
residual contract; numerical factor providers additionally check each RHS
column, and spectator batching divides the absolute budget across columns.
Without explicit tolerances, a pure dense direct fallback retains Runtime LU's
original-coefficient backward-error check rather than adding a MapPlan recheck.
Scale-balanced logarithmic reductions preserve tiny/large coefficients;
unresolved cancellation uses at most 8 MiB of full-coordinate fallback or
fails explicitly. It is a residual check, not a general forward-error bound.
The approximate Krylov memory
budget still retains a few full vectors, so it is not a hard cap for arbitrarily
large vector dimensions.

Small/general affordable equations retain dense LU. CPU dense factors use
LP64 S/D/C/Z GETRF/GETRS/GECON with independent RHS scaling, condition estimation
and refinement against retained original coefficients. Large irreducible sparse
blocks can use Eigen SparseLU/COLAMD after one CSR-to-CSC conversion. LACN2
inverse/adjoint-inverse actions estimate conditioning; widened componentwise
residuals drive sparse refinement. Numerical rank/conditioning checks are not
exact symbolic inverse certificates. The 256 MiB map pool charges retained
original matrices, factors, pivots and sparse capacities. Sparse dynamic fill
has an admission estimate and a retained-size check, but no hard peak-RSS cap.
No pseudoinverse, arbitrary solution selection or RHS-specific invertibility
claim is introduced. Numerical map-action error is still distinct from the
exact inverse bound, and linear residual is not a failure-history probability.

`eigh` and `eig` return eigenvalues plus physical Ket views. The same local
term analysis detects independent tensor sums, whose spectra are assembled
from local spectra while eigenstates share local resident factors. Exact
support components identify reducing coordinate blocks; absent coordinates
remain legitimate singleton eigenproblems. General interacting problems use
bounded dense decomposition. The existing LP64 provider supplies genuine
FP32/FP64 HEEVD and GEEV; this path is separate from older spectral-propagation
size policies.

Hermiticity, residuals and (for `eigh`) orthogonality are checked numerically.
Accepted rounding-sized Hermitian defects are symmetrized, and residuals are
checked against the original matrix. Near-equal eigenvalues are not merged into
an exact degeneracy. `eig` returns right eigenvectors, which may be dependent
for defective operators; no orthogonal complete basis is promised. Eigenspace
projectors use ordinary sums of outer products. No physical branch classifier,
rotating-frame choice or rotating-wave approximation is part of the core.

The complete derivations, measured costs and unsupported cases are recorded in
[mathematical completeness](mathematical-completeness-study.cn.md).

## Shared mathematical facts and numerical factors

`structure/map_analysis.*` attaches an endpoint-scoped equality
`M = M_local tensor I_spectator` to an immutable bound map. Identity, scalar
multiplication, addition/subtraction, noncommuting composition and existing
local/Kraus/evolution forms share the same bounded proof. Direct-sum zero
extensions are distinct. The certificate owns reduced bound maps, never its
original root or a Runtime. The former Kraus-only solve detector is removed.

`prepare_map` consumes the equality for ordinary application, column batches,
matrix export preparation and solve. It first resolves the original graph's
execution contexts; automatic rewriting is restricted to homogeneous native
callback-free execution and anchored to the already-resolved output Context.
Heterogeneous stages retain their precision/device conversion semantics.

TensorReader conclusions are shared across local terms, independent terms,
drift, spectra and map factoring. A 512-entry/16 MiB estimated weak-root pool
retains the reduced expression and physical axes, excludes resident/callback
owners and rejects root-retaining cycles. Budget exhaustion or eviction changes
reuse, never the mathematical problem. Pure mathematical facts have different
lifetimes from numerical LU/eigen/propagation factors.

Invocation-local map preparation keys on map identity and ordered incoming
Contexts, with a 4096-entry cap. Shared dependency scanning and matrix-use
counting are DAG-aware, preventing exponential tree expansion of a small shared
expression. A child used before and after a precision transition is still
prepared separately. Metadata-only fact additions join scope-correct cached
evidence; a recorded density role can be read without inferring unrelated facts.

Runtime owns opaque numerical factors and optional provider capabilities.
`supports_sparse_factor()` defaults to false; unsupported devices do not
silently transfer to CPU. Dense/sparse handles retain precision/provider type
checks and storage/condition diagnostics. The CPU provider uses the existing
Eigen and LP64 BLAS/LAPACK dependencies; no new numerical-library dependency
or public solver manager is introduced. Matrix-free and propagation policies
remain in shared execution/propagation code.

## Exact outer factors and shared contractions

`structure/outer_products.*` proves `X = sum c_i u_i v_i†` on the original
rectangular endpoints. `OuterView` references existing expression nodes; it is
neither a second state class nor a new numerical owner. Products, sums, adjoints,
composition and common left/right factors share this proof. The term count is
an upper bound on matrix rank, not a Schmidt rank or a numerical rank estimate.
Identical expression factors can merge and exact coefficient cancellation can
remove terms; no numerical singular value is silently discarded.

`execution/contractions.*` evaluates trace and Hilbert--Schmidt products through
vector dots or bounded batched Gram GEMMs on the selected Runtime. ProductView
uses these contractions inside each local factor, retaining every cross term
of a finite product sum. Scale-balanced state operations, complete solve
residuals, normalization, Kraus branches, partial trace and suitable coherent
propagation consume the same capability. Dense/low-rank mixed contractions use
the ordinary operator action on vectors. A general Lindblad action can grow
rank; it retains the existing density execution when no exact factor rule applies.

Compensated sums carry numerical rounding allowances. CPU widened scalar dot
and storage-precision Gram GEMM have different error estimates. Cancellation
that cannot be resolved by a validated QR core uses existing exact coordinate recovery or bounded
full-coordinate fallback, then fails if validation remains inconclusive. These
are numerical checks, not proofs of zero. An entangled pure state's partial
trace generates the actual outer sum over discarded coordinates; it is not
declared rank one. Shared resident column views retain and are charged for their
complete backing allocation, once per owner even when only its first column is
returned. The outer proof cache excludes opaque resident ownership
and is bounded by 256 weak roots, 16 MiB estimated storage and 16384 references.

## Schur equations and partial Hermitian spectra

`structure/bilateral.cpp` proves complete bilateral sums from the existing map
DAG, including Kraus cross terms, noncommuting composition and local extension.
Only a complete sum with an identity on at least one side of every surviving
term yields `AX+XB`. A shared exact expression comparison and exact coefficients
perform cancellation; dimension equality or the support of one RHS does not
establish the equation. The proof is scoped to the immutable bound map.

CPU Runtime provides reusable `SchurDecomposition` and `SylvesterFactorization`
through optional capabilities. LP64 complex GEES handles both real and complex
FP32/FP64 inputs, verifies `AQ-QT` and `Q†Q-I`, and does not require diagonalizable
matrices. The Sylvester provider shares those Schur objects, uses TRSYL with
explicit scale recovery, estimates conditioning of the full inverse/adjoint
inverse through LACN2, and refines against original coefficients. Perturbed
singular TRSYL equations are rejected. Numerical factors are charged to the
existing map cache, and public solve still checks the original staged action
in Frobenius norm for every RHS. Low-rank right sides do not imply low-rank
solutions. Runtime supports rectangular unknowns; public OperatorMap still uses
End(H), so a public rectangular-Hom equation is not introduced here.

`eigh(..., k=..., which=...)` describes the requested mathematical spectrum.
Omitting k preserves complete-spectrum behavior. Shared two-pass orthogonalization
and balanced norms in `runtime/orthogonalization.hpp` serve partial Hermitian
subspaces and the existing Arnoldi exponential action. Thick restart, independent
probe directions, true residuals and orthogonality checks remain algorithm-specific.
Probes use a private deterministic stream, never the quantum trajectory RNG.

Sparse global extrema additionally require numerical full-domain inertia checks.
An Eigen LDL candidate is independently validated through its full congruence
residual and an inverse perturbation bound; an unsupported or unstable candidate
is declined. Ritz convergence alone never certifies global ordering. Existing
SparseLU may accelerate the search through an inverse shift outside Gershgorin
bounds. Dense/high-count problems retain complete local decomposition. Exact
reducing blocks use conservative bounds to avoid unnecessary decompositions;
independent tensor sums generate only needed combinations. Centered local energy
shifts and full structured residuals protect joint accuracy under cancellation.
Interior targets and general non-Hermitian partial spectra remain unsupported.

The new capabilities have default unsupported Runtime methods. CUDA never
silently downloads to the CPU provider; actual Windows and CUDA validation is
outside this Linux CPU study. Schur is used for structured equations. A generic
Schur exponential wrapper did not justify replacing the existing propagation
paths and remains a research comparison, not a production selector. No JIT is involved.

Detailed definitions, operation boundaries, performance and research decisions
are in [exact low rank](exact-low-rank-study.cn.md) and
[advanced numerics](advanced-numerics-study.cn.md).

The complete capability atlases, mathematical conditions, source references,
measured tradeoffs and deferred directions are in
[systematic structure analysis](systematic-structure-study.cn.md) and
[numerical core research](numerical-core-study.cn.md).

## Stable factors, preconditioned equations and implicit endpoints

CPU Runtime supplies shared economy Householder QR, column-pivoted QR and
economy/full SVD through LP64 GEQRF/GEQP3/ORGQR/UNGQR/GESVD. All min(m,n)
components are retained, including singular values below the numerical-rank
threshold. Reconstruction, orthogonality and condition diagnostics remain numeric
metadata; they never change symbolic rank, support, PSD or exact degeneracy.
QR/SVD share one Runtime workspace; oversized scratch is released rather than
retained past 32 MiB. Other devices default to unsupported capabilities without
an implicit host transfer. No new numerical dependency or manager is introduced.

Immutable outer self-contractions reuse the existing Context numerical byte pool.
A record contains the complete norm and its numerical allowance, optionally QR
bases and the small core `Ru Rv†`. It has a weak expression owner and no algebraic
evidence. Strict single-product tensor norms combine complete local norms in log
space. An unreliable Gram self-contraction may use economy QR; factor defects,
core products and logarithmic balancing errors are charged to the final object.
Small severe cancellations retain the existing coordinate fallback. Residuals
use an upper norm allowance and RHS values a lower allowance. These are numerical
estimates, not interval proofs. No near-zero component is deleted.

No-recycling mixed evolution propagates finite outer factors with the existing
waiting/amplitude executor. All losses remain in the drift; joint weight is not
normalized, and no random draw is consumed. The complete weighted sum controls
factor tolerances, with another final-norm check for lossy propagation. Restricted
Kernel coordinates include channel destinations needed for `L†L`; exact no-jump
output support instead follows drift-only reachability. Remaining recycling terms
retain density execution because their true rank can grow.

Shared bilateral analysis splits a Sylvester principal part from a complete
remainder. Exact rational Hermitian-part Gershgorin bounds give coercivity alpha;
conservative exact norms bound the remainder by rho. Only alpha>rho proves the
full-domain inverse bound `1/(alpha-rho)`. Profitable bounded candidates reuse
existing Sylvester factors as right inverse actions in shared FGMRES. Every
iteration applies the original complete map and retains its actual preconditioned
direction. The original contraction-certified GMRES delegates to this same core.
Original Frobenius residuals and inverse-amplified residuals govern acceptance,
including the actual array after physical-scale restoration. Spectator RHS batches
divide absolute budgets by the square root of batch size. Numerical factors stay
in the existing MapStorage; iteration workspace has a separate bounded lifetime.
Small direct and diagonal problems retain their mature routes.

The dense exponential recognizes numerical upper triangular storage on CPU,
uses triangular products, and repairs diagonal and first-superdiagonal entries
after every square with stable weighted divided differences. General Schur
preparation still needs independent amortization and complete error validation.
This is not full Schur-Parlett or power-norm scaling, and it does not write a
numerical triangular test into symbolic support evidence.

`propagation/implicit.*` supplies an adaptive TR-BDF2 endpoint controller for
strongly stiff nonconstant deterministic no-jump amplitudes, after mature
constant/harmonic/periodic paths. Current admission requires CPU, an already
materialized local Hilbert drift of at most 128 dimensions, representable stage
budgets, a conservative dimension/precision work estimate and an independent
exact all-time dissipativity premise. Only after the stiffness and cost checks
pass does this solver request the shared certificate; preparing a generator or
sampling a trajectory does not request it. `exact_hermitian_hamiltonian` groups proven
real time envelopes and proves their complete constant actions Hermitian; it is
separate from numerical `verified_hamiltonian`. Unknown callbacks and numerical
near-Hermiticity cannot establish that stronger premise.

Stage equations consume existing Runtime LU and shared FGMRES. A changed matrix
uses an old factor only as a preconditioner; every actual stage residual is checked
against its integration-coupled budget. One full and two half steps estimate the
local error, and the two-half-step value is accepted without extrapolation or
normalization. Named precision failures recompute the entire original endpoint
with the explicit method; illegal models and callback errors are not swallowed.
No implicit continuous output is supplied. An internal event-search flag follows
recursive waiting calls, so stochastic thresholds retain established algorithms.
Generic recycling density equations cannot borrow the no-jump inverse bound.
L-stability does not imply complete positivity; negative eigenvalues are not
clipped to hide defects.

Current numerical contracts and measured tradeoffs are documented in
[stable factorization](stable-factorization-study.cn.md),
[preconditioned equations](preconditioned-solvers-study.cn.md) and
[advanced propagation](advanced-propagation-study.cn.md).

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
calls, LAPACK decompositions and condition estimators use that same provider.
Sparse LU can use these BLAS kernels inside supernodes; its main ordering and
factorization algorithm is not thereby a general parallel sparse solver.
`configure(cpu_threads=...)` is a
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

Ordinary calls bind and prepare automatically. A Native Context retains up to
32 prepared symbolic models within a 256 MiB estimated preparation pool, and a
separate byte-limited pool of density plans keyed by
exact input coordinates, ordered silent channels and model expressions.
Callback-bearing or resident-model graphs are excluded from Context-owned
model/flow caches to avoid reference cycles. Kernel actions and optional drift
are lazy: an already proved product waiting flow does not first construct a
joint drift or full joint generator. Switching defaults does not alter the
mathematical objects or clear other Runtime contexts. Matrix/LU retention is
Native and bounded separately from the model plans. A prepared generator supplies `coherent` for ket endpoints,
`once` for sampled endpoints, and `operator_flow(layout, silent)` for linear
density propagation. A custom `Backend` factory from `hilbera.backends`
takes the resolved dynamics
and the selected `execution=`. The density action is shared by evolution and maps.
`silent` contains indices in the original collapse list: it removes
recycling only. Endpoint caches are separate from preparation; they include
absolute phase and solver options where necessary. Opaque callbacks can
change their result at the same time; a live plan can reuse its machinery,
but callback-dependent endpoints and derived factorizations are never cached. A constant generator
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

`cpp/structure/relations.cpp` follows the already resolved mathematical expression: basis
vectors, inclusions, direct sums, tensor identities, local lifts, compositions,
and coherent sums. Matrix products use boolean relational composition. No
floating point product or cancellation is used to delete an edge. Immutable
input host coordinates can provide exact zero information within a scan budget.
Resident arrays are never inspected or downloaded to discover zeros. Unknown
support and full support share one compact sentinel, so a fully occupied
product state does not generate a redundant d²-element support table.

The Native relation engine caches the generator relations and separately closes each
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
closures each use a separate 16 MiB estimated budget, with 64 and 128 entry
limits respectively. Expired generator expressions release their associated
entries; pure-coordinate normalization proofs expire by their byte and entry
budgets. Numerical
preparation remains keyed by execution environment, model, retained coordinate
order and silent-channel selection; no input-specific proof narrows a cached
mathematical map. An unknown or over-budget proof uses the full existing action.
QuTiP and custom adapters retain their full-coordinate execution contract.

### Exact resident state and execution representations

Three layers remain distinct. The Expression carries the complete mathematical
endpoints. Native relations and the shared closures carry conservative mathematical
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

Preserving a proved decomposition and choosing an algorithm for one operation
are separate decisions. A local linear action, scalar multiplication,
normalization, or independent propagation retains its existing product terms
even when a small full array would make that operation cheaper. The
`ProductView::preserves` check prices an already proved output view; term counts
never establish a factorization. A temporary full workspace for validation or
export does not replace the immutable input expression. Conversely, a general
joint numerical result cannot reuse old local values as a product certificate.

For deterministic evolution and evolution maps, if the state contains an
opaque entangled AB leaf times C, finer independent
generator groups A/B/C are coarsened to AB/C by their physical intersections.
The same local solver then propagates AB. The reverse case, a coupled AB
generator acting on separate A/B/C input factors, also merges the necessary
groups. Coarsening is only attempted after ordinary alignment fails and is
shared by deterministic state evolution and linear evolution maps.

Local density maps use the same physical intersections for rectangular maps,
ket insertion and bra contraction. A map touching A inside an opaque AB factor
acts on AB and retains separate C and D factors. Unchanged resident spectators
reuse their existing immutable leaves. Product reading shares identical local
compositions and adjoints within a read; a product of identity maps remains an
identity when it meets a coarse numerical leaf. This avoids evaluating an
identity on AB merely because AB is not split into separate A and B arrays.

`ExecutionContext::resident` owns the bounded numerical preparation cache.
`DeviceLowerer` is only a language view. Its ordinary call explicitly requests
a full array for consumers which require one.
State reading, staged maps, trace, inner products, local actions, Kraus maps,
normalization and partial trace first use resident storage. Compact actions
reuse Runtime gather/place/linear/SpMM and existing Hilbert operators. General
PSD validation, an unsupported linear action and explicit `matrix` export may
materialize complete coordinates. These are fallbacks in the same execution
system, not separate algebra or solver implementations.

Compact left actions, Kraus actions and partial traces retain their prepared
CSR action in the same Context pool as ordinary lowering. Keys contain the
ordered immutable coordinates, full mathematical shape, physical endpoints and
live mathematical operands; they never contain input numerical values.
Callbacks, time-dependent operands and resident operands are excluded from
this strong numerical preparation cache. Unsupported compact preparation is
remembered under the same budget and uses the existing general fallback.

Density normalization includes transpose partners before the Hermitian
correction. Compact normalization can then check and correct stored entries
without creating the full matrix. A precision transfer moves only stored
values and preserves the coordinate relation; underflow does not delete an
index from its proof. A full opaque backend result receives no narrower
certificate inferred solely from its ideal generator. Its small numerical
residuals remain present at the next stage. Native selected propagation can
certify zeros because those coordinates do not exist in its output storage.

A retained restricted density plan has already paid for its selection and
shape metadata. Its new result retains the restricted numerical array,
including near-complete selections, instead of charging that coordinate table
again and immediately scattering to a full array. If the plan is not retained,
or its growth evicts it, the ordinary standalone storage cost comparison still
applies. This uses actual present ownership, without assuming future calls.
Full-coordinate plans still return full arrays.

`evolution_map` keeps its full endpoints while each input obtains its own
coordinate selection. Consecutive evolution leaves consume compact values
directly and retain their outputs. `matrix(E)` still acts on a complete basis,
and `solve(E, rhs)` checks the complete mathematical equation using the
structured paths described above. The support of one rhs never licenses an
unchecked restricted general linear solve.

### Local effective density coordinates

An effective selection does not disable Native `LocalDensityPlan` or
`ProductDensityPlan`. `RestrictedDensityBatch` resolves each joint coordinate
into an active bra/ket pair and a spectator bra/ket pair. All actual slices
participate, including different spectator indices and non-Hermitian inputs.
The shared closure proves that every distinct slice is invariant under each
local generator. Reduced density matrices are not used as support proofs.

The union of local rows and occupied spectator columns supplies a rectangular
cover. Missing entries receive exact zeros; a complete cover is only a
permutation. Failure to prove each slice closed returns to the global restricted
flow. Optional geometry analysis is bounded and visits only coordinates touched
by the selection, not the whole joint Hilbert basis.

Native `ChoiceDensityPlan` compares the global restricted flow, local restricted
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
normalization assumption. Stored entries, Gram work and local dispatches still
price algorithms and genuinely growing representations. They do not erase an
unchanged known decomposition. Complete local collapse amplitudes with identical
spectator leaves are added locally before pricing rank growth. An expensive
growing sum can become ordinary coordinates without dropping a nonzero term.
Exact symbolic duplicates can merge; no nonzero Schmidt coefficient is dropped.

Product views reuse the prepared model's independent components and the
Context's existing validation registry. A bounded weak-root view cache retains
only views that cannot keep their own root alive; callback-owning roots are
excluded. Returned product expressions record their known partition instead of
parsing it again on the next stage. Adjacent computed normalization scalars may
be consolidated without replacing their original exact symbolic coefficient;
overflowing or underflowing combinations are left uncollapsed. This prevents
the number of expression nodes from growing solely with the number of stages.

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
The restricted Kernel can weakly reuse the already proved local waiting flow
on those same canonical coordinates. The selected trajectory plan owns that
flow, so evicting the selection also releases its retained numerical preparation.
FP32 stochastic product/reduced-ket execution remains protected: small survival
errors can shift an event enough to violate fast conditional-phase accuracy.
FP32 coherent and density reductions remain supported.

An empty collapse-channel list selects coherent execution for both `evolve`
and `sample_evolution`, consumes no random values and does not require a
stochastic product plan. This includes FP32, Fourier coefficients and CPU time
callbacks. With one active open-system component and a product input, the
ordinary local Kernel samples that component while the other factors remain
unchanged. Its normalization is compensated in the complete state coefficient;
two-stage scaling protects very small local weights. Several active components
or a coherent sum with different spectators still require the joint trajectory
loop and all Gram cross terms.

A timed local Kernel can use its existing waiting propagator while the state
retains its product representation. The generic joint-input guard for local
timed propagation remains in place. Native restricted execution can return its
own exact selected coordinates; full local execution returns its actual local
array without certifying missing entries from the ideal generator alone.
Coarse stochastic partitions reuse the existing Kernel and NoJumpFlow machinery
with one joint event process. When several complete-channel components include
a coupled AB activity block, AB/C forms the outer representation before AB
rank growth can erase independent C. AB may use a local joint array while its
Kernel retains a finer waiting factorization. A wholly collective model without
independent components retains the original fine trajectory partition.
The four-entry coarse-plan family has a 64 MiB
estimated retention limit, uses weak reverse subscriptions, and charges its
retained numerical plans to the original trajectory preparation.

The [structure-preservation review](structure-preservation-study.cn.md) gives
the continuous public-call contracts, actual state storage, matched first/warm
measurements, numerical references and remaining representation costs.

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
| Finite harmonics and genuine periodicity | Proved one-way transfer uses the off-diagonal block of an augmented exponential. Dense and CSR modes can use the same period-power algorithm. Price integration of two full one-period bases and powering against propagating the actual columns for all cycles. | Check the phase of each mode over the skipped cycles and compare coarse/fine powered endpoints on the input, including the tail. Retain absolute phase at jumps. Unproved or rejected timed shortcuts reach ordinary adaptive endpoint selection: eligible stiff deterministic amplitudes may use TR-BDF2, and other paths retain Dormand–Prince with frequency and user step limits. |
| Explicit matrix export | With no recycling the full endpoint is $\overline U\otimes U$. For a recycling flow compare full dense exponentiation with batched factored or sparse actions. The sparse builder writes batches directly into the output. Structured solve does not request this matrix when its own full-domain inverse path applies. | A common polynomial bounds the truncation defect in an induced norm across the entire sparse matrix in exact arithmetic. Independent column integrations only establish their own endpoint checks. State application continues to use the solver's whole-space or input-specific checks. |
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
| Mathematical objects | Shared Native nodes own children, identities and declared host arrays. Python wrappers are weakly canonicalized views. Arbitrary integer symbolic counts are independent of allocatable numeric dimensions. |
| Model preparation | A Context retains at most 32 prepared models within 256 MiB of estimated retained preparation. Full and component Kernels, prepared actions, proofs, waiting flows and lazy propagators are charged through weak growth subscriptions. Resident or Python-callback-bearing models are not strongly retained by this pool. Cached Kernel/flow backreferences to Context are weak. |
| Relations and exact proofs | Weak expression keys and explicit byte/work limits. Exact coefficient arithmetic limits integer bit width, aggregate intermediate memory and work; an exhausted proof safely returns unknown. |
| Compact state | Native Resident owns values and immutable exact coordinates, with unchanged full mathematical shape. No state values are retained by support or product-selection caches. Explicit export pays full materialization. |
| Product states | The original expression DAG owns local values. Weak-root ProductViews share a 16 MiB/256-root estimated pool, with at most four requested alignments per root. Trajectory selections have an 8-entry/64 MiB estimated pool. Exact expansion is used when structure grows beyond its execution budget. |
| Numerical lowering | Context arrays, ordinary actions and compact CSR actions share a 16 MiB/512-entry estimated pool. Only small, callback-free host mathematical expressions are admitted; resident input state graphs are not cached. |
| Density plans | A Context retains at most 32 plans under a 256 MiB estimated pool. Shared Kernels are counted once within this pool; unique centered-amplitude Kernels remain charged to their owning plan. Selected-plan growth and weak Kernel subscriptions update the running charge. Ordinary lookup does not rescan every plan. Lazy harmonic, spectral and endpoint payloads are charged. Coordinate/permutation index caches are independently bounded. |
| Coordinate geometry and Runtime indices | Each immutable coordinate object retains at most four shapes within 16 MiB and eight selection mappings within another 16 MiB. Connected PSD blocks share the shape budget. Each Runtime independently retains uploaded IndexPlans within 16 MiB/256 entries. Oversized requests remain valid temporary operations. |
| Operator maps | One Context pool jointly budgets explicit matrices, dense/sparse LU, block inverse plans and inverse certificates at 256 MiB/64 entries. Factor accounting includes retained originals, pivots and provider capacity. Sparse fill admission is not a hard peak-RSS bound. Keys weakly track maps and execution contexts. A solve-only request need not retain a full matrix. Evaluation-local shared operands are released after their last use. Temporary GMRES bases have a separate approximately 96 MiB cap. |
| Eigenplans | One Context retains at most 64 entries within 16 MiB, with weak input keys. Local/block numerical eigenvectors are shared by physical output views; cached results do not create Context ownership cycles. Full output lists still scale with Hilbert dimension. |
| Propagation | Integration stages, Krylov/Arnoldi work, polynomial terms and matrix batches remain temporary. Existing sparse, harmonic, spectral and contracting-amplitude checks are retained on CPU/CUDA. |
| Python callbacks | A Native foreign holder owns one Python reference. GC-visible Native roots anchor the unique holder view, so self-capturing callbacks and adapter metadata can be collected even with shared DAGs. |

Metadata byte counts are estimates of retained payloads, not allocator totals.
RSS also includes the interpreter, loaded libraries, declared model arrays,
allocator reserves and Runtime workspace. The old spectral-propagation
shortcut's FP64 2,048-coordinate policy and its FP32 guards remain separate
from the new complete `eig`/`eigh` interface and its dense memory boundary.

An independently owning cache must account for the payload it keeps alive even
if another pool evicts the same preparation. Charges may therefore conservatively
overlap across pools; a pool deduplicates its shared Kernel owners. Reverse
growth notifications retain only weak subscriptions and run within the existing
Runtime transaction. Mathematical proof storage maintains an atomic byte count
without acquiring Runtime locks from inside proof locks. Temporary action scratch
is excluded from long-lived cache charges. Eviction releases cache ownership,
while a caller's live execution handle remains valid.

Raw Dynamics, its bound language view, direct evolution and evolution-map
preparation use the same bounded Native binding. They therefore reuse the same
resolved expression identities and compatible model plans. The prepared model
also retains its immutable component permutations and successful restricted
Kernels within their existing numerical budgets. No public prepare object or
fast-mode parameter is required.

### Runtime and ABI

CPU uses LP64 BLAS/LAPACK and Eigen; CUDA supplies cuBLAS,
cuSPARSE, cuSOLVER and native kernels through `cpp/runtime/`.
CMake watches and hashes the normalized contents of
`cpp/runtime/runtime.hpp` and `cpp/runtime/transaction.hpp`. Both normalized
headers participate in the fingerprint; Python ABI3 does not validate this ABI.
The Windows optional `hilbera-cuda` wheel still supplies only `_cuda` and
its DLL loader; `_core` owns all mathematics, proofs, plans and shared solvers. Both extensions use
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
ID without changing the draws assigned to either history.

Pure Native analysis and execution release the GIL at coarse binding boundaries.
Python coefficient, RNG and external Backend calls reacquire it; exceptions
propagate without consuming replacement draws. Native roots and Runtime owners
stay alive for the complete call. Known source and target Runtime locks are
acquired in one total order, including two-way precision/device transfer.
Same-Runtime callbacks can inspect other expressions recursively. Restarting
an already executing prepared propagator retains its existing rejection rule.
An arbitrary callback can discover another Runtime not known at entry; if an
inverse-order acquisition is contended, it raises a recoverable cross-Runtime
conflict instead of deadlocking. No new worker pool or scheduling API is added.
An already held transaction is recognized per thread. Logical recursion keeps
the outer platform mutex held throughout, while inner kernels avoid reacquiring
it. Distinct Runtime objects still have independent locks; callback-discovered
inverse acquisitions retain the same nonblocking conflict rule.

Numerical breakpoints preserve the ongoing conditional trajectory and its
joint survival threshold. They do not initialize an independent event clock or
consume a replacement random draw. Absolute time, declared channel order and
the original interval's recording semantics continue across segments.

## Adding Features

Add a symbolic operation where its spaces and meaning can be checked. Add a
numerical implementation in Native structure/execution or existing propagation
modules. Keep Runtime numerical and bindings language-specific. Test common solver semantics against the native CPU and
optional CUDA/QuTiP backends; keep tests of adapter behavior separate. Counters, optical routing, detector
gates, data acquisition and repeated attempts remain in the caller's model
and experiment code, even when those models motivate a new general operation.
