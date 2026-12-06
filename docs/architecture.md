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
| `numerics/execution.py` | Runtime selection, precision and continuing random stream | Lazy native runtime factories |
| `numerics/coordinates.py`, `lowering.py` | Coordinate import/export, typed expression evaluation and storage ownership | Algebra and execution |
| `numerics/fourier.py` | Separate scalar coefficients from constant terms; retain exact frequencies | Algebra |
| `numerics/states.py`, `subsystems.py` | State validation, expectations, density diagnostics and partial trace | Algebra and coordinates |
| `numerics/operator_space.py` | Full and blocked coordinates, tensor permutation of operator columns | Spaces and execution |
| `maps.py` | Operator-map expressions, layout binding, preparation and explicit coordinate solves | Algebra, instruments, numerical coordinates, and prepared density flows |
| `dynamics/model.py` | Coherent terms and individual Lindblad terms | Algebra |
| `dynamics/backend.py`, `preparation.py` | Backend contract, binding, channel selection and reuse of prepared generators and flows | Dynamics model, layouts and built-in adapter factories |
| `backends/` | Native solver preparation, structure-based representations and the QuTiP adapter | Backend contract, bound model and numerical analysis |
| `cpp/` | Runtime array operations, CPU/CUDA storage, native integration, propagation and sampling | nanobind, Eigen or optional CUDA libraries |
| `dynamics/evolution.py` | Public evolution, time boundaries and normalized state checks | Preparation, maps and numerical states |
| `measurement/instrument.py` | Typed groups of Kraus operators and optional refinement | Algebra |
| `measurement/operations.py` | Completeness, probabilities, conditional states and sampling | Instrument and numerical states |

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
Arithmetic branches must agree on input and output layouts. A difference
of maps need not be positive. A no-jump selection keeps loss and omits only
the selected recycling terms.

The Hilbert endpoints, numerical layouts, and executable preparations are
separate. `source`, `target`, `source_layout`, and `target_layout` do not
lower operators or construct solvers. An `OperatorSpace` may specify an
ordered direct-sum partition; its numeric indices are generated only when
needed. `compile(map, space=...)` attaches reusable actions. Kraus actions
use their operators directly, and evolution actions use the backend's
linear density flow. A declared blocked layout is validated on the entire
selected operator space, including cancellations between Kraus terms. Local
Kraus actions group spectator indices instead of constructing tensor products
with spectator identities, including when the output loses a tensor factor.

`map.matrix()` explicitly constructs the coordinate matrix.
`map.solve(rhs)` uses the right-hand side to infer the source when the
endpoint relation permits it. For ambiguous relations, such as an
unbound destructive operation, the caller supplies the source. Explicit
materialization and solves can reuse combined endpoint matrices and LU
factorizations on the selected device. A full local map can act on joint operator blocks indexed
by spectator pairs, preserving their coherences; a reduced block layout
does not define an action on discarded coordinates.

The symbolic time `t` is absolute and in microseconds. Scalar arithmetic
and elementary functions share one register program. `harmonic(omega)`
lowers to `exp(1j * omega * t)`. Fourier analysis recognizes declared affine
phases, then combines modes through supported algebra, including direct sums
and integer operator powers. It never samples a Python callback to infer a
spectrum. At a boundary, `at_time` fixes scalars while retaining the operator
expression. A change of coordinates in a physical model must transform the
state, Hamiltonian and collapse terms consistently.

## Numerical Boundary

`configure` selects the process's default backend, device, precision and
random stream. Symbolic models can be reused unchanged. Numerical leaves retain
their owner and dtype. All CUDA arrays, indices and prepared operators belong
to the runtime's stream; an incompatible owner is an error. Use `transfer`
for explicit migration and `matrix` for host export. QuTiP uses the same
FP64 host coordinates and converts them at its solver boundary only. CPU
and CUDA storage and arithmetic are complex64 or complex128 as selected.
Absolute time, scalar registers, and probability control use double precision.

Ordinary calls bind and prepare automatically, caching by model, Hilbert
space, execution and layout. Explicitly compiled dynamics pins its
environment; a symbolic map can be prepared in a new environment unless its
terms pin one. A prepared dynamics supplies `coherent` for ket endpoints,
`once` for sampled endpoints, and `operator_flow(layout, silent)` for linear
density propagation. The density action is shared by evolution and maps.
`silent` contains indices in the original collapse list: it removes
recycling only. Endpoint caches are separate from preparation; they include
absolute phase and solver options where necessary. Opaque callbacks can
change their result at the same time, so cache only their preparation,
never the endpoint or a factorization derived from it. A constant generator
and an exactly separated feed-forward block can cache by duration alone.

The C++ solver integrates matrices or vectors using adaptive
Dormand–Prince steps. The scalar VM is native, with shared registers for
common coefficient expressions. CPU can call a user-supplied opaque scalar
function; CUDA rejects it. Known finite modes enable proved diagonal
propagation, bounded dense propagators, sparse exponential actions, checked
feed-forward blocks and periodic reuse. The no-jump amplitude flow can reuse
closed-sector structure while sampling from the original channels. Sparse
preparations inspect constant operator coefficients once and assemble only the
supported density coordinates. Constant blocked dynamics can propagate
occupied, closed Hamiltonian sectors without integrating the unused ones;
this requires exactly zero weight in the other sectors. Eigen executes CPU
linear algebra, optionally linked to BLAS/LAPACK; CUDA uses cuBLAS, cuSPARSE,
cuSOLVER and custom kernels, sharing the integrator and trajectory algorithm
with CPU. Larger or dense time-dependent generators use matrix-free
commutator and Kraus products. Blocked dynamics checks for leakage before or
during propagation; a small nonzero cross-block element does not make a
layout invariant. QuTiP supports full layouts only.

A stiff, constant FP64 sparse density generator can additionally prepare an
eigenbasis, up to 2,048 active coordinates, with LAPACK or CUDA 13.2+.
The shortcut checks the eigenvector and inverse residuals against the original
operator. For a few input columns it weights each mode's residual by its
amplitude and decay; a poorly conditioned or insufficiently accurate candidate
uses the general sparse flow on the same device. Two recent factorizations
are retained independently of the input state and elapsed time. No spectral
cache is built at `compile` time. The FP32 path uses the sparse flow directly.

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
