# Architecture

Hilbera implements finite-dimensional quantum mechanics. A model supplies
the spaces, Hamiltonian terms, collapse decomposition, and instruments. The
caller supplies time intervals and decides what to do with a measurement
result. A new experiment should compose these parts using ordinary Python.

## Modules and Dependencies

| Module | Owns | Depends on inside Hilbera |
| --- | --- | --- |
| `algebra/expression.py` | Typed symbolic nodes | Space types for annotation only |
| `algebra/linear.py` | Kets, bras, maps, scalar expressions and algebra | Expressions and contextual placement for mismatched endpoints |
| `algebra/spaces.py` | Primitive spaces, composites, bases, tensor traversal and explicit space maps | Linear maps |
| `algebra/placement.py` | Space placement and active tensor support analysis | Spaces and expressions |
| `algebra/states.py` | Density designation and structural positivity | Linear maps |
| `numerics/coordinates.py` | Coordinate import, expression lowering and inspection | Algebra |
| `numerics/fourier.py`, `lindblad.py` | Exact structural Fourier analysis, Hamiltonian validation, and shared numerical collapse channels | Algebra and coordinates |
| `numerics/states.py`, `subsystems.py` | State validation, expectations, density diagnostics and partial trace | Algebra and coordinates |
| `numerics/operator_space.py` | Full and blocked operator coordinates, tensor blocks and Kraus action | Spaces and coordinates |
| `maps.py` | Operator-map expressions, layout binding, preparation and explicit coordinate solves | Algebra, instruments, numerical coordinates, and prepared density flows |
| `dynamics/model.py` | Coherent terms and individual Lindblad terms | Algebra |
| `dynamics/backend.py`, `preparation.py` | Backend contract, binding, channel selection and reuse of prepared generators and flows | Dynamics model, layouts and built-in adapter factories |
| `backends/` | Solver-library conversion and propagation algorithms | Backend contract, bound model and numerical analysis |
| `dynamics/evolution.py` | Public evolution, time boundaries and normalized state checks | Preparation, maps and numerical states |
| `measurement/instrument.py` | Typed groups of Kraus operators and optional refinement | Algebra |
| `measurement/operations.py` | Completeness, probabilities, conditional states and sampling | Instrument and numerical states |

There is no runtime dependency from algebra to numerical code. Measurement
does not import evolution. The root `__init__.py` collects the public names;
internal imports target the defining module. Backend libraries load only when
that adapter is selected. Expression opcodes, the sparse lowering cache,
coordinate validators and solver objects are implementation details.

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
selected operator space, including cancellations between Kraus terms.

`map.matrix()` explicitly constructs the coordinate matrix.
`map.solve(rhs)` uses the right-hand side to infer the source when the
endpoint relation permits it. For ambiguous relations, such as an
unbound destructive operation, the caller supplies the source. Explicit
materialization and solves can reuse combined endpoint matrices and LU
factorizations. A full local map can act on joint operator blocks indexed
by spectator pairs, preserving their coherences; a reduced block layout
does not define an action on discarded coordinates.

`harmonic(omega)` is the scalar coefficient `exp(i * omega * t)`. At a
boundary, `at_time` fixes timed scalars while retaining the operator
expression. A model may use these to specify a unitary change of coordinates, but is
responsible for transforming the state, Hamiltonian, and collapse terms.
There is no coordinate-frame variant of the evolution API.

## Numerical Boundary

`Backend(name, prepare)` receives bound `Dynamics`, including the original
collapse decomposition in its declared order. The prepared adapter supplies
`coherent` for ket endpoints, `once` for sampled endpoints, and
`operator_flow(layout, silent)` for linear density propagation. Here
`silent` contains selected collapse indices in that decomposition. A density
flow applies to column-stacked operators without normalization and can
materialize its action on request. Adapters support full layouts; blocked
layouts may be rejected. Ket and sampled endpoints use absolute start and
stop; density flows use absolute start and relative duration. The public
front end keeps solver objects and coordinate formats out of physical models.

Both adapters share Hamiltonian validation, operator lowering, and collapse
ordering. Ordinary deterministic density evolution and operator maps use
the same prepared flow. QuTiP is the default for full layouts and reuses
its prepared solver objects. For a mixed trajectory it uses the coherent
Liouvillian and original collapse operators to propagate one conditional
density. Native also supports invariant blocks and chooses between
matrix-free integration for expensive full generators and sparse
Liouville-space propagation when its structural estimate is favorable.
Constant propagators, sparse exponential actions, verified harmonic
feed-forward blocks and ordinary error-controlled integration remain
distinct numerical algorithms.

For proven common spectators, Native groups ket amplitudes or pairs of
density indices into columns and propagates the active part in batch.
Joint interactions retain their joint generator. Finite Fourier modes
come from declared operations, including direct sums, powers and tensor
lifts. The solver does not estimate a spectrum from an opaque callback.
The sampled Native solver can reuse independent constant or periodic
no-jump components when their numerical conditions are met.

The evolution layer splits at caller-supplied absolute breakpoints and checks
the returned state on every segment. Its trace/norm and Hermiticity correction
is limited to numerical drift. It does not hide arbitrary invalid states or
project an evolved density onto the positive cone. The state layer validates
an external density's positivity on first use and caches that check for the
immutable state. Results of known state maps skip repeated eigensolves;
`density_diagnostics` is the explicit way to inspect numerical positivity.

When a trajectory is split at a breakpoint, the next numerical segment starts
from the sampled conditional state. Reinitializing the survival threshold at
that boundary uses the memorylessness of the exponential threshold; the
distribution is unchanged, although a seeded realization can differ with a
different partition or backend.

## Adding Features

Add a symbolic operation where its spaces and meaning can be checked. Add a
numerical implementation in lowering, state operations or an adapter as
appropriate. Test common solver semantics against both built-in backends and
keep tests of adapter behavior separate. Counters, optical routing, detector
gates, data acquisition and repeated attempts remain in the caller's model
and experiment code, even when those models motivate a new general operation.
