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
| `algebra/spaces.py` | Primitive spaces, composites, bases and explicit space maps | Linear maps |
| `algebra/placement.py` | Deferred operator expressions and structural space placement | Spaces and expressions |
| `algebra/states.py` | Density designation and structural positivity | Linear maps |
| `numerics/coordinates.py` | Coordinate import, expression lowering and inspection | Algebra |
| `numerics/fourier.py` | Lower declared finite harmonics without sampling | Algebra and coordinates |
| `numerics/states.py`, `subsystems.py` | State validation, expectations, density diagnostics and partial trace | Algebra and coordinates |
| `maps.py` | Linear maps on operators, Kraus maps and optional direct-sum operator layouts | Algebra, coordinates and instrument declarations |
| `dynamics/model.py` | Coherent terms and individual Lindblad terms | Algebra |
| `dynamics/backend.py` | Endpoint adapter contract | Dynamics model |
| `backends/` | Solver-library conversion, integration and prepared caches | Dynamics model and numerical coordinates |
| `dynamics/evolution.py` | Public evolution, time boundaries, state/result checks and dispatch | Backend contract, built-in adapters, numerical states |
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
factors nor distributes tensor products over direct sums. It builds symbolic
inclusions, identities and compositions. Kraus probabilities, observables
and both evolution backends consume the same resolved types. A generator
resolves each collapse channel independently.

## Linear Density Maps

`evolution_map`, `kraus_map`, and `instrument_map` return linear maps on
operators. Without a numerical layout, each primitive retains its terms
until application; composition uses the output space of one map as the input
to the next. For example, a destructive field measurement sends only the
surviving matter operator to a subsequent map. Its trace still carries the
outcome probability. Addition and subtraction act on the same input and
require matching output spaces. A difference of maps need not be positive.
An explicitly selected no-jump branch omits recycling in named terms but
keeps their loss. The caller chooses when to normalize.

Use `compile(map, space=...)` to materialize a composed map for repeated
application or a linear solve. An `OperatorSpace` optionally declares the
source coordinate layout; compiled maps check their intermediate layouts.
The backend checks that a blocked density generator does not leak outside
that layout. A full local coordinate map may act on the blocks of a joint
operator indexed by its tensor spectators. A reduced block layout does not
define how to evolve discarded coordinates.

`harmonic(omega)` is the scalar coefficient `exp(i * omega * t)`, and
`at_time` evaluates a time-dependent operator at a boundary. A model may
use these to specify a unitary change of coordinates, but the model is
responsible for transforming the state, Hamiltonian, and collapse terms.
There is no coordinate-frame variant of the evolution API.

## Numerical Boundary

Hilbera checks spaces before calculation and keeps the collapse decomposition
in `Dynamics`. `compile(model, backend=...)` attaches an adapter's prepared
implementation without adding a state or timeline. The adapter factory
receives `Dynamics` and returns an object with `deterministic` and `once`
endpoint methods. Each method receives numerical state coordinates, the
absolute start and stop of one continuous interval, tolerances and an optional
maximum step. `once` also receives a NumPy generator. No solver objects or
event records are part of the result contract. New backends can be supplied
as a `Backend(name, prepare)` without changing model code or registering plugins.

The QuTiP adapter is the default. It keeps prepared operators and solver
instances, flattens coordinates for QuTiP while retaining Hilbera space
identity outside the adapter, and converts endpoints back to coordinates.
Full linear maps use QuTiP by default; explicitly blocked maps use Native.
Native additionally
supports declared invariant blocks, caches constant density propagators,
and integrates exact finite-harmonic feed-forward generators using their
verified structure. Its sampled solver can evolve disconnected no-jump
components independently and reuse periodic linear flows. Other generators
take the error-controlled general path rather than dropping couplings.
For a mixed conditional realization it supplies the coherent Liouvillian
and the original collapse operators to QuTiP, so that QuTiP evolves one
conditional density rather than drawing from a decomposition of the input.
For a shared identity spectator, the Native adapter groups ket amplitudes
into columns and evolves them with the active generator. Its active axes
can be the union of several terms' supports, including at nonadjacent tensor
positions. The columns still describe the joint state.
Joint interactions use the joint generator. Coordinate lowering can apply
a tensor with identity to a small number of vectors without building its
Kronecker matrix.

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
