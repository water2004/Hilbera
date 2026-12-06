# Architecture

Hilbera implements finite-dimensional quantum mechanics. A model supplies
the spaces, Hamiltonian terms, collapse decomposition, and instruments. The
caller supplies time intervals and decides what to do with a measurement
result. A new experiment should compose these parts using ordinary Python.

## Modules and Dependencies

| Module | Owns | Depends on inside Hilbera |
| --- | --- | --- |
| `algebra/expression.py` | Typed symbolic nodes | Space types for annotation only |
| `algebra/linear.py` | Kets, bras, maps, scalar expressions and algebra | Expressions |
| `algebra/spaces.py` | Primitive spaces, composites, bases and explicit space maps | Linear maps |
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

## Linear Density Maps

`evolution_map` and `instrument_map` return linear maps on operators.
Compose with `@`; an outcome's output is an unnormalized operator and its
trace is the outcome probability on a unit-trace input. These maps can be
added, subtracted or used in a linear solve without interpreting the result
as a normalized density. Subtraction is ordinary linear algebra, not a
guarantee that the difference is positive. An explicitly selected no-jump
branch omits recycling in named terms but keeps all loss terms. User code
chooses which histories to retain, what constitutes success, and when to
normalize. `OperatorSpace` can declare an ordered, invariant direct-sum
layout; the backend checks generator leakage before using it.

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
The native adapter remains a reference and supports a small constant-generator
fast path useful for explicitly lifted local dynamics. NumPy/SciPy coordinates
are shared implementation machinery, not the public representation of an
operator. Explicit lifts and permutations remain in the expression graph.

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
