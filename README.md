# Hilbera

Hilbera is a Python library for typed, finite-dimensional quantum algebra,
evolution, and measurement. Install this checkout with `python -m pip install .`
and import `hilbera`. Python 3.11 or later is required.

## Hilbert-Space Algebra

`Ket()` creates an unbound ket. `HilbertSpace(g, e)` binds those kets as
an ordered orthonormal basis. A ket carries its space; an operator carries
both source and target. `dag(x)` takes the adjoint, `@` composes maps or forms
inner and outer products, `|` forms a direct sum, and `&` forms a tensor product.
Addition requires matching signatures. Equal dimensions do not make distinct
spaces interchangeable.

Tensor order and grouping matter. Use `A & identity(S)` to act on the first
factor of a product with `S`, and `swap(S, N)` to map `S & N` to `N & S`.
`reorder((A & B) & C, A & (B & C))` changes only grouping. To change order,
specify source leaf indices, for example
`reorder((A & B) & C, C & (A & B), order=(2, 0, 1))`.
Use the explicit `left` and `right` injections of a direct sum to embed its
summands. Hilbera does not insert identities, reorder factors, or infer lifts.

`ket(space, coordinates)` and `operator(entries, source=..., target=...)`
import coordinates without normalizing them. `density(psi)` wraps a ket as
its pure density, and `density(op)` designates a square operator as a density
on its space. `DensityOperator` is an `Operator` subtype: the designation
does not certify physicality. Numerical operations that consume it as a state
check Hermiticity and unit trace. External operators are checked for positive
semidefiniteness on first use. Hilbera's state operations use the positivity
of the mathematical map, rather than diagonalizing each output again. Use
`density_diagnostics(rho)` when a full numerical positivity check is needed.

## Evolution

Build a model from `coherent(H) + dissipator(L)`, adding one `dissipator(L)`
per collapse channel. Use arbitrary operators on the full declared state
space: the assembled Hamiltonian must be Hermitian and in rad/us, and each
collapse operator includes the square root of its rate (rates are in 1/us).
`MHz` converts MHz to rad/us and `ns` converts nanoseconds to microseconds.

```python
import numpy as np
from hilbera import HilbertSpace, Ket, coherent, dag, dissipator, evolve, evolve_once

g, e = Ket(), Ket()
atom = HilbertSpace(g, e)
down = g @ dag(e)
H = 0.5 * (down + dag(down))
L = np.sqrt(0.2) * down
model = coherent(H) + dissipator(L)
rho = evolve(e, model, 1.0)
shot = evolve_once(e, model, 1.0, rng=np.random.default_rng(7))
```

`evolve(state, model, dt)` is deterministic. It accepts a `Ket` or a
`DensityOperator`. With dissipation it returns a `DensityOperator`, treating
a ket as its initial pure density. With coherent dynamics a ket stays a ket,
and a density stays a density. `evolve_once(state, model, dt, rng=...)` draws
one realization of the specified collapse decomposition and returns only its
endpoint. A mixed input stays in the density representation: it is conditioned
on the sampled realization without drawing an initial pure state.

Use `time_coefficient(f) * operator` for a time-dependent operator term.
The callable receives global time in microseconds. Use `start=` to place the
segment on that clock; Hilbera does not advance it between calls. Specify
known interior discontinuities with `breakpoints=(...)` in absolute time, or
end one explicit segment and start another at the discontinuity. For rapid
continuous variations, set `max_step=` in microseconds. Tolerance alone cannot
resolve a feature that the solver never evaluates. The endpoint corrects
small trace/norm and Hermiticity drift; it does not project onto the positive
cone.

QuTiP is the default evolution backend. `compile(model, backend=NATIVE)`
selects the SciPy reference backend for the same model. `compile(model)`
prepares reusable numerical dynamics without specifying a state or time
interval. A prepared model is bound to its backend. Both backends return
Hilbera states and take an explicit NumPy `Generator` for random evolution;
equal seeds need not give identical realizations across backends.

Counting belongs in the caller's model. For example, add a count register as
a tensor factor, update it through the chosen collapse channels, and measure
it at the endpoint. When truncating that register, model overflow explicitly
and preserve the complete collapse decomposition, including transitions at
the cutoff. Dropping them changes the dissipative dynamics.
For a saturated counter, use separate increment and overflow operators whose
`dag(S_up) @ S_up + dag(S_overflow) @ S_overflow` represents the counter
identity. Putting both transitions into a single collapse operator
can introduce cross terms at the overflow boundary.

## Measurement and Inspection

`Instrument({label: (K, ...)})` groups Kraus operators by outcome for one
measurement. All Kraus operators share a source and target, and the sum of
`dag(K) @ K` over all operators and labels must equal the source identity.
Lift local Kraus operators explicitly when measuring a subsystem of a
composite state. `measurement_outcomes(state, instrument)` returns each
label's probability and normalized conditional state (`None` at zero
probability). `measure(state, instrument, rng=...)` draws one outcome and
returns `(label, conditional_state)`.
For a ket input, one Kraus operator for a recorded result returns a ket.
Multiple Kraus operators under the same label return the density of that
unresolved result. If the finer decomposition is intended, use
`instrument.refine()` to measure outcomes labelled `(label, kraus_index)`.

`partial_trace(state, over=...)` returns a reduced `DensityOperator`. Select
the tensor factor or subtree by its unique space or by a tuple path (0 for
left, 1 for right); use a path when a space occurs more than once.
`expectation(state, op)` evaluates an operator on the full state space.
`matrix(expr)` inspects coordinates in the declared bases, or in explicit
`source_basis=` and `target_basis=` overrides for the same spaces.

## Development

Run `python -m pip install -e ".[tests]"` and `python -m pytest`.
See [the architecture](docs/architecture.md) for the backend contract.
Hilbera is distributed under the [MIT License](LICENSE).
