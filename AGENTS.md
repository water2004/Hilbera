# Developing Hilbera

- Keep this repository a library. Experiment scripts, hardware configuration,
  data, and experiment results belong outside it.
- Define new physics with spaces, operators, generators, and instruments
  first. Add a core operation only when a general mathematical operation is
  missing. No detector, counting, feedback, or protocol execution APIs.
- Preserve space identity and map direction. A declared context may determine
  an identity extension in a tensor product or a zero extension in a direct
  sum. Require explicit maps for ambiguity, changes in factor order, and
  state embeddings. Keep deterministic and sampled evolution separate;
  never replace a mixed state with a sampled ket.
- Keep algebra independent of numerical libraries and solvers. Backend
  adapters consume the model; model code must not consume backend objects.
  Read [the architecture](docs/architecture.md) before crossing module layers.
- Preserve map operands, evolution intervals, and selected collapse channels
  in symbolic form. Space and layout queries only bind types. Preparation
  must not materialize a superoperator; explicit matrix inspection or a
  coordinate solve may. Keep unnormalized branch weights.
- Reuse resolved tensor support and the same linear density action for
  deterministic endpoints and maps. Preserve structure-based shortcuts
  only where their mathematical conditions are verified; leave room for
  direct, sparse, and explicitly materialized algorithms.
- Keep the public entry point in `hilbera/__init__.py`. Internal modules
  import from the owning module, not from the public entry point. Do not add
  compatibility modules for internal layout changes.
- Add focused analytic or physical contract tests where behavior changes.
  Use both backends for shared solver properties and backend-specific tests
  only for adapter behavior. Run `python -m pytest` before submitting.
