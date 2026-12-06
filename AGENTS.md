# Developing Hilbera

- Keep this repository a library. Experiment scripts, hardware configuration,
  data, and experiment results belong outside it.
- Define new physics with spaces, operators, generators, and instruments
  first. Add a core operation only when a general mathematical operation is
  missing. No detector, counting, feedback, or protocol execution APIs.
- Preserve space identity and map direction. Infer a tensor lift only when
  a declared context determines its position and factor order uniquely.
  Require explicit maps for ambiguous factors, changes in factor order,
  and direct-sum embeddings. Keep deterministic and sampled evolution
  separate; never replace a mixed state with a sampled ket.
- Keep algebra independent of numerical libraries and solvers. Backend
  adapters consume the model; model code must not consume backend objects.
  Read [the architecture](docs/architecture.md) before crossing module layers.
- Keep the public entry point in `hilbera/__init__.py`. Internal modules
  import from the owning module, not from the public entry point. Do not add
  compatibility modules for internal layout changes.
- Add focused analytic or physical contract tests where behavior changes.
  Use both backends for shared solver properties and backend-specific tests
  only for adapter behavior. Run `python -m pytest` before submitting.
