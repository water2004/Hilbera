# Developing Hilbera

- Keep this repository a library. Experiment scripts, hardware configuration,
  data, and experiment results belong outside it.
- Define new physics with spaces, operators, generators, and instruments
  first. Add a core operation only when a general mathematical operation is
  missing. No detector, counting, feedback, or protocol execution APIs.
- Preserve physical space identity and map direction. Product and sum order
  are numerical coordinates, not physical identities. A declared context may
  determine an identity extension in a tensor product or a zero extension in
  a direct sum. Require explicit mathematical endpoints or sector inclusions
  for genuine ambiguity. Keep deterministic and sampled evolution separate;
  never replace a mixed state with a sampled ket.
- Keep algebra independent of numerical libraries and solvers. Backend
  adapters consume the model; model code must not consume backend objects.
  Read [the architecture](docs/architecture.md) before crossing module layers.
- Treat runtime, device, precision and RNG state as numerical concerns.
  Resolve explicit settings before resident inputs and defaults. Keep
  resident values in place unless the caller chooses a different environment;
  move or cast without normalizing, and never silently fall back.
- Keep symbolic scalar evaluation and the propagation loop native on CPU and
  CUDA. Ordinary calls prepare automatically. Use the shared scalar program
  and proved structure instead of backend-specific physics rules.
- Preserve map operands, evolution intervals, and selected collapse channels
  in symbolic form. Space/layout binding is mathematical; execution prepares
  automatically. Apply heterogeneous stages in order without materializing a
  superoperator. Keep unnormalized branch weights and never drop coherences
  to make two layouts agree.
- Reuse resolved tensor support and the same linear density action for
  deterministic endpoints and maps. Preserve structure-based shortcuts
  only where their mathematical conditions are verified; leave room for
  direct, sparse, and bounded reusable factorizations. A performance comparison
  must include CUDA synchronization and an error check at the same endpoint.
- Lower Hilbert-space actions once for use by algebra, dynamics and Kraus
  operations. Do not materialize a dense joint operator to rediscover its
  sparsity or inspect a device array for zeros. Keep bounded dense algorithms
  where they are useful and report first-use preparation separately.
- Factor a no-jump propagator only from the proved drift structure. Keep
  one joint survival threshold and the original ordered collapse channels;
  local waiting factors do not justify independent jump sampling.
- Keep generic integration, exponential and harmonic algorithms in
  `cpp/propagation/`; quantum dynamics uses them on both CPU and CUDA.
  Keep solver policy out of the Runtime and numerical algorithms out of the
  nanobind wrappers. Bind using native enum names.
- CPU builds require LP64 OpenBLAS with LAPACK. Fail on a missing or
  incompatible dependency rather than shipping a slower build variant.
- Select Intel oneMKL automatically on Windows or Linux Intel x86-64;
  other CPUs use OpenBLAS. Keep BLAS choice out of the physics API and
  keep both providers LP64. Install oneMKL from its runtime wheel.
- Treat the BLAS thread limit as process policy. Never change the process
  environment or another library's thread limit. Keep the Windows OpenBLAS
  pool lazy and scope oneMKL's thread override to Hilbera's calls.
- Build the Windows CUDA companion from the same revision and MSVC toolchain
  as the CPU wheel. Keep it optional and load NVIDIA DLLs from the installed
  runtime wheels only when CUDA is selected. Audit both wheels for ABI3 and
  test an installed pair; Python ABI3 does not verify the private C++ ABI.
- Keep the public entry point in `hilbera/__init__.py`. Internal modules
  import from the owning module, not from the public entry point. Do not add
  compatibility modules for internal layout changes.
- Add focused analytic or physical contract tests where behavior changes.
  Test both precisions and use CUDA where enabled; use QuTiP as an independent
  reference. Run `python -m pytest` before submitting. Keep local artifacts,
  performance scripts and experimental data outside the repository.
