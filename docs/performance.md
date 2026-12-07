# Native performance

### Backend organization check

Compared with `c8b766d` using Windows Release builds, CPython 3.12, one
OpenBLAS thread, and the RTX 2000 Ada. Each case uses FP64, `rtol=1e-9`
and `atol=1e-11`. The two trajectory cases use the same explicit draws
before and after. Times are medians of five warm batches, synchronized
around each batch. Setup and export are outside the warm timing.
Within each backend, the old and new endpoint coordinates are bitwise
equal for all three cases.

| Case | CPU warm, before -> after (ms) | CUDA warm, before -> after (ms) |
| --- | ---: | ---: |
| Two weighted decay maps | 0.0100 -> 0.0102 | 0.266 -> 0.262 |
| Periodically driven four-level trajectory | 0.784 -> 0.781 | 143.4 -> 139.9 |
| 792-dimensional joint trajectory with a collective jump | 0.174 -> 0.164 | 1.542 -> 1.616 |

These are checks of the affected paths, not estimates of hardware speedup.
First-use timings include library initialization and vary between processes.

### Automatic preparation and environment selection

Compared with explicit preparation on `048c3ce`, using matched Windows
Release builds, CPython 3.12, one OpenBLAS thread, and the RTX 2000 Ada.
All cases use FP64, `rtol=1e-9` and `atol=1e-11`. First use includes
model preparation after runtime selection; warm values are medians of
five timed batches, synchronized before and after each batch. Export is
outside the timing. The old and new coordinate arrays were bitwise equal
within each backend for all three cases.

| Model | CPU first, old -> new (ms) | CPU warm (ms) | CUDA first, old -> new (ms) | CUDA warm (ms) |
| --- | ---: | ---: | ---: | ---: |
| Three-level constant decay | 2.36 -> 2.27 | 0.0108 -> 0.0113 | 47.1 -> 47.3 | 0.246 -> 0.223 |
| Two weighted decay maps | 0.76 -> 0.65 | 0.0090 -> 0.0099 | 6.34 -> 2.34 | 0.264 -> 0.262 |
| Driven local open system, 36 joint levels | 6.32 -> 6.49 | 3.99 -> 4.10 | 17.1 -> 17.5 | 12.10 -> 12.18 |

First-use CUDA latency varied between runs. The sub-microsecond CPU
overhead on the smallest warm calls is visible at that scale. These are
same-environment timings; an explicit CPU/GPU switch additionally moves
the live state and needed numerical inputs.

### Original native comparison

These timings compare the Python Native implementation at `f85d9bb` with
the C++ and CUDA implementations on Windows, Python 3.12, an Intel
i7-12700K and an NVIDIA RTX 2000 Ada (CUDA 13.2, driver 596.36). The reference
and default CPU figures use one CPU thread. The same model, initial state,
intervals, basis order and collapse decomposition were used for every
backend. FP64 used `rtol=1e-9`, `atol=1e-11` for adaptive steps. FP32
used its defaults and was checked against the FP64 reference.

The small and dense cases below are the original `3280b44` measurements.
Each warm number is the median of three repeated runs, in milliseconds per
endpoint. The first endpoint includes preparation after selecting the
runtime. Warm calls use the same symbolic model; the timed cases change
the absolute start. Each run includes a final scalar reduction, so the
CUDA numbers include completion, not only kernel submission. Import and
explicit matrix export are outside the timings.

| Model | Python Native FP64 | C++ CPU FP64 | CUDA FP64 | CUDA FP32 |
| --- | ---: | ---: | ---: | ---: |
| Three-level, multi-tone drive and decay | 5.09 | 0.178 | 5.43 | 2.45 |
| Same system, one stochastic trajectory | 8.89 | 0.215 | 29.1 | 5.75 |
| Three-level constant decay, repeated duration | 1.35 | 0.0108 | 0.304 | 0.167 |
| Two composed weighted-map intervals | 1.18 | 0.0082 | 0.284 | 0.161 |
| Local open evolution, 36 joint levels | 0.893 | 0.0718 | 0.223 | 0.224 |
| Three-level harmonic feed-forward block | 0.234 | 0.0199 | 0.640 | 0.346 |
| 48-level sparse decay ladder | 0.867 | 0.218 | 1.12 | 0.739 |
| 192-level dense driven open system | 3,077 | 4,726 | 324 | 3.81 |

The three-level driven system's first FP64 endpoint took 149 ms in the
baseline, 4.97 ms on C++ CPU and 41.4 ms on CUDA. These include preparation;
the small-model warm advantage is on the CPU.

The dense model used seeded complex Gaussian matrices (seed 331): $H$
was symmetrized and scaled by $1/\sqrt{192}$; the independent collapse
matrix by $0.4/\sqrt{192}$. The drive coefficient was
$1+0.5\cos(3.2t)$, the initial state was basis ket 0, and each interval
lasted 0.45 µs. With OpenBLAS 0.3.34, the warm CPU FP64
time was **737 ms with one thread** and **289 ms with four threads**.
FP32 with four BLAS threads took **29.5 ms** and differed from the FP64
reference by $3.76\times10^{-7}$, matching the CUDA FP32 error scale.
The first dense endpoints for Python Native, CPU with one BLAS thread,
CUDA FP64 and CUDA FP32 took 3.40 s, 0.827 s, 0.354 s and 18.6 ms
respectively. The 192-level calculation uses dense Hilbert-space matrices
and matrix-free density integration. One FP64 density is 0.563 MiB; a
fully expanded FP64 superoperator would be 20.25 GiB. Neither native
runtime builds that superoperator in this evolution.

### Error and sampling

The largest FP64 entry difference from the baseline in the deterministic
cases was $1.1\times10^{-10}$. For the dense case it was
$1.25\times10^{-11}$ on both native backends. The dense CUDA FP32
result differed by $3.76\times10^{-7}$, and the high-frequency
feed-forward example differed by $1.18\times10^{-5}$ in FP32.
Long phases and small differences between large energies can need FP64
even when trace and norm are well conserved.

For decay from an excited state with rate 1.1/µs over 0.73 µs, the expected
survival is 0.44798. With 512 trajectories and seed 412, the measured
survival was 230/512 on CPU and 237/512 on CUDA in both precisions.
The QuTiP reference gave 244/512. One standard error is about 0.022
for each sample. These are comparisons of distributions, not of
individual random-number sequences between libraries.

The small models favor CPU because dispatch and scalar synchronization
dominate CUDA time. The dense case favors parallel matrix products and
shows the largest CUDA gain in FP32. Compare the endpoint errors alongside
the timing when choosing between FP32 and FP64. After the structured-action
changes, CPU checks of driven density, one trajectory, constant decay,
weighted maps and local density took about 0.19, 0.22, 0.011, 0.011, and
0.082 ms per warm endpoint respectively. The largest deterministic FP64
entry difference was still $1.1\times10^{-10}$.

### Sparse trajectories and measurement

The FP64 joint space was $36\times72\times3\times3=23{,}328$. It included a
sparse Hamiltonian, two independent local losses, and a collective collapse
operator with two coherent source terms. The field was measured destructively
in an interference basis after each 0.55 µs trajectory. Each node's first
three levels were populated or coupled to the initial state; the run retained
the full declared joint space. A single dense joint operator would use 8.11
GiB. The native runs checked that the joint operator was not lowered densely.

| Runtime | Prepare (ms) | First trajectory + measure (ms) | Warm (ms) | Peak host working set / commit (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Python Native `f85d9bb` | 19.8 | 120.5 | 49.4 | 96 / 76 |
| C++ CPU | 67.8 | 15.8 | 8.8 | 79 / 62 |
| CUDA FP64 | 102.2 | 19.4 | 4.7 | 430 / 637 |

The first trajectory includes preparing the measurement but follows model
preparation. Warm timings are medians of three batches of 100 complete
trajectories and measurements. CUDA was synchronized at the measurement boundaries. Windows
reported 133 MiB dedicated and 78 MiB shared graphics memory at the sampled
boundaries, including runtime overhead. These are not transient VRAM peak
measurements. No Hilbert-space state was exported during the timed batches.
The three measured counts were 135, 39 and 126 out of 300, against expected
probabilities 0.4297, 0.1432 and 0.4270. The conditional interference
probabilities were 0.75 and 0.25 at phase $\pi/3$; at zero phase the dark
port had zero probability. An independent test fixes the jump time and
checks the measured phase of a time-dependent collapse channel.

The existing external two-node NV model provides a second check at the same
Hilbert dimension. This used its calibrated operators and the first recorded
4 ns ZPL detection window, with a constructed single-excitation superposition
as input. It is a check of one stage, not of the full entanglement experiment.
For seeds 3 and 17, propagating and measuring took 1.2/16.2 s in Python
Native, 3.7/3.6 s on C++ CPU, and 0.94/0.93 s on CUDA. The CPU remains slower
for the short no-jump realization. The largest phase-aligned amplitude
difference from the old backend was $2.6\times10^{-13}$. Model preparation
took 0.32, 1.34, and 1.47 s, respectively. Native peak working sets were
164 MiB on CPU and 521 MiB on CUDA; sampled dedicated GPU memory was 133 MiB.

In the external experiment's full first trajectory, a 29.992 µs counting
interval has a 144-dimensional active no-jump generator with 1,112 nonzero
entries. Its ten exact blocks have orders 6, 18 and 36. Before constant
drifts could use the block exponential, the first such interval was still
running after five minutes. With the installed Windows wheel, FP64 and one
BLAS thread, the same experiment completed polarization (ten iterations)
and the first attempt in 42.7 s, without changing its model or timing. The
attempt did not herald. These are an observed stall and an end-to-end smoke
test, not a controlled speedup ratio or a comparison of herald statistics.

With identical initial preparation, timing and seed, two CPU attempts took
61.1 s before safeguarded jump localization and 54.9 s after it. All 22
measurement labels agreed, and the maximum phase-aligned ket difference
over 288 recorded operations was $4.7\times10^{-7}$ in 2-norm. Neither
attempt heralded. A separate marked-emission check compared both
conditional branches of the same 12 ns optical window; the maximum
pre-readout population difference was $7.9\times10^{-12}$.

At that point the six joint counting intervals still cost 35.1 s. For one 6 ns
no-jump interval from the same experimental input, the 23,328-dimensional
amplitude generator had 235,872 nonzero entries. CPU took 4.95 s and an
independent SciPy sparse exponential action took 1.87 s, with normalized
ket distance $2.4\times10^{-14}$. A reference using the two commuting local
no-jump generators took 2.2 ms on this input and agreed with the full
sparse action to $2.3\times10^{-14}$. It applied the local propagators to
all amplitudes of the full joint ket, without splitting the joint collapse
channels.

The production FP64 trajectory now proves the same factorization from the
constant drift. With one CPU BLAS thread and identical environment,
calibration, timing and seed, the same two attempts took 55.0 s on `a7bef11`
and 20.1 s with the product action. Their six 23,328-dimensional ZPL
intervals took 34.9 s and 89 ms respectively, including first preparation.
The warm 12 ns intervals took 3.5 ms and the separate 6 ns no-jump check
took 5.5 ms. All 22 measurement labels agreed; the maximum phase-aligned
ket distance over 288 recorded operations was $4.4\times10^{-12}$.
The marked-emission branch check gave pre-SSRO population differences below
$1.8\times10^{-14}$. The two ordinary attempts did not herald. This is an
algorithm comparison in the same Hilbert space, not a comparison of
different physical models or of independent herald statistics.
Bounding temporary symbolic coordinate caching lowered the host working
sets from 709 and 1,065 MiB without changing the endpoints.

The same product action now detects when the loss of full-support collapse
channels sums to an identity on a record factor. Reusing the disconnected
blocks within each constant local drift avoids turning it into a single dense
exponential. In another paired run of the same two attempts versus `3757442`,
14 PSB gates took 12.93 s before and 4.69 s after, including first use; the
first gate on A took 5.08 s and 0.50 s, and the first gate on B took 2.04 s
and 1.22 s. Total runtime was 20.23 s versus 11.70 s. All 22 measurements
agreed; the maximum phase-aligned ket distance was $4.44\times10^{-7}$.

For a 1.958 us two-tone B pulse at absolute time 4036.152 us, the prepared
waiting drift has a band at 80.58 rad/us. The collapse amplitudes themselves
had a band at 17,933.69 rad/us, which had incorrectly limited the integration
step even though it cancels out of the waiting drift. The measured CPU
endpoint fell from about 26 s to 1.4 s at `rtol=1e-9`, with no change to
absolute jump phases. Starts at the same beat phase agreed in ket 2-norm
to $5.4\times10^{-11}$ after removing a global phase.
Rebasing only the proven periodic drift within its period brought the same
late pulse to 24 ms after preparation, with a same-phase ket distance below
$4\times10^{-13}$. Collapse operators are still evaluated at the original
absolute event time.
For two more pulse inputs taken from the prepared joint trajectory, the
initial period matrices did not pass the endpoint error check. Refining the
period before giving up reduced 1.80 and 2.06 s to 0.48 and 0.046 s, with
phase-aligned ket distances below $6\times10^{-10}$ against direct integration.

### Stiff block regression

The 72-level model has 1,800 active operator coordinates and 33,078 nonzero
generator entries. The input weights in ground, excited and lower singlet
sectors were 0.80, 0.18 and 0.02. No populated sector was skipped. An
independent full 5,184-coordinate SciPy exponential action supplied the
reference at 0.40 and 0.41 µs. All entries below are FP64 with `atol=1e-11`.
Warm times are for 0.40 µs after model and spectral preparation; the error
column is the largest matrix-entry error over the tested endpoints.

| Runtime | Model prepare (s) | First result incl. prepare (s) | Warm `rtol=1e-8` (ms) | Warm `rtol=1e-9` (ms) | Max entry error, `1e-8` / `1e-9` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python Native `f85d9bb`, OpenBLAS ×4 | 0.218 | 6.00 | 8.7 | 8.5 | $1.54\times10^{-12}$ / $1.54\times10^{-12}$ |
| C++ CPU `3280b44`, default | 0.077 | 60.06 | 59,980 | 77,340 | $5.30\times10^{-8}$ / $2.04\times10^{-8}$ |
| C++ CPU, historical Eigen-only build | 0.061 | 43.28 | 15.7 | 10.3 | $4.52\times10^{-13}$ / $4.52\times10^{-13}$ |
| C++ CPU, OpenBLAS ×4 | 0.066 | 5.19 | 7.6 | 7.5 | $6.73\times10^{-13}$ / $6.73\times10^{-13}$ |
| CUDA | 0.075 | 5.50 | 2.7 | 1.6 | $9.59\times10^{-13}$ / $9.59\times10^{-13}$ |

The prior default C++ path rejected its scaled Taylor work budget and ran an
explicit stepper even for this constant generator. Its large imaginary
frequencies and decay scales forced many steps. The previous optional CPU
and CUDA eigenbases accelerated the `1e-8` case but failed their acceptance
bound at `1e-9`. The new check uses the actual projection residuals, their
decay and final phase error. Preparing the reusable eigenbasis took 43.2 s
in the older Eigen-only build, 5.11 s with four OpenBLAS threads and 5.43 s
on CUDA. Native CPU builds now require OpenBLAS with LAPACK. The small warm
timings do not include preparation.

When the eigenbasis is rejected or not available, the constant sparse
action no longer falls back to explicit RK. The restarted Arnoldi route
was checked on an exactly defective generator and forced on the full
1,800-coordinate problem at `rtol=1e-9`. It took 15.1 s on CPU and 21.1 s
on CUDA, versus 77.3 s and about 63 s for their previous RK paths, with
packed-coordinate maximum errors below $3\times10^{-13}$. For comparison,
SciPy `expm_multiply` took 12.0 s on the same compressed CSR matrix. The
Arnoldi route does not assume diagonalizability, but it is still slow for a
wide spectral band. Reusing an accepted eigenbasis can be worthwhile for
repeated endpoints; that speedup does not apply to the general case.

### Windows CUDA wheel check

The CUDA 13.2.51 Toolkit build and the installed Windows companion ran on
the same RTX 2000 Ada (driver 596.36), in separate CPython 3.12 processes.
For the wheel, the Toolkit search variables and PATH entries were removed;
the loaded NVIDIA math DLLs were verified against the installed pip wheels.
Measurements include CUDA synchronization and use FP64 in both builds.

| Operation | Toolkit build | Installed wheel |
| --- | ---: | ---: |
| Initialize CUDA | 173 ms | 224 ms |
| Prepare 23,328-dimensional sparse trajectory | 119 ms | 107 ms |
| First trajectory and destructive measure | 18.6 ms | 18.5 ms |
| Repeat trajectory and measure, 3 batches of 100 (median per shot) | 5.24 ms | 5.31 ms |
| Prepare stiff 1,800-coordinate eigenbasis | 6.00 s | 5.87 s |
| Warm spectral action, `rtol=1e-8` | 1.11 ms | 1.12 ms |
| Arnoldi action, `rtol=1e-9` | 20.68 s | 21.59 s |

The trajectories gave the same seeded counts and ideal conditional path
probabilities of 0.75 and 0.25, without allocating a full joint matrix.
Sampled dedicated GPU memory was 133 MiB in both processes. On the saved
CSR stiff input at 0.40 µs, both runs agreed with the independent reference
to $9.46\times10^{-13}$ at `rtol=1e-8`. At `1e-9` neither eigenbasis passed
the residual bound on this input; Arnoldi reduced the maximum packed-entry
error to $2.19\times10^{-13}$ in both cases. The runtime library choice did
not change the propagation algorithms or the acceptance criterion.

### OpenBLAS thread limits

These runs use the Windows CPU wheel at `8102803` (OpenBLAS 0.3.34) on the
same i7-12700K, with no startup thread environment override. The default
limit was 20 logical CPUs. The other runs set the limit through
`configure(cpu_threads=...)`. The four workloads above use the same physical
inputs, FP64, `rtol=1e-9` and `atol=1e-11` at every limit.

| Workload (first / warm) | Default (20) | 1 thread | 4 threads |
| --- | ---: | ---: | ---: |
| Driven density, 3 levels (ms) | 2.73 / 0.190 | 4.64 / 0.204 | 3.06 / 0.182 |
| Driven density, 192 levels (ms) | 1321 / 775 | 2319 / 1817 | 1272 / 912 |
| Sparse trajectory and measurement, 23,328 levels (ms) | 12.0 / 6.33 | 12.4 / 6.22 | 12.6 / 6.18 |
| Stiff block, 1,800 coordinates (s / ms) | 6.92 / 9.05 | 9.97 / 8.15 | 6.37 / 6.11 |

Dense first endpoints include model preparation; sparse trajectory preparation
is separate (68, 82 and 79 ms, respectively). The stiff block's first times
include model and eigenbasis preparation; its warm endpoint is at 0.40 us.
At 0.41 us its warm times were 8.38, 9.02 and 11.42 ms. The largest entry
errors against the references were $1.1\times10^{-10}$ (three-level),
$1.25\times10^{-11}$ (dense), and $7.83\times10^{-13}$ (stiff). All three
trajectory samples gave the same counts with the same seed (135, 39, 126).

Threads helped the dense workload and eigenbasis preparation. They made
little difference for the small system or sparse trajectories.

### Windows BLAS startup

In a clean CPython 3.12 process with no thread environment overrides,
the first numerical call was `configure(cpu_threads=1)`. Counts are total
process threads. Private commit and working set are distinct: working set
just after configuration was about 23 MiB for both wheels.

| Windows wheel | Threads before / after configuration | Private commit after configuration | Private commit after first LAPACK |
| --- | ---: | ---: | ---: |
| Upstream eager pool (`8102803`) | 4 / 23 | 2451.4 MiB | 2579.6 MiB |
| Bundled lazy pool | 4 / 4 | 13.9 MiB | 142.1 MiB |

The eager build created 19 workers with about 128 MiB of committed scratch
per worker before the thread limit could be set. The lazy build still uses
scratch on the calling thread when it runs LAPACK. Increasing the limit to
two started one worker at the first parallel matrix product. NumPy's and
SciPy's separate OpenBLAS pools kept their original settings.

The 1,800-coordinate stiff reference also passed with the lazy-pool build:
FP64, four threads, `rtol=1e-9`, 4.00 s for spectral preparation and 5.78 ms
for the 0.40 us endpoint, with a maximum coordinate error of
$6.33\times10^{-13}$.
