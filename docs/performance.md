# Native performance

## Stable factors, structured preconditioning and advanced propagation

This study starts from the actual unmerged `c6e85a5` branch and ends at numerical
source `83b38ec`. The final Linux CPU extension SHA256 is
`95e0bfdee3713b5eb51cf9e72219e6240b39194f079dbc8f10bf6d03bab1b9db`.
The complete local suite reports **1012 passed, 120 skipped**. No CI, CUDA build,
main merge, tag, release or JIT was used. Windows, oneMKL hardware and CUDA remain
unverified in this study. No new numerical dependency was introduced.

Detailed contracts, complete tables, primary sources and unsupported cases are in
[stable factorization](stable-factorization-study.cn.md),
[preconditioned solvers](preconditioned-solvers-study.cn.md) and
[advanced propagation](advanced-propagation-study.cn.md). Each measurement records
its actual binary and relevant source snapshot; intermediate integration binaries
are not relabeled as the final build. The following results are mathematical
representatives, not a run of unavailable NV experiment code.

### Complete outer-factor execution

All comparisons use one Runtime thread and one BLAS thread, with fresh processes
on the same pinned CPU. The full 3×128 solve includes preparation and original
Frobenius residual validation; the hot value is the median of 15 calls.

| Outer terms | FP64 first ms, baseline → current | FP64 hot ms, baseline → current | FP32 hot ms, baseline → current |
|---:|---:|---:|---:|
| 2 | 0.911 → 0.778 | 0.219 → 0.084 | 0.218 → 0.086 |
| 8 | 1.510 → 0.875 | 0.690 → 0.136 | 0.676 → 0.128 |
| 16 | 4.111 → 1.041 | 2.784 → 0.175 | 1.710 → 0.164 |
| 32 | 6.311 → 2.625 | 5.064 → 0.492 | 5.050 → 0.275 |
| 64 | 19.706 → 3.970 | 17.270 → 0.639 | 17.870 → 0.541 |

The 64-term point improves by 27.0× / 33.0× while its independent solution error
remains 3.26e-16 / 2.60e-7. Neither version materializes the spectator density.
The improvement comes from immutable norm reuse, preparation outside Gram cross
loops and exact single-product norm factorization; it is not a faster GEMM claim.
A separately timed 128×64 Gram GEMM remains about 89 µs in both builds.
Result storage, term count and map-cache size are unchanged. FP64 process RSS at
64 terms is 57.11→56.90 MiB, so this point does not establish a large memory saving.
The actual scan and its raw P10–P90 ranges are shown below.

![Outer-factor complete solve scaling](figures/stable-factorization-terms.png)

Unresolvable Gram self-contractions can now use economy QR and a small core,
with final-object numerical allowances. A 1537×1027 FP64 two-term cancellation
formerly declined at the 8 MiB fallback limit; it now prepares in 0.642 ms,
reuses in 0.560 µs, retains 82,328 B and has measured squared-norm relative error
4.92e-11. A 1040² FP32 16-term case similarly changes from a budget failure to
3.296 ms preparation, 0.701 µs reuse and 1.10e-7 actual error. Its conservative
norm allowance is much larger than that observed error; it is not an exact or
interval rank certificate. No component is truncated.

No-jump mixed states now retain exact outer factors and unnormalized weight.
For the two-term 128-level example, FP64 hot time is 0.966→0.450 ms and FP32 is
0.653→0.216 ms; output storage falls from 16,384 to 256 elements. At 48 levels,
hot times instead rise from 0.104→0.185 ms and 0.083→0.144 ms, while output storage
falls from 2304 to 96 elements. The fixed preparation cost and structural benefit
must both be reported. FP32 still prepares two full operator matrices; existing
Context counters are not a complete Runtime allocation profiler.

### Preconditioned complete equations and sparse RHS refinement

The complete nonnormal equation includes its recycling term throughout.
Preconditioning uses the exact full-domain Sylvester perturbation certificate;
the result is never accepted from a preconditioned residual alone.

| Hilbert dimension / precision | First ms, baseline → current | Hot ms, baseline → current | Map cache KiB, baseline → current |
|---|---:|---:|---:|
| 16 / FP64 | 25.684 → 3.695 | 0.179 → 0.372 | 6145.1 → 24.5 |
| 32 / FP64 | 501.785 → 12.873 | 2.399 → 1.301 | 98308.1 → 96.5 |
| 48 / FP64 | 2655.419 → 31.080 | 13.446 → 3.350 | 248841.1 → 216.5 |
| 64 / FP64 | budget refusal → 57.372 | — → 6.948 | — → 384.5 |
| 32×4 spectator / FP64 | 648.727 → 31.101 | 12.178 → 19.155 | 98308.1 → 96.5 |

FP64 actual solution errors remain 4.56e-16–2.22e-15. At 48 levels, peak process
RSS is 528.21→43.21 MiB, distinct from retained cache occupancy. Small systems
and multi-RHS hot throughput do not uniformly improve: factors are shared but
Krylov bases remain per RHS. Block Krylov and batched Sylvester are still future
work. A regression also exposed a prior maximum-entry residual loophole:
atol=0.1 accepted a complete Frobenius residual of 0.27405. Original-map rechecks
now use the complete Frobenius contract for structured and iterative paths and
general arrays with explicit tolerances. The default pure dense direct fallback
retains Runtime LU's original-coefficient backward-error validation.

For the same n1024 high-fill sparse graph and 16 RHS, correcting only columns
that fail the unchanged componentwise backward threshold reduces hot time from
32.928→22.281 ms in FP64 and 25.330→14.680 ms in FP32. Actual errors change from
1.24e-16→7.16e-16 and 6.68e-8→3.48e-7 because already acceptable columns no longer
receive redundant extra refinement. This is equal acceptance criteria, not equal
actual error. No extra residual slab is allocated.
External SuperLU is faster for this RHS batch but does not yet share Hilbera's
factor validation contract; it remains a measured research candidate, not a new
production dependency. PARDISO has no local timing evidence.

### Triangular exponentials and matched-error stiff propagation

The shared triangular kernel improves 128-dimensional FP64 Jordan, near-cluster
and stiff hot exponentials from 3.271/3.705/6.182 ms to 2.212/2.844/4.534 ms.
At n64 FP32 stiff, cost is almost unchanged (0.420→0.415 ms), while actual
triangular error falls from 6.51e-6 to 1.68e-8. A complete Schur transformation
still has its own preparation, roundoff and double-transform costs. Fixed-time
full propagator caching remains faster, so general Schur is not forced as default.

For n16, stiffness 1e6 and a nonharmonic drive, all timings include the complete
Native endpoint, stages, linear solves, residuals and callback costs:

| Path | Requested rtol / atol | First s | Hot s | Actual relative error |
|---|---|---:|---:|---:|
| Baseline explicit | 1e-6 / 1e-9 | 3.5173 | 3.3569 | 3.1259e-9 |
| TR-BDF2, fresh LU every stage, research variant | 3e-11 / 3e-14 | 3.5059 | 3.6141 | 3.6442e-9 |
| TR-BDF2, frozen LU + shared FGMRES | 3e-11 / 3e-14 | 2.8200 | 2.7854 | 3.6434e-9 |

The final production path gains 1.21× against explicit and 1.30× against fresh LU
at comparable observed amplitude error. Both implicit cases accept 37,534 steps
and reject three; reuse reduces LU count from 225,222 to 75,199 while increasing
matrix actions and workspace. A same-nominal-tolerance candidate is much faster
but has 3.76e-6 error and is not an equal-accuracy speedup. Survival-weight errors
also differ (2.75e-16 explicit versus 1.80e-11 implicit) and are reported separately.
Intermediate-stiffness examples can be much slower with this second-order method;
those failed candidates led to a conservative dimension/precision cost gate.
No implicit random-event path or general recycling density integration is claimed.

![Matched-error complete Native stiff propagation](figures/advanced-propagation-stiff.png)

## Exact low rank and advanced numerics: actual 0d82d96 baseline

The preceding study's implementation and support boundaries are documented in
[exact outer contractions](exact-low-rank-study.cn.md) and
[advanced numerical algorithms](advanced-numerics-study.cn.md). This section
supersedes older capability limits below, without rewriting their historical
measurements. The unmerged development branch is `refactor/math-completeness`;
final numerical source is `2be6f4a`, including partial spectra at `51fbc00`.
No CI, CUDA build, tag, release, JIT or merge to main was performed.

Measurements used Linux, AMD EPYC 9V74, CPU 8, one Runtime thread and one LP64
OpenBLAS thread. The true baseline is `0d82d96`, not the older pre-spectator
implementation. The final extension SHA256 is
`933c9eb2b7fdafe2591a75f9d61815116498e4cb644bc213de734ee6089666db`;
the baseline is
`834f7032dd637671dc097e4dc6c23411530ff8819b8dc2e9d65c25ce19646f49`.
Partial-spectrum timing used the earlier integrated binary
`9efcb834581d0b62fac70730c78b6a90cf75df0a04717591170398a647cfb51d` with the same
partial-spectrum implementation; final integration changed outer-sum cost
selection and passed the full suite again. Provider-level and whole-operation
measurements below have different scopes and must not be conflated.

### Complete structured solve: local density combinations removed

The 3×B equation and independent reference are defined in the low-rank study.
Every solve still checks the original complete equation, including all product
cross terms. The principal 3×128 results use two alternating fresh-process pairs;
each warm value is the median of 15 calls, then the median across processes.

| Precision | First call, old → new (ms) | Warm solve, old → new (ms) | Warm speedup | New independent relative residual |
|---|---:|---:|---:|---:|
| FP64 | 2.6864 → 0.9224 | 1.4410 → 0.2280 | 6.32× | 1.95e-16 |
| FP32 | 2.2513 → 1.0077 | 1.2846 → 0.2353 | 5.46× | 2.25e-7 |

Warm local B×B density combinations fell from **10 to zero**. Both versions
already avoided the full 384×384 matrix. FP64 returned payload remains 4240 B,
and numerical map-cache occupancy remains 6628 B: the change removes temporary
validation matrices rather than caching them or changing the returned state.
Peak process RSS at B=128 is 56.04→56.53 MiB, so there is no measured peak-memory
benefit at this small size. At B=512, RSS is 82.35→56.89 MiB and warm solve
30.4576→0.2472 ms in the independent scale scan.

![Whole structured solve: dimension, memory and errors](figures/exact-low-rank-dimensions.png)

At B=128 with 16 outer terms, the warm solve changes from 17.9358 to 1.7197 ms;
at 64 terms it changes from 85.0812 to 18.8864 ms. There are zero B×B combinations
throughout the final scan, but Gram cross work still grows quadratically with
the number of terms. The new cost comparison includes r outer constructions
and r−1 matrix additions in the alternative dense path. It does not truncate
terms, replace full residuals with local checks or promise an arbitrary-r win.
Scalar dots, packed Gram arrays and small active matrices still allocate.

![Term count, matrix combinations and retained payload](figures/exact-low-rank-terms.png)

### Dense LU warm-call work

Repeated reductions were reduced without removing scale handling, conditioning,
original-coefficient residuals or refinement. Measurements are paired fresh
processes; see the advanced study for ranges and FP32 cases.

| Complex FP64 coefficient / RHS columns | Warm solve, baseline → current (ms) | Reduction |
|---|---:|---:|
| 64 / 16 | 0.074823 → 0.061163 | 18.3% |
| 256 / 16 | 0.750626 → 0.637966 | 15.0% |
| 1024 / 16 | 9.329990 → 9.013761 | 3.4% |

The 256 case retains the same 2,098,288 B factor, the same reciprocal condition
estimate 0.0244911, and approximately 5.02e-16 relative solution error. FP32
256×16 gains are small with overlapping timing ranges. This does not restore
the historically cheaper path that omitted the current checks.

![Dense LU retained checks and warm work](figures/advanced-numerics-dense.png)

### Sylvester: factor kernel versus the complete public operation

CPU GEES/TRSYL now solves a proved `AX+XB=C` through the ordinary `solve()`.
The numerical provider reuses Schur factors, estimates the condition of the
complete inverse, handles TRSYL scaling and refines the original equation.
It never assembles the n²×n² coefficient solely for this structure.

The following compares two providers in the same implementation, with the same
FP64 equation and one matrix RHS. It is not an old/new whole-API benchmark.

| A/B dimension | Preparation: expanded LU → Schur (ms) | Warm solve: expanded LU → Schur (ms) |
|---|---:|---:|
| 4 | 0.109 → 0.194 | 0.001553 → 0.004096 |
| 8 | 0.269 → 0.365 | 0.007422 → 0.008863 |
| 16 | 2.261 → 0.661 | 0.085169 → 0.035594 |
| 32 | 77.796 → 2.130 | 2.067 → 0.168 |

At n=32, expanded LU retains 33,558,640 B plus a separate 16,777,216 B coefficient;
the measured Schur factor held 98,704 B. Final full-owner metadata adds 48 B,
verified as **98,752 B** in the final build, without changing numerical arrays.
For 16 matrix RHS at n=32, warm solve is 8.729→3.505 ms. Small factors can be
slower, and the current implementation transforms each matrix RHS separately.

![Structured equation preparation, warm cost, payload and error](figures/advanced-numerics-sylvester.png)

A separate whole-public-operation comparison expresses the same equation with
Kraus polarization identities supported by the baseline. This exercises generic
proof recognition and original staged residuals, rather than using only the new
bilateral constructor. One fresh process per point, 11 warm repetitions:

| FP64 A/B dimension | First public solve, old → new (ms) | Warm public solve, old → new (ms) |
|---|---:|---:|
| 8 | 11.973 → 6.905 | 0.0634 → 0.0759 |
| 16 | 118.425 → 49.651 | 0.1585 → 0.2083 |
| 24 | 505.956 → 163.618 | 0.5063 → 0.2262 |

The n=8 and n=16 public warm regressions are real observations. Native property
preparation, staged action and full residual work are not equivalent to raw
TRSYL cost. Final map caches hold one Sylvester factor and zero expanded map
matrices, with original-equation relative residuals below 3e-15 in these FP64
cases. A new constructor is not required for existing equivalent DAGs to benefit.

### Partial Hermitian spectra: same request, fewer computed/returned pairs

The task is to obtain four lowest eigenpairs. Baseline computes the full spectrum
then the caller selects four; new code calls `eigh(..., k=4)`. This compares the
same mathematical need, not identical complete-spectrum outputs. Sparse 384
and tensor cases use two alternating fresh-process pairs; other points are
single-process scale/boundary studies. Warm calls include cache lookup and Ket
wrapping, not repeated eigensolving.

| FP64 problem | First, baseline → partial (ms) | Warm, baseline → partial (ms) | Retained numerical payload, old → new (B) |
|---|---:|---:|---:|
| Sparse chain, n=384 | 56.473 → 10.686 | 0.43476 → 0.00854 | 2,359,296 → 24,576 |
| Sparse chain, n=768 | 448.584 → 11.812 | 1.00562 → 0.00682 | 9,437,184 → 49,152 |
| Independent 16×17×18 tensor sum | 45.317 → 1.039 | 47.69954 → 0.03941 | 13,904 → 13,904 |
| Dense fallback, n=192 | 12.310 → 22.314 | 0.18574 → 0.00744 | 589,824 → 589,824 |

The tensor result preserves shared local bases: its numerical payload does not
shrink, but only four joint state objects are generated instead of 4896. The
dense fallback first call is 1.81× slower; its cached result is cheaper because
it wraps four states. Sparse n=384 peak RSS is 62.28→52.17 MiB and new maximum
true eigen-residual 1.49e-15. For n=768 these are 96.72→52.97 MiB and 2.79e-14.
Full-domain numerical inertia acceptance accompanies Ritz convergence; opaque
matvec-only, interior and general non-Hermitian partial problems remain outside
this implementation's supported certificate domain.

![Partial-spectrum first, warm, memory, scaling and error comparisons](figures/advanced-numerics-partial-spectrum.png)

### Measured alternatives that were not made default

Applying a generic exponential to a Schur triangle does not by itself optimize
matrix functions. In the measured families, a few 10–20% recomputation gains do
not offset preparation consistently; a fixed-time cached propagator is faster
than three Schur-basis matrix products. The FP32 stiff 64-dimensional case has
relative error 1.54e-5 for direct exponential versus 3.67e-5 for the wrapper.
The established dense exponential, Taylor, Chebyshev, Arnoldi and spectral
selectors therefore remain intact.

![Schur propagation boundary](figures/advanced-numerics-schur.png)

The time-dependent study uses noncommuting chirp and Gaussian drives, real
absolute time, existing Runtime LU, and an independent high-accuracy Radau
reference. TR-BDF2/frozen-factor variants are research controllers outside the
library, not another shipped evolution engine. At n=16 and stiffness 1e6,
native DOPRI is 3.353 s (error 3.13e-9), a fresh-factor prototype 2.894 s
(8.13e-9), and budgeted frozen-factor correction 2.524 s (8.13e-9). At lower
stiffness the prototype loses. A fixed stage-error policy performed worse and
was corrected by tying stage solve errors to the integration budget. Production
adoption still requires native adaptivity, dense output, jump-event localization
and the existing probability/positivity contracts; stability alone is not CP.

![Stiff time-dependent study](figures/advanced-numerics-stiff.png)

### Validation and delivery boundaries

Final local suite: **901 passed, 120 skipped**. The new
[`examples/advanced_numerics.py`](../examples/advanced_numerics.py) runs and checks
mixture purity, automatic Sylvester inversion and four low energies. Windows
and CUDA behavior was not validated on hardware. LP64 and nanobind ABI3 remain;
no new numerical library dependency was added. The advanced study records why
general QR/SVD factor objects, new CG/MINRES/ILUT policies, SuperLU/PARDISO,
interior spectra and production implicit propagation remain future work.

## Systematic structure and numerical core: actual 89c65fa baseline

The current capability atlases are in [shared mathematical structures](systematic-structure-study.cn.md)
and [numerical core research](numerical-core-study.cn.md). This section supersedes
older support limits below while preserving their historical measurements.
The starting remote branch was unmerged `refactor/math-completeness` at
`89c65fa`; `main` was `c6520e8`. No CI or CUDA build was used.

Measurements used Linux CPU (reported AMD EPYC 9V74), LP64 OpenBLAS, one Hilbera
and BLAS thread, pinned CPUs and actual separately built old/new extensions.
Each principal table uses three alternating fresh-process pairs and the median
of process medians; figure whiskers show the observed process range, not a
confidence interval. First calls include automatic preparation. Peak process
RSS, retained Context plans and returned-state storage are different quantities.
Benchmark scripts/data remain outside the library repository as required by
`AGENTS.md`; this section and the research documents retain the numerical results
and mathematical definitions. All cases are representative mathematical
problems, not measurements of an unavailable NV experiment.

### Shared spectator factors: final numerical tree 870c625

The tested local tree `52c9e3a` and remote `870c625` are byte-identical; only
commit metadata differ. The extension SHA256 is
`5aab9eb611d355c73b482c71e834ab3a1480561c978724a025e3a96f8bf97879`.
The exact baseline extension SHA256 is
`484ef0c1df3f5677e11ab624dd34c74dc239910dda8b47f6ea13c43584128c1d`.

The local Hilbert factor has dimension 3. The equation is
`[I - 0.3(E_A tensor I_B)](X) = R`, with product mixed input or a correlated
two-term product sum. Both original-map residual and independent local spectral
solution references are checked. Final solves include the complete product-sum
Frobenius residual and correct resident output semantics.

| Operation / input | B | Baseline first / hot (ms) | New first / hot (ms) |
|---|---:|---:|---:|
| Solve / product | 8 | 1.221 / 0.4018 | 0.858 / 0.1521 |
| Solve / two-term sum | 8 | 1.090 / 0.4001 | 0.923 / 0.1934 |
| Solve / product | 128 | 180.981 / 133.1320 | 2.323 / 1.4417 |
| Solve / two-term sum | 128 | 155.521 / 131.7603 | 1.914 / 1.0059 |
| Apply / product | 8 | 0.562 / 0.0825 | 0.603 / 0.0689 |
| Apply / two-term sum | 8 | 0.648 / 0.1664 | 0.546 / 0.0943 |
| Apply / product | 128 | 0.842 / 0.0829 | 0.491 / 0.0686 |
| Apply / two-term sum | 128 | 0.679 / 0.1418 | 0.494 / 0.0870 |

B=128 product solve hot ranges were 119.400–136.704 ms versus 1.395–1.546 ms;
first ranges 169.808–190.187 ms versus 2.161–2.556 ms. Peak process RSS was
102.54 versus 56.14 MiB. Returned resident storage fell from 2,359,296 to 4240 B;
the new result additionally holds 4744 B estimated expression metadata and
56 B coordinate geometry. Its numerical map cache retains 6628 B rather than
112 B. Maximum new relative solution error is 3.17e-16 and independent relative
residual 1.97e-16. B=8 product application has a small, overlapping first-call
increase, retained above rather than discarded.

The final 1.442 ms solve must not be advertised using the intermediate factor-only
approximately 44 microsecond result. Whole-equation validation has real cost.
Diagnostics show zero full `(384,384)` joint matrix materializations, stable
local `(3,3)` preparation and two spectator-vector uploads. Product mixed-state
validation still makes ten local `(128,128)` combinations per warm call;
ordinary Context preparation stabilizes around 0.505 MiB. Output factorization
does not imply that all validation work is linear in spectator dimension.

![Shared spectator performance and storage](figures/numerical-core-structure.svg)

### General irreducible sparse equations

The equation is `L(X)=X-2KXK†`, with complex tridiagonal K having diagonal 2,
upper diagonal 1/4 and lower diagonal i/8. Its complete coordinate dimension is
`n=d²`. This noncontracting numerical benchmark is not a probability-two
feedback model. Known solutions and independent double-sided residuals provide
accuracy references. Sparse provider measurements use worktree `35d08cf`, whose
numerical implementation is integrated by `3afa204`; the final full suite covers
the integrated large-sparse path.

| Precision | n | Baseline first / hot (ms) | New first / hot (ms) | New relative error |
|---|---:|---:|---:|---:|
| FP64 | 256 | 33.927 / 0.0880 | 2.262 / 0.1052 | 2.79e-16 |
| FP64 | 1,024 | 241.582 / 1.1009 | 9.967 / 0.4763 | 3.32e-16 |
| FP64 | 6,400 | Actual budget refusal | 72.980 / 3.9990 | 3.61e-16 |
| FP64 | 14,400 | Actual budget refusal | 213.416 / 9.8448 | 3.73e-16 |
| FP32 | 256 | 24.292 / 0.0633 | 2.097 / 0.0624 | 1.28e-7 |
| FP32 | 1,024 | 1,580.913 / 0.9993 | 9.442 / 0.2707 | 1.32e-7 |
| FP32 | 6,400 | Actual budget refusal | 64.951 / 2.1923 | 1.37e-7 |
| FP32 | 14,400 | Actual budget refusal | 192.127 / 6.2655 | 1.43e-7 |

The refused old runs are not timing baselines for successful solving. FP64
n=1,024 peak RSS fell from 176.47 to 57.94 MiB and map cache from 64.02 to
7.34 MiB. The new n=14,400 run used 122.95 MiB peak RSS and 106.54 MiB cached
plans; one full dense coefficient matrix would require about 3164 MiB.

FP64 n=256 has a real hot-call penalty (88.0 to 105.2 microseconds), in exchange
for 31.7 ms less first-use time and a cache reduction from 4.00 to 1.76 MiB.
Small/dense SCC blocks still retain dense kernels. Four BLAS threads showed no
stable sparse speedup; no parallel-SparseLU claim is made.

SciPy's raw SuperLU reference at FP64 n=6,400 measured 30.776 ms factorization
and 0.865 ms hot solve. It omits mathematical preparation, inverse-norm checks,
widened refinement, original-map verification and physical-state wrapping;
it is an independent numerical reference, not a like-for-like API comparison.

![Sparse scale, accuracy and memory](figures/numerical-core-sparse.svg)

### Reusable dense LU

The same diagonally dominated complex problems and precision were used for old
and new factors, with 16 RHS below. The new implementation retains original
coefficients and performs scaled per-column backward-error checks/refinement.

| Precision | n | Old / new factor (ms) | Old / new hot solve (ms) |
|---|---:|---:|---:|
| FP64 | 64 | 1.312 / 0.272 | 0.0277 / 0.0750 |
| FP64 | 256 | 76.921 / 3.589 | 0.3053 / 0.7081 |
| FP64 | 768 | 84.410 / 49.530 | 2.3140 / 5.5963 |
| FP32 | 64 | 0.475 / 0.300 | 0.0207 / 0.0544 |
| FP32 | 256 | 23.804 / 2.443 | 0.1691 / 0.3967 |
| FP32 | 768 | 576.993 / 27.687 | 1.2105 / 2.6761 |

The old FP64 implementation switches factorization algorithms at 512, explaining
its nonuniform scale curve. The new mature LU preparation is faster in these
cases, but checked hot reuse is slower. This tradeoff is explicit. Maximum
relative errors were 5.28e-16 in FP64 and 3.30e-7 in FP32. The new dense source
matches remote `c2636da`; the measured binary includes those hardening changes.

![Dense factor preparation, batches and accuracy](figures/numerical-core-dense.svg)

### Final hot paths and complete spectra: 99dec50

Remote `99dec50` is the same tested source tree as local `7966fb0`. The final
extension SHA256 is `834f7032dd637671dc097e4dc6c23411530ff8819b8dc2e9d65c25ce19646f49`.
The final wrapper query combines the existing Native role/type determination;
Python caches only a language class, not mathematical information. Public types,
weak aliases and serialization remain unchanged.

| Path | Precision | 89c65fa | Final | Observed process ranges |
|---|---|---:|---:|---|
| Independent mixed d=120, hot | FP64 | 58.701 µs | 44.509 µs | 55.570–59.768 → 43.502–45.109 µs |
| Independent mixed d=120, hot | FP32 | 69.103 µs | 50.170 µs | 61.357–76.869 → 44.482–50.549 µs |
| Collective jump d=126, hot | FP64 | 46.749 µs | 49.602 µs | Overlap: 46.392–52.308 → 46.210–50.535 µs |
| Collective jump d=126, hot | FP32 | 53.861 µs | 51.023 µs | Overlap: 49.652–55.978 → 50.456–53.984 µs |
| Weighted stages 10→5, hot | FP64 | 17.679 µs | 16.407 µs | Overlap: 15.602–17.685 → 15.230–16.575 µs |
| Weighted stages 10→5, hot | FP32 | 16.322 µs | 15.454 µs | Overlap: 15.533–17.422 → 14.931–16.346 µs |
| Full Hermitian spectrum d=192, first | FP64 | 17.244 ms | 13.598 ms | 16.406–25.765 → 13.224–14.598 ms |
| Full Hermitian spectrum d=192, first | FP32 | 11.723 ms | 8.719 ms | 11.413–13.876 → 8.304–8.800 ms |

Every hot-chain process checked eight numerical endpoints; the collective path
retained three random draws. Endpoint errors did not change. Sampled spectral
relative residuals remained 1.739e-16 (FP64) and 7.471e-8 (FP32). Dense first-call
RSS increments were 5828→4836 KiB in FP64 and 3260→3368 KiB in FP32; there is
no blanket claim that both precisions use less process memory.

Native timers identified repeated full property inference when the result's
density role was already recorded. Demand-directed role reads and scope-correct
evidence reuse remove that work. For weighted stages, a controlled same-binary
wrapper ablation measured 2.443 µs outside Native with the original import path,
1.973 µs with a cached density class and 1.923 µs with one Native classification
query. The 0.520 µs removal is directly attributable, without deleting validation.

An additional weighted-only cohort used an existing exact clean `c6520e8`
binary, not a reconstructed historical timing. The final FP64 medians were
15.300 (`c6520e8`), 16.553 (`89c65fa`) and 15.403 µs (final); ranges were
14.442–15.882, 15.489–17.094 and 15.273–16.047 µs. Final timing is within the
historical range, but these overlapping measurements do not prove complete
recovery. FP32 historical/starting/final medians 15.941/15.909/16.544 µs also
had overlapping ranges. All slow samples were retained. Earlier intermediate
cohorts genuinely reproduced a remaining historical regression before the last
wrapper change; those results are not substituted for this final cohort.

![Final hot paths, historical comparison and spectra](figures/numerical-core-hot-spectrum.svg)

### Validation, resource limits and distribution

The final integrated `99dec50` numerical tree passed **817 tests, with 120 skips**
in 10.26 s locally; its preceding `870c625` tree passed 811 tests. The sole warning
is an external anyio pytest-plugin deprecation. A completed-state integration
failure was fixed and the entire
suite rerun: symbolic spectator leaves now acquire the selected Runtime while
retaining vector outer products and cached uploads. No test was weakened.

Retained factor budget includes original coefficients, LU, pivots and sparse
provider capacity. Sparse dynamic fill is estimated before admission and
checked after factorization; it is not a hard peak-RSS cap. Whole product norm
fallback admits at most one 8 MiB joint coefficient array, with separate proof
and temporary work. General forward-error guarantees are not inferred from
small residuals or numerical condition estimates.

No new external library dependency was added. LP64 OpenBLAS/LAPACK and Eigen's
existing MPL2-only build are reused; existing distribution notices remain
applicable. The measured unstripped ABI3 module grew from 5,265,640 to 5,478,832 B
at `870c625`; no new wheel was built, so these are not wheel-size measurements.
Windows, oneMKL/PARDISO and CUDA execution were not validated in this environment.
Unsupported GPU sparse factoring remains an explicit capability boundary.

## Mathematical completeness: c6520e8 to the integrated Native implementation

The [complete study](mathematical-completeness-study.cn.md) documents joint
state semantics, stable explicit normalization, Native property evidence,
piecewise scalars, complete-domain structured solves and physical eigenstates.
All numerical results below use Linux CPU and one BLAS thread, with FP64
unless explicitly labeled FP32. First
calls include automatic preparation; hot calls reuse the same mathematical
objects. The tested numerical tree matches remote `afca9dd`; `7ff8965` adds
an external-backend segmentation guard and contract tests without changing
the measured Native numerical paths. Remaining changes are documentation and figures.

### Complete-domain solve

Each cell is **first / hot milliseconds**. Baseline is an actual local build
of c6520e8. The four older baseline measurements were unpinned; final new solves
were pinned to CPU 6. This affinity difference limits small timing claims.

| Problem | d | Baseline first / hot | Integrated first / hot |
| --- | --- | --- | --- |
| Diagonal inverse | 36 | 632.308 / 6.206 | 1.164 / 0.092 |
| Diagonal inverse | 72 | 12,541.976 / 12,219.218 | 3.431 / 0.323 |
| Population cycles + one-way feed | 36 | 408.016 / 6.695 | 1.076 / 0.302 |
| I - 0.8 E, coherent evolution | 36 | 765.322 / 2.233 | 2.276 / 0.362 |

The d=72 baseline repeatedly factors because one LU exceeds the old cache
budget. Peak process RSS falls from 1699.01 to 48.54 MiB; the complete 410.06 MiB
coefficient matrix is no longer built. New d=256 diagonal and d=144 block
problems take 83.59 / 8.09 ms and 21.38 / 14.59 ms; their hypothetical dense
coefficient matrices would be 64 GiB and 6.41 GiB and were not allocated.
All timed final solves include required original-map residual checks. The
multi-channel d=144 case pays a real verification cost compared with its
CSR-only development measurement. New relative result errors range from
1.19e-17 to 5.39e-16 on these ordinary cases; q=.9999 gives 3.93e-13.

Full invertibility comes from all sparse diagonal blocks or a strict complete
inverse certificate, never only a converged RHS. Retained product local
inverses check active factor residuals without claiming an aggregate bound for
arbitrary cancelling product sums. The default dense fallback keeps its
existing Runtime contract; explicit tolerances check the original equation.

![Complete-domain solves, memory and larger cases](figures/math-completeness-solves.svg)

### Complete eigenstates

Baseline timing includes matrix export, SciPy HEEVD and importing every Ket;
both routes return physical states. Three alternating fresh-process pairs,
CPU 8, one BLAS thread, first call plus five hot calls each:

| FP64 problem | Baseline first / hot ms | Native first / hot ms | Baseline / Native eigenvector coefficients |
| --- | --- | --- | --- |
| Independent 24 x 24 sum, d=576 | 156.528 / 148.253 | 3.926 / 2.326 | 5.0625 MiB / 18 KiB |
| 64 blocks of size 16, d=1024 | 351.151 / 320.278 | 11.246 / 1.428 | 16 MiB / 256 KiB |
| General dense, d=192 | 11.666 / 8.052 | 22.025 / 0.262 | 576 KiB / 576 KiB |

Dense first use is slower, including a Native FP64 range of 18.229–59.295 ms.
The full range is retained; fast cached calls do not remove preparation cost.
Eigenvector payload counts shared coefficients once; it excludes inputs,
metadata, other preparations and solver workspace.
FP64 sampled relative residuals are 1.74e-16–2.65e-16; FP32 values are
7.47e-8–1.46e-7. Nine distributed eigenstates are checked independently;
Native preparation checks all local eigenpairs and Hermitian orthogonality.
The study includes all FP32 timings and separates baseline complex128 host
imports from the requested-precision full-array comparison.

![Physical eigenstates: timings, storage and error](figures/math-completeness-spectra.svg)

### Native time structure and measured costs

Same physical function, start=100 us, rtol=1e-9 and atol=1e-11. Baseline opaque
callbacks receive correct manual breakpoints, plus a bandwidth max_step for the
harmonic case. Native piecewise expressions receive no duplicate hints. Three
alternating process pairs are pinned to CPU 7.

| Window in a 72-dimensional space | Baseline first / hot ms | Native first / hot ms | Baseline / Native maximum L2 error |
| --- | --- | --- | --- |
| 2 ns constant drive | 6.505 / 5.78300 | 0.773 / 0.02087 | 1.28e-10 / 8.05e-16 |
| Exact two-coordinate harmonic | 6.841 / 6.74517 | 0.466 / 0.04907 | 4.41e-12 / 4.54e-12 |

Result storage is unchanged: 1152 B or 32 B plus harmonic coordinate metadata.
Native retains 210366 B / 15835 B of preparation, while callback plans were
not retained. These gains intentionally use some additional cache memory.

The existing mixed independent hot chain increases **53.99 to 66.90 us** and
the weighted staged map chain **14.54 to 17.02 us**, with nonoverlapping
three-process median ranges. These are reproducible remaining costs. The
collective trajectory changes 46.05 to 47.73 us with overlapping ranges;
all 36 calls in each route consume exactly three RNG draws. First-call
medians improve modestly, and checked endpoint errors remain unchanged.
Individual evidence/validation steps were not separately profiled, so this
report does not assign the entire difference to a particular check.

The earlier-in-branch normalization comparison also records a cost: 32 x 33
product ket 25.14 to 27.49 us, product density 46.20 to 57.31 us, sparse 1024D
action normalization 7.54 to 7.93 us. The same local caches/materialization
counts are retained, with no complete joint state or sparse operator matrix.
These normalization numbers are not a comparison with c6520e8, which lacked
the new public operation.

![Time structure, endpoint errors and existing hot paths](figures/math-completeness-time.svg)

Final local tests: **733 passed, 120 skipped** (baseline 635 / 119), plus the
complete mathematical example in FP64 and FP32 and both existing public
examples. CUDA/Windows execution is unverified. No CI, CUDA build, tag,
release or main merge was performed.

## Historical structure preservation across consecutive operations: cfc55d3 to 1620949

The [structure-preservation review](structure-preservation-study.cn.md) follows
ordinary public outputs through local drives, record insertion, collective
trajectories, local open-system evolution, measurement and continuation. The
Native core retains proved products and finite coherent sums through
structure-preserving operations, reuses unaffected resident leaves, and keeps
local waiting algorithms compatible with the state representation. No public
optimization switch or experiment-specific rule was added.

Both revisions use Linux AMD EPYC 9V74, GCC 14.2 Release, LP64 OpenBLAS/LAPACK
0.3.31 and one pinned CPU/BLAS thread. Each route has three fresh processes;
each process records a first chain and seven warm chains. Timings precede state
inspection, preparation queries and independent references. FP64 uses the usual
`rtol=1e-9`, `atol=1e-11`; FP32 uses the same precision policy in both revisions.
The separate-factor route is a baseline reference; the fixed route uses the
same whole-state public calls as the baseline actual route. The report records
the corrected reference timing boundary, process ranges and separate cohorts.

Each cell below is **first / warm complete chain**, in milliseconds.

| Continuous task | Baseline actual | Baseline separate factors | Fixed actual |
| --- | ---: | ---: | ---: |
| FP64 evolve drives, 4×4 + shared records | 5.819311 / 0.252652 | 2.894751 / 0.152520 | 2.958746 / 0.213922 |
| FP64 sampled drives, 2×2 + shared records | 2.304863 / 0.171570 | 2.511864 / 0.143987 | 2.602678 / 0.158679 |
| FP32 sampled drives, 16×16 + shared records | 5.050135 / 0.810845 | 4.370184 / 0.882679 | 4.742432 / 0.824872 |
| FP64 local Fourier + coherent continuation, 16×128 | 1.657324 / 0.484432 | 0.750136 / 0.142865 | 0.710240 / 0.096195 |

The Fourier warm chain is 5.04 times faster. Its actual returned state changes
from 2,048 joint resident values to 16 local resident values plus an unchanged
128-value host spectator leaf. The separate-factor reference has 2 resident
plus 128 host values; the fixed local waiting flow intentionally retains its
actual 16-coordinate output. Its following coherent call retains the same
factorization. Host payloads and Runtime resident values are counted separately.

For the 4×4 record chain, the two drive outputs now hold eight resident values
in separate A/B factors, matching the reference, and the collective output
retains two coherent terms with 28 values instead of a 144-value joint array.
The 2×2 drive output still stores four values but keeps the A/B decomposition;
its later jump legitimately reaches the full-coordinate cost fallback.
FP32 drives retain two compact local factors with eight values rather than a
16-value joint selection. The optical FP32 stochastic guard remains active,
so that stage still returns the same 2,304-coordinate joint state.

There are measured costs. The tiny sampled chain's first median is higher,
and the FP32 complete warm chain does not speed up. The 4×4 fixed warm chain
still costs more than the manually separate-factor reference. Keeping and
validating exact structure has nonzero management cost. The existing 4,096
collective first call remains about 5 ms (5.213590 to 4.973449), with 64 resident
values and two coherent terms. Its main warm cohort rises from 0.071367 to
0.086491 ms. A separate three-pair confirmation gives 0.073371 to 0.075143 ms
and paired overheads of 2.4%, 5.7% and 8.9%; it does not replace the original
slower observations. No seconds-scale preparation regression reappears.

![Consecutive operation timings and state representation](figures/structure-preservation.svg)

Independent references compare all complex amplitudes without phase fitting.
Fixed shared-record errors are at most 1.7e-16 in FP64 and 6.1e-8 in FP32;
Fourier is 4.4e-12 and the 4,096 case 2.6e-16. The two coherent drive stages
consume zero random values; the controlled optical stage consumes three and
keeps the original channel order. The focused tests additionally compare event
times, full channel weights, local effective coordinates, partial entanglement,
coarse common partitions, rectangular maps, conditional mixed states and
precision migration. Model preparation remains shared by ordinary calls.

Final local validation: **635 passed, 119 skipped**. There are 35 new focused
structure-preservation instances. Windows/CUDA execution is unverified; no
CUDA build, distribution wheel, CI run, tag or main merge was performed.

## Historical Native performance audit: 16372ac / a208272 / 99b6fbf

The [Native performance audit](native-performance-audit.cn.md) records the
previous audit, exact-work attribution, bounded ownership, ordinary
public timings, adjacent cold lifecycles, memory costs and remaining limits.
C++ remains the only mathematical and primary numerical core. This audit
repairs repeated coordinate work, missing local/endpoint preparation reuse,
product-state metadata, public wrapping and actual trajectory regressions.

The three revisions were rebuilt with the same Linux AMD EPYC 9V74, GCC 14.2
Release, LP64 OpenBLAS/LAPACK 0.3.31, FP64, one pinned CPU/BLAS thread and
`rtol=1e-9`, `atol=1e-11`. Warm/chain results use three new processes per model
and revision; a separate three-process cohort measures adjacent construction,
first ordinary call and immediate export, with no prepare or reference work in
between. No instrumented binary contributes to these times. The full-coherence
cold result includes three additional alternating entry/final pairs because the
initial observations were noisy; the report retains all observations.

| Ordinary task | First call: before / entry / final ms | Warm call: before / entry / final ms |
| --- | ---: | ---: |
| 72-dimensional ordinary transition, 1800 coordinates | 31.9931 / 11.6107 / 11.0554 | 1.0367 / 1.0934 / 0.8783 |
| 72-dimensional coherent jump, 2016 coordinates | 32.6724 / 14.1151 / 12.1207 | 0.9247 / 1.0032 / 0.8242 |
| 72-dimensional coherent drive, 3096 coordinates | 49.9733 / 16.9354 / 16.0709 | 1.5682 / 1.8255 / 1.3874 |
| 72-dimensional full coherence, 5184 coordinates | 55.2013 / 18.3928 / 18.9481 | 2.1164 / 2.1465 / 2.0447 |
| 144-dimensional Fourier collective trajectory | 10.5336 / 1.3296 / 1.2129 | 0.3573 / 0.4135 / 0.2948 |
| Independent mixed factors, 16×17 | 6.4031 / 1.2739 / 1.1559 | 0.1517 / 0.1747 / 0.0752 |
| 4096-dimensional collective jump | 1204.1632 / 4.9576 / 4.9808 | 0.2242 / 0.1952 / 0.1451 |
| Independent pure product, 64×64 | 5.8793 / 1.1700 / 0.9400 | 0.0835 / 0.0680 / 0.0305 |
| Local tensor and effective coordinates, 8×9 | 4.9766 / 0.6238 / 0.5296 | 0.0987 / 0.1902 / 0.0208 |
| General dense 48-dimensional Hamiltonian | 5.2986 / 2.4366 / 2.1484 | 0.0203 / 0.1650 / 0.0068 |
| Two-level short evolution | 2.6247 / 0.3604 / 0.2658 | 0.0191 / 0.0234 / 0.0056 |

All 15 selected final warm medians are below the pre-Native medians; the small
full-coherence difference should be treated as near baseline, not a proven
3.4% speedup. The collective first-call gain is preserved. Its actual five-stage
conditional chain changes from 1328.5742 / 72.4041 / 9.3237 ms, and its adjacent
build/first/export lifecycle from 1206.1753 / 8.3409 / 6.7720 ms. Its output still
stores 64 complex values initially and 256 after the five-stage chain.

![Three-revision public execution comparison](figures/native-performance-audit.svg)

The five 72-dimensional canonical CSRs and prepared numerical work are identical
across all three revisions. The 3096-coordinate action still performs exactly
32 Taylor SpMM operations; repeated host geometry and normalization allocations
were removed. The dense48 action still performs one GEMM; the entry regression
came from copying full relation adjacency before checking full input support.
The local 8×9 case instead had a real endpoint-cache regression: 21 GEMMs plus a
12-degree Taylor prepare return to three GEMMs. Fourier also had real excess
work: correctly rounded exact coefficients and removal of a duplicate global
step clamp restore the original local waiting policy. Full channel amplitudes,
joint survival, event tolerance, phase and RNG consumption are preserved.

In the separate prepared two-level boundary study, ordinary evolve changes from
16.966 / 21.594 / 5.118 µs; the directly prepared Native entry is 2.788 / 2.681 µs
for entry/final. Constructing 128 Dirac operators and a weighted Hamiltonian is
1.2966 / 5.5404 / 1.1475 ms. The report also retains cold construction and first
geometry costs that did not uniformly improve, the noisy primitive-space
comparison, and the nonzero cost of explicit full output.

Final full local validation: **599 passed, 119 skipped**. The public and cold
cohorts plus six targeted paired observations pass independent complex-valued
references. Runtime/cache growth, both precisions, callbacks, GC and concurrency
contracts are covered by the local suite. Windows/CUDA have source/private-ABI
review only; no wheel, CUDA build, CI, tag or release was made.

## Historical complete Native core: 16372ac to dd7053a

The following measurements and validation count describe the previous migration,
not the audited implementation above. Do not combine absolute times across the
studies or substitute the historical temporary fixtures for the explicitly
specified current ones.


The [complete Native-core study](native-core-study.cn.md) documents the migration-era
production ownership, exact proof budgets, state/plan caches, GIL and lifetime
contracts, paired public lifecycle measurements, and platform limits. Python
owns language adaptation; C++ owns the mathematical DAG and execution.

Both revisions use Linux AMD EPYC 9V74, GCC 14.2 Release, LP64 OpenBLAS 0.3.31,
FP64, the same tolerances and one pinned logical CPU/BLAS thread. Each row is
the median of three fresh processes with alternating version order. No public
compile/prepare call precedes first use. The study reports model construction,
import/Runtime startup, explicit export, retained elements and metadata as well.

| Ordinary task | First call, baseline/native ms | Warm call, baseline/native ms | Call-phase peak RSS, baseline/native MiB |
| --- | ---: | ---: | ---: |
| 4096-dimensional collective jump, local support 16×16 | 1467.6719 / 4.9344 | 0.25255 / 0.20802 | 102.55 / 76.18 |
| 144-dimensional Fourier collective trajectory | 26.5990 / 1.4262 | 0.38398 / 0.42644 | 71.00 / 72.14 |
| Independent 64×64 product ket | 6.3177 / 0.8866 | 0.09100 / 0.07867 | 52.86 / 54.82 |
| Two coherent products, 64×64 | 6.1974 / 0.9626 | 0.15292 / 0.12807 | 53.12 / 54.27 |
| Independent mixed factors, 16×17 | 7.9735 / 1.2142 | 0.16929 / 0.18734 | 53.45 / 55.06 |
| Complex operator evolution/Kraus chain, 12×13 | 7.3242 / 1.1158 | 0.26008 / 0.26166 | 53.63 / 55.05 |
| 72-dimensional model, 1800 density coordinates | 42.7341 / 10.6757 | 1.04628 / 1.13552 | 59.39 / 57.73 |
| 72-dimensional model, 324 density coordinates | 13.8146 / 2.5307 | 0.06979 / 0.05205 | 56.19 / 56.99 |
| 72-dimensional coherent drive, 3096 coordinates | 56.8446 / 17.7850 | 1.56293 / 1.92531 | 61.67 / 59.31 |
| Two-level short evolution | 2.9961 / 0.2382 | 0.01799 / 0.01404 | 52.25 / 54.74 |
| Three two-level Kraus applications | 0.3939 / 0.1440 | 0.04758 / 0.03044 | 52.58 / 53.86 |
| Two-level measurement | 0.6782 / 0.1600 | 0.01833 / 0.01380 | 51.66 / 53.61 |
| Partial trace of a 4×5 pure ket | 0.1898 / 0.0830 | 0.01227 / 0.01055 | 52.37 / 53.44 |
| Unstructured dense 48-dimensional Hamiltonian | 6.1833 / 2.0444 | 0.01952 / 0.01566 | 53.41 / 55.00 |

The collective first-call regression is removed by proving loss cancellation
locally before preparing a joint generator. Its build/call/export lifecycle
falls from 1469.427 to 6.995 ms; construction itself rises from 1.138 to 1.342 ms.
Both versions retain 64 complex state entries. Complete ordered amplitudes,
one joint survival threshold and the same three explicit random draws remain.

This is not a uniform speedup. The Fourier warm call, mixed-factor warm call
and several 72-dimensional sparse paths regress. Constructing 128 local Dirac
operators and their Hamiltonian takes 4.113 ms versus 1.158 ms; 100 primitive
spaces take 1.092 ms versus 0.634 ms. These costs are included in the report,
along with continuous-chain losing cases and the noisy first-use range.

RSS is sampled after construction/numerical calls and before explicit export
or endpoint-reference work. The collective fixed-threshold reference is already
computed before the first call and is included in that RSS history.
Native retained metadata is estimated; it is
not interchangeable with the baseline Python shallow-size observations.
Independent complex-amplitude errors are below 2.8e-16 for the 4096 case and
2.4e-12 for the Fourier case. All nine chain pairs also match independent
references, with maximum element error below 3.4e-16.

Final complete local validation: **566 passed, 117 skipped**. Both generic
examples run. Windows/CUDA have source and private-ABI review only; no wheel,
CUDA build or CI run was performed.

## Historical exact resident and tensor execution: ab9e51c to 16372ac

The following section records the preceding implementation and measurements.
Its preparation tradeoffs and test count are historical, not current Native
core results. Absolute times from different studies must not be combined.

The [structured execution study](structured-execution-study.cn.md) compares
this work with its actual starting revision `ab9e51c`. It includes the final
representation design, independent references, first-call preparation,
multi-stage timings, actual Runtime storage, Python metadata and process RSS.
The public API chooses the representation; these are not manually separated
local-solver prototypes.

Measurements use Linux AMD EPYC 9V74 Release CPU builds with the same compiler settings and
LP64 OpenBLAS, FP64, one pinned logical CPU and one BLAS thread. Three fresh
processes alternate revision order. The factor cases use `rtol=1e-9`,
`atol=1e-11`; the local restricted-density cases use `1e-10` and `1e-12`.
Each process records first use and medians of repeated ordinary calls. A
five-stage chain consumes each preceding resident result. Explicit matrix
export is outside these call times and is reported separately in the study.

| Ordinary task | First call, old/new ms | Warm call, old/new ms | Five stages, old/new ms | Stored complex entries, old/new |
| --- | ---: | ---: | ---: | ---: |
| 168-dimensional complex density with 256 effective coordinates | 7.4065 / 8.2332 | 0.10150 / 0.06967 | 1.05452 / 0.35141 | 28,224 / 256 |
| Independent 64×64 product ket | 5.137 / 4.674 | 0.2656 / 0.08755 | 1.5355 / 0.4522 | 4,096 / 128 |
| Two coherent products, 64×64 | 5.752 / 4.741 | 0.2824 / 0.1644 | 1.8043 / 0.8352 | 4,096 / 256 |
| Independent mixed factors, 16×17 | 99.320 / 5.337 | 19.323 / 0.1814 | 97.046 / 0.7854 | 73,984 / 545 |
| Complex operator evolution/Kraus chain, 12×13 | 38.986 / 5.502 | 5.1268 / 0.2163 | 27.040 / 1.1387 | 24,336 / 313 |
| Compact 64-coordinate Kraus action in dimension 64 | 0.818 / 1.366 | 0.16684 / 0.03827 | 0.98664 / 0.19641 | 4,096 / 64 |

The first density task actually propagates two local 16-coordinate problems,
each with 16 spectator-pair columns. It preserves a general complex input
whose two partial traces vanish. Its five-stage chain performs zero complete
state scatters instead of five. The product ket propagates 64×1 local arrays
instead of 64×64 spectator batches. Independent mixed factors use 256×1 and
289×1 instead of 256×289 and 289×256. All are recorded execution shapes.

Process peak RSS changes from 46.27 to 32.26 MiB for the first density task,
121.34 to 53.55 MiB for local mixed factors, and 96.07 to 53.63 MiB for the
complex operator chain. RSS includes the interpreter, model, preparations,
allocator reserves and temporary peaks. It is not a state-only allocation.
State and plan metadata have nonzero costs; the study reports them separately.
Independent SciPy references give errors below 2.4e-15 across these density
comparisons and below 6e-17 in the factor cases.

There are measured losing cases. A full-support 32×32 sum of two products
originally took about 0.194 ms on the new factor path. Accounting for local
dispatch and Gram cost selects the ordinary array; its final warm call is
0.06896 ms versus 0.06337 ms before this work. A 899/900-coordinate density
chooses the original complete tensor flow and keeps complete storage. It
still needs two boundary scatters per stage; its five-stage time improves
from 1.39007 to 1.19746 ms, while peak RSS increases by about 0.87 MiB.

In the 72-dimensional four-sector model, stored density entries are now
1,800 / 324 / 2,016 / 3,096 / 5,184 for the five respective physical
conditions. Earlier propagation already used those dimensions; this change
keeps compact results between stages. The 324-coordinate warm call improves
from 0.11803 to 0.06525 ms. The 3,096-coordinate warm call regresses from
1.5436 to 1.7197 ms, with a nearly unchanged five-stage total. RSS does not
decrease uniformly. Complete export can also be slower because it explicitly
pays the joint-array construction previously performed before returning.

Native finite-product trajectories use the original joint stochastic loop.
A physical 64×64 example has two local 16-dimensional safe supports; after
a collective jump its two coherent terms occupy 64 stored complex entries,
with a 256-coordinate safe fallback. A timed collective test matches an
independent DOP853 event to 3.23e-13 and its conditional amplitudes to
2.38e-12. Non-Fourier local symbolic programs and CPU callbacks reuse the
original integrator. FP32 sampled compression remains disabled where
survival error amplifies a fast phase beyond its original accuracy contract.

The public stochastic calls also expose a substantial first-use tradeoff:

| Fixed-draw trajectory | First call, old/new ms | Warm call, old/new ms | State entries, old/new | Peak RSS, old/new MiB |
| --- | ---: | ---: | ---: | ---: |
| 64×64, two 16-coordinate local supports, two products after the jump | 116.590 / 1381.881 | 8.01442 / 0.22745 | 4096 / 64 | 86.47 / 102.74 |
| Fourier collective channels, physical dimension 144 | 6.568 / 27.500 | 1.81441 / 0.36145 | 144 / 4 | 71.17 / 71.06 |

These use three alternating fresh processes on CPU 4, one thread, the same
three explicit draws and no advance preparation. The 64×64 comparison has
independent-reference errors below 2.8e-16. Its smaller state does not imply
smaller RSS: complete exact drift proofs, original channel actions and local
propagators remain resident. Based on the measured medians, about 163 and 15
subsequent warm calls respectively would amortize the extra first-call time;
those are estimates, not measurements of an additional long experiment.
One-off or short use of these two models has no total-time benefit. The
current representation choice cannot assume an unknown future reuse count.

Final local validation: **528 passed, 117 skipped**. The new generic structured
execution example also runs successfully. CUDA has source compatibility review
only; this CPU study does not claim device performance or validation.

The following sections are historical studies. They retain their original
versions, hardware, APIs and implementation limits; their absolute times
must not be combined with the new measurements above.

## Automatic effective density coordinates (previous study)

The [automatic structure study](automatic-structure-study.cn.md) compares
`e25252e` with `790c849` on Linux, AMD EPYC 9V74, native FP64 and LP64
OpenBLAS. It uses one pinned logical CPU and one BLAS thread. Three independent
processes alternate version order; warm values are the median of nine calls
per process, followed by the median across processes. Ordinary first calls
include binding, support discovery, numerical preparation, propagation and
coordinate conversion. Model construction and explicit host export are
reported separately in the study.

The reference has four configuration sectors of dimensions 18, 36, 6 and 12,
intra-sector tridiagonal Hamiltonians and four directed rectangular collapse
amplitudes. It is a generic mathematical model, not a migration or rerun of
the private NV simulation. A full independently assembled SciPy Liouvillian
provides the reference. The propagation interval is 0.15 µs, with
`rtol=1e-9` and `atol=1e-11`.

| Execution | Density coordinates | First public call (ms) | Warm public call (ms) | Peak process RSS (MiB) | Maximum entry error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous full execution | 5,184 | 57.29 | 2.062 | 66.48 | 1.11e−16 |
| Previous explicit block layout | 1,800 | 35.68 | 0.9565 | 58.89 | 1.11e−16 |
| Automatic execution | 1,800 | 37.89 | 1.0023 | 59.83 | 1.11e−16 |

The automatic call spends 1.698 ms in effective-coordinate analysis on first
use and 4.66 µs on warm reuse. Density-flow preparation takes 29.83 ms.
Warm packing and unpacking together take 21.6 µs, about 2.2% of the public
warm call. At that revision, results retained full resident arrays plus
support proofs. The subsequent structured-execution work above changed that
storage boundary. Consecutive calls on each preceding resident result took
1.160 ms, compared with 1.029 ms using the previous manual blocks.

| Changed physical condition | Automatic coordinates | Previous full / automatic first (ms) | Previous full / automatic warm (ms) |
| --- | ---: | ---: | ---: |
| Coherent input across all four sectors | 5,184 | 55.65 / 58.96 | 2.136 / 2.113 |
| Only the ground sector is reachable | 324 | 58.82 / 10.49 | 2.357 / 0.1116 |
| Added ground/excited coherent drive | 3,096 | 61.79 / 46.33 | 2.035 / 1.433 |

The full-coherence case preserves all coordinates. Its first structural
decision takes 1.021 ms: analysis first closes drift components and then
follows directed recycling between pairs of components, rather than visiting
every density coordinate to discover a full result. A coherent sum of two
decay amplitudes instead requires 2,016 coordinates; a later stage can expand
a 324-coordinate input to 3,096. All of these endpoints agree with the full
reference to within 5.56e−16.

Existing independent-factor density propagation is preserved. A 4×5×6
system still uses local density flows of dimensions 16, 25 and 36; its warm
call changes from 1.245 to 1.275 ms. A joint collective-jump trajectory
changes from 38.81 to 45.47 µs, while a short weighted evolution/measurement
chain changes from 43.10 to 50.27 µs. These small tasks show the remaining
support-management cost, not a universal speedup. The trajectory keeps the
same event, channel weights and three random draws; the weighted chain keeps
its branch trace. The study reports their independent references and memory.

`OperatorSpace` and the public `layout=` parameters are removed. Mathematical
map endpoints stay complete: `matrix(E)` and `solve(E, rhs)` retain their full
domain, independent of the support used by a prior application. The study
also records migration limits for genuinely restricted operator domains,
callbacks, conservative fallbacks, exact-product-state research and retained
FP32 waiting protections. Final local validation is **471 passed, 117 skipped**;
CUDA has source compatibility review only, without device measurements.

The following sections are earlier studies and retain their original versions,
hardware and historical APIs. Their absolute times are not directly comparable
with the automatic-structure measurements above.

The [second-stage solver study](solver-study.cn.md) compares stiff, nonnormal actions, trajectory events and memory lifetimes against the first-stage branch at `642c9f0`. It includes first-use costs, SciPy results and measured endpoint errors.

The [third-stage execution study](execution-study.cn.md) reports local-operator batch counts, first-use eigenbasis costs and independent NV readout and microwave comparisons across three revisions.

The [fourth-stage CPU study](cpu-parallel-study.cn.md) measures the real sparse propagation and spectral preparation on one to eight pinned CPUs, along with latency, memory and reproducible throughput for independent two-node trajectories.

## Physical configuration families

The 2026-12-09 comparison starts at `f595f91`; the configuration implementation
is `94793e4`. Both load the identical local Release native extension, SHA256
`52eb0799a9eaa9a41e84f030910fa37da91ab57281c839fdca41f4ae2c6854fb`,
on Linux, Intel Xeon Platinum 8573C, CPython 3.12.16 and Intel oneMKL 2026.2.2.
Execution uses native FP64, one pinned logical CPU and one Hilbera BLAS thread.
No C++, build configuration, numerical algorithm or tolerance changed.

Three pairs of fresh processes alternate version order within each pair. Each
process reports five warm batches, with 300, 80, 300 and 80 calls per batch for
the four rows. Model construction, reference computation and coordinate export
are outside warm timings. The first two columns are medians across processes;
the ratio is the median of the three paired ratios.

| Operation | Baseline warm (µs) | Configuration warm (µs) | Paired new / baseline | Paired range | Maximum reference error, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local coherent evolution, dimension 120 | 19.582 | 19.313 | 0.986 | 0.935–0.996 | $8.44\times10^{-17}$ |
| Nonadjacent rectangular Kraus, 66 → 88 | 106.429 | 102.932 | 0.951 | 0.946–1.097 | $6.99\times10^{-18}$ |
| Destructive measurement followed by weighted decay | 21.629 | 18.940 | 0.876 | 0.470–1.000 | $4.44\times10^{-16}$ |
| Joint trajectory, dimension 672 | 93.802 | 100.974 | 1.078 | 0.865–1.120 | $2.78\times10^{-16}$ |

The trajectory median is higher, but its paired range crosses 1 substantially;
these three comparisons do not establish a stable warm-path regression or a
general speedup. One baseline measurement/decay run had a 36.369 µs median,
compared with 19.631 and 21.629 µs in the other runs. This shared host's
scheduling variation is visible even with unchanged binaries. Absolute times
must not be compared with earlier sessions below.

Preparation and first endpoints are separate. Values are median milliseconds,
with three-process ranges in parentheses:

| Operation | Baseline preparation (ms) | New preparation (ms) | Baseline first endpoint (ms) | New first endpoint (ms) |
| --- | ---: | ---: | ---: | ---: |
| Local coherent evolution | 5.584 (3.926–8.042) | 4.077 (3.584–4.750) | 3.248 (2.884–7.665) | 3.809 (3.293–9.682) |
| Rectangular Kraus | Included in first call | Included in first call | 3.490 (3.020–3.940) | 3.355 (3.023–3.425) |
| Destructive measurement and decay | Included in first call | Included in first call | 1.584 (1.508–1.688) | 1.425 (1.215–1.936) |
| Joint trajectory | 1.606 (1.524–5.235) | 2.395 (2.047–2.418) | 1.588 (1.325–4.857) | 1.916 (1.394–1.984) |

The trajectory preparation increase of about 0.789 ms in these medians is
reported explicitly; warm application reuses that preparation. First coherent
and trajectory endpoints follow explicit preparation. The other first calls
include map preparation. Three cold calls do not separate every source of
interpreter, library initialization and scheduler variation.

Peak process RSS after the four cases was 99.598 MiB for the baseline
(99.527–99.641) and 99.621 MiB for the new version (99.469–99.680). This is a
cumulative process high-water mark, including Python, SciPy, the Runtime and
caches, not the allocation of one operator or kernel.

The four independent references are the same small mathematical problems used
in the previous physical-space study: a six-dimensional SciPy exponential with
spectators, a dense rectangular $KXK^\dagger$ reference including complex
spectator coherences, analytic weighted amplitude damping with trace 4.25,
and a controlled one-jump trajectory at 0.13 µs with interfering amplitudes and
endpoint 0.4 µs. Their dimensions and construction are detailed in the next
section. The original ordered channel list and one joint waiting threshold
remain unchanged.

The new functionality is checked separately against explicit finite-set,
NumPy and SciPy references. Those tests include nonzero cross-configuration
coherence, a shared jump versus separate channels, FP32/FP64, general complex
OperatorMaps, exact tensor partial traces, noncontiguous block coordinates,
generator invariance and local matrix preparation shared across configurations.
Equivalent distributed and factored spaces reuse the same dynamics preparation
and map binding cache objects. No large symbolic space is converted to a
numerical array for benchmarking.

Pure symbolic runs measure construction and local matching independently of
the native Runtime. For $\bigotimes_{i=1}^n(A_i\oplus B_i)$, the decomposable
configuration DAG has $2n+1$ reachable nodes in both interleaved and all-A-then-B
declaration orders. At n=128 it represents $2^{128}$ configurations using 257
nodes. In a fresh process with allocation tracing enabled, grouped-order
construction took 42.83 ms, first local-context recovery 11.04 ms, and
distributed reconstruction of two factors with the other 126 factors retained
took 14.19 ms. Construction retained/peak memory increments were 1.27/1.29 MiB;
reachable DAG node/support/parts containers alone occupied 81.30 KiB. The full
scale table, exact accounting and worst-case limitations are in the
[configuration design](physical-configurations.cn.md#8-复杂度与符号实验).

Arbitrary correlated families and intermediate operations can still have
exponential size. Metadata copying, bounded cache entries and deep recursive
decisions impose additional costs; the compact independent-factor experiment
does not imply a polynomial bound for every input.

No historical benchmark sweep, NV model, CUDA build, wheel build or GitHub
Actions test run was performed. CUDA compatibility was reviewed at the shared
indices/gather/place/CSR, batched local-action and original channel-group
boundary. Device correctness and performance remain unverified on this CPU host.

## Physical-space identities and unified maps

This review compares `78682047248a92815da9878ed42d892cd183253a` with the
final implementation at `7b6b37c`. Both use the identical local Release native
extension (SHA256
`52eb0799a9eaa9a41e84f030910fa37da91ab57281c839fdca41f4ae2c6854fb`),
Linux, Intel Xeon Platinum 8573C, CPython 3.12.16 and Intel oneMKL 2026.2.2.
Execution uses native FP64, one pinned logical CPU and one Hilbera BLAS
thread. C++, build configuration, numerical algorithms, precision and
accuracy requirements are unchanged. Model construction and coordinate
exports are outside the warm timings.

Five pairs of fresh processes alternate the two versions. Each process
reports the median of nine warm batches, with 300, 80, 300 and 80 calls per
batch for the four rows respectively. The first two timing columns are
medians across processes; the ratio is the median of the five *paired*
ratios, so it need not equal the quotient of those two medians.

| Operation | Baseline warm (µs) | Physical-space warm (µs) | Paired new / baseline | Paired range | Maximum reference error, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local coherent evolution, dimension 120 | 45.427 | 35.658 | 0.833 | 0.634–0.996 | $8.44\times10^{-17}$ |
| Nonadjacent rectangular Kraus, 66 → 88 | 250.102 | 199.844 | 0.898 | 0.660–1.044 | $6.99\times10^{-18}$ |
| Destructive measurement followed by weighted decay | 41.180 | 38.404 | 0.997 | 0.603–1.205 | $4.44\times10^{-16}$ |
| Joint trajectory, dimension 672 | 240.600 | 211.728 | 0.928 | 0.824–1.173 | $2.78\times10^{-16}$ |

The final paired measurements show no consistent warm-path regression;
they do not establish a general speedup. Even the unchanged baseline ran
roughly twice as slowly as in the preceding session, so absolute durations
should not be compared across sessions. A separate same-process comparison
of the earlier metadata candidate at `2218078` randomly alternated 41 pairs
of batches. Its paired median ratios were 0.955,
1.023, 0.954 and 0.972 respectively; all four p10–p90 ranges crossed 1.
Scheduling noise on this shared host is material at these durations.

Preparation and first endpoints are measured separately. Values are median
milliseconds, with five-process ranges in parentheses:

| Operation | Baseline preparation (ms) | New preparation (ms) | Baseline first endpoint (ms) | New first endpoint (ms) |
| --- | ---: | ---: | ---: | ---: |
| Local coherent evolution | 7.177 (5.757–12.333) | 10.752 (5.823–11.684) | 7.779 (5.760–9.612) | 5.412 (3.607–7.643) |
| Rectangular Kraus | Included in first call | Included in first call | 9.400 (4.054–18.426) | 7.904 (5.564–11.701) |
| Destructive measurement and decay | Included in first call | Included in first call | 2.438 (1.503–5.085) | 3.526 (1.586–8.403) |
| Joint trajectory | 3.994 (1.624–4.824) | 3.038 (1.734–5.861) | 4.036 (2.613–7.114) | 3.735 (1.815–5.784) |

For coherent evolution and trajectories, the first endpoint follows
explicit preparation. The other two first calls include map preparation.
The larger preparation median for local coherent evolution and larger
first measurement/decay endpoint remain visible here; warm application
does not pay preparation again. Five first calls on this noisy host do not
establish whether these preparation differences persist on another system.

The independent references are:

- A six-dimensional SciPy matrix exponential acting on two physical factors
  of dimensions 2 and 3, with spectators of dimensions 5 and 4; explicit
  index maps check the full 120-dimensional ket.
- A local 6 → 8 rectangular matrix on two nonadjacent physical factors,
  with an eleven-dimensional spectator. An independently assembled map
  checks $K\rho K^\dagger$, including complex spectator coherences, on the
  full 66 → 88 Hilbert spaces.
- An analytic two-level amplitude-decay solution after destructive
  contraction. The unnormalized output trace is 4.25; off-diagonal entries
  and the trace are checked without normalizing the branch.
- Analytic interfering amplitudes and phases for a 672-dimensional joint
  trajectory. Controlled random draws fix one jump at 0.13 µs and the final
  endpoint at 0.4 µs, retaining one survival threshold and the original
  ordered channel list.

The first candidate had a repeatable roughly 5 µs regression in the
measurement/decay path. Profiling identified repeated compound-space hashes
and `Number` ABC checks. Immutable spaces now cache their hashes and
recompute them after deserialization; common linear objects are dispatched
before the numeric ABC. A 10,000-call profile fell from 1.32 million calls /
0.763 s to 1.12 million / 0.678 s (baseline: 1.05 million / 0.651 s). Hash
cost fell from 0.059 s to 0.018 s. This changed metadata preparation, not
numerical tolerances or propagation.

A separate cold-resolution comparison at `2218078` constructs three independent sector
transitions with explicit product input and output spaces. Timing excludes
object construction, lowering and export. Across 41 randomly alternating
pairs with fresh physical identities, the baseline and new medians were
1.545 ms and 1.429 ms. The paired ratio median was 0.888, with p10–p90 of
0.370–1.491. Both agree exactly with an independent 8 × 8 reference. The
wide range does not support a quantitative speedup claim.

Structural regressions additionally check local native actions, independent
waiting factors, Kraus application without superoperator materialization,
noncontiguous invariant blocks, FP32/FP64 and coordinate-layout cache
isolation. No NV simulation, old full benchmark campaign, CUDA build or
package build was run. CUDA compatibility was reviewed at the existing
indices/gather/place/CSR and native-action boundary; GPU timings and GPU
correctness are unverified in this CPU-only environment.

## Public API

The public API review compares `5a40bc0` with `refactor/public-api` on Linux,
CPython 3.12.16 and an Intel Xeon Platinum 8573C. Both versions load the same
Release `_core.abi3.so`. The tests select native CPU, FP64, one pinned CPU
and one Hilbera BLAS thread. oneMKL is selected automatically. Matrix export
and model construction are outside the timed calls.

The two-level Hamiltonian is $H/\hbar=0.4|1\rangle\langle1|$ in rad/µs.
The decay amplitude is $L=\sqrt{0.7}|0\rangle\langle1|$ in µs$^{-1/2}$,
and the duration is 0.45 µs. Direct coherent and damped calls use
`evolve` with initial state $(|0\rangle+|1\rangle)/\sqrt2$.
The map case contracts the field outcome $\langle1_f|$ from
$|0,0_f\rangle+2i|1,1_f\rangle+0.5|0,1_f\rangle$ and applies the decay
through `evolution_map(...) @ instrument_map(...)`. Its output trace is
4.25. Each endpoint is checked against its analytic phase or amplitude-decay
solution.

Warm comparisons alternate the two Python packages in one process, with
separate module namespaces and the identical native extension. Each of four
runs uses 41 randomly ordered pairs of batches, with 250 applications per
batch. The first two columns report medians of the four run medians. The
ratio column uses the median of paired ratios within each run, then across
the four runs.

| Operation | Main warm (µs) | Public API warm (µs) | Paired new / main | Maximum coordinate error |
| --- | ---: | ---: | ---: | ---: |
| Destructive outcome followed by weighted decay | 25.031 | 25.808 | 1.031 | $2.22\times10^{-16}$ |
| Direct coherent endpoint | 19.260 | 19.246 | 0.986 | $1.14\times10^{-16}$ |
| Direct Hamiltonian and decay endpoint | 30.141 | 29.666 | 1.010 | $5.72\times10^{-17}$ |

The paired ratios varied across runs from 0.964 to 1.054 for the composed
map, 0.927 to 1.036 for coherent evolution, and 0.956 to 1.028 for damped
evolution. This shared host shows variation on the scale of these API
changes.

First-use timings use five separate processes per version and case,
alternating their order. Runtime selection precedes the timed call. The
first endpoint includes model, map and propagation preparation.

| Operation | Main first median (ms) | Public API first median (ms) | Main range (ms) | Public API range (ms) |
| --- | ---: | ---: | ---: | ---: |
| Destructive outcome followed by weighted decay | 8.461 | 9.212 | 6.618–12.808 | 4.262–11.490 |
| Direct coherent endpoint | 3.721 | 7.345 | 2.776–5.112 | 2.678–63.020 |
| Direct Hamiltonian and decay endpoint | 29.514 | 10.448 | 22.438–36.756 | 5.388–11.848 |

The first-use ranges include scheduler and module-initialization effects.
All three analytic comparisons give the same errors in both versions.
Focused tests additionally verify FP32/FP64 map arithmetic, layout
restrictions, immutable coordinates, and preservation of spectator
coherences. They prohibit superoperator materialization during structured
map application. CUDA execution requires a compatible device and was
reviewed at the shared Python dispatch and Runtime-operation boundary.

## Operator algebra on the native CPU

The comparison starts at `3b164998` and uses the same Linux Release CPU
extension, FP64, one pinned CPU and one OpenBLAS thread. The joint space
has 36 and 72 matter levels and two three-level field or spectator factors.
One collective jump records the coherent sum of emissions, and two separate
channels act when the record is occupied. The old model used explicit
operator tensor products for the record. The migrated model uses `@` and takes its
space from the input ket.

| Operation | Solver baseline | Ordinary operator algebra |
| --- | ---: | ---: |
| Generator preparation | 20.84 ms | 10.52 ms |
| First trajectory after preparation | 11.42 ms | 11.09 ms |
| Warm trajectory | 4.25 ms | 3.49 ms |
| Peak process RSS | 40.03 MiB | 39.90 MiB |

Each column is the median of three fresh processes. Each process recorded
30 warm calls after its first trajectory. Baseline preparation varied from
20.19 to 33.44 ms and migrated preparation from 10.05 to 10.80 ms.
Both models retained three ordered channels and used the factorized waiting
drift. With the same draws fixing emission at 0.13 µs, both final kets had
2-norm error `2.78e-16` against the analytic interfering amplitudes. These
figures apply to this CPU model. CUDA was outside the scope of this run.

## Second-stage space binding

The baseline is `65279f1`, the implementation is `b7493c2`. Both used the
same local Release CPU extension, CPython 3.12, FP64, LP64 OpenBLAS 0.3.29,
one BLAS thread and the same pinned logical CPU on an AMD EPYC 9V74.

| Independent rectangular factors | Baseline binding | Revised binding | Maximum entry error, both |
| ---: | ---: | ---: | ---: |
| 3 | 2.48 ms | 0.66 ms | 0 |
| 6 | 120.72 ms | 2.99 ms | 0 |
| 9 | 2,890.39 ms | 9.96 ms | 0 |

For each factor, the input is $A_i\oplus B_i$, the output is $B_i\oplus C_i$,
and each local map sends its input basis ket to $\mathrm{i}$ times the output basis ket.
All three sectors have dimension one and distinct identities. The measured
operation was `on(product, source, target=output)`, median of five fresh
space declarations at each size. Matrix inspection outside the timed region
checked the sole nonzero entry of the product and every zero. Independent
supports constrain the intermediate directly even though a local change can
also stay inside its original sum.

The trajectory used the same 36 × 72 × 3 × 3 construction described above.
The ordered list had three jump channels, the waiting propagator used tensor
factors, and random draws fixed the jump at 0.13 µs. The analytic ket error
was $2.78\times10^{-16}$ in both revisions. Each column below is the median of
five interleaved fresh processes. Each process ran one first trajectory and
30 warm trajectories. RSS is the process high-water mark.

| Operation | Baseline | Revised |
| --- | ---: | ---: |
| Prepare generator | 10.88 ms | 10.61 ms |
| First trajectory after preparation | 11.16 ms | 10.96 ms |
| Warm trajectory | 3.63 ms | 3.89 ms |
| Peak RSS | 38.32 MiB | 37.64 MiB |

The warm median increased by 7.1% in that run. A second five-process comparison
with 300 warm trajectories per process measured 3.56 and 3.87 ms. To locate
the difference, separate timed runs compared active axes, bound Hamiltonian
and collapse trees, and the native generator's coefficient and operator
groups. They matched. Preparation-cache lookup took about 0.002 ms in both
versions. In two further processes per version, timing the prepared native
action on the same grouped input gave medians of 3.24–3.30 ms and
3.26–3.35 ms respectively. These measurements establish that structural
factorization survives. The cause of the complete warm-call timing
difference remains unresolved.

## Linux CPU solver strategy

The baseline is main at `e1836c4`. Both checkouts used local Release builds on
a Linux x86-64 Xeon Platinum 8573C, GCC 14.2, CPython 3.12 and LP64 OpenBLAS
0.3.29. Reference checks used NumPy 2.5.5, SciPy 1.18.1 and the optional
QuTiP 5.3.1 adapter. Each pair used the same model, input columns, absolute intervals,
precision, tolerances and one BLAS thread. The following tables give **main →
branch** times in milliseconds unless a column specifies different units.
FP64 state actions use `rtol=1e-9` and `atol=1e-11` unless stated otherwise.
Setup excludes symbolic model construction and imports. RSS is peak process
resident memory, including loaded libraries, allocator reserves and live
results. Cache payload figures below count retained numerical objects.

### Dense amplitudes around the previous selection boundaries

For each order, sample a complex Gaussian matrix $Z$ with NumPy seed 31 and
set $H=(Z+Z^\dagger)/\sqrt d$. Propagate the first basis ket to 0.43 and
compare the first and last answers with `scipy.linalg.expm`. Each pair ran
in fresh processes pinned to the same CPU. Preparation binds and lowers the
dynamics. The interval repeats ten times after the first call. The second
call can prepare a full propagator. The steady column is the median of the
following nine calls.

| Order | Prepare (ms) | First (ms) | Second (ms) | Steady (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1.43 → 1.66 | 0.103 → 0.105 | 0.00648 → 0.00635 | 1.33 → 1.4 |
| 63 | 7.76 → 5.99 | 1.54 → 0.453 | 0.014 → 1.08 | 2.97 → 2.9 |
| 65 | 8.11 → 6.3 | 1.5 → 0.467 | 0.0111 → 0.912 | 2.9 → 3.11 |
| 72 | 7.9 → 6.35 | 1.77 → 0.569 | 0.0405 → 1.07 | 3.1 → 3.48 |
| 95 | 12.3 → 10.5 | 3.48 → 1.02 | 0.0175 → 2.07 | 5.69 → 4.1 |
| 97 | 30.4 → 11.2 | 4.97 → 0.914 | 0.0241 → 2.38 | 4.16 → 4.45 |

The largest entry difference from the independent reference across both
revisions was $5.2\times10^{-15}$. Pairwise peak RSS was 55.7–59.8 MiB.
For a separate request for the **whole** dense exponential, at order 72 the
warm median was 0.993 → 0.733 ms, and at order 144 it was 7.29 → 4.71 ms.
Those generators were $-I/2+i(X+X^\dagger)/2$ with complex Gaussian $X$
scaled by $1/\sqrt d$, seed 123, duration 1.25. Their maximum absolute
entry error was below $2.7\times10^{-15}$ on both revisions.

### Constant sparse actions and a checked eigenbasis

Both triangular families below have 1,800 coordinates with repeated pairs of
imaginary diagonal entries spanning $[-4500,4500]$. Each pair is coupled, so
the generator is defective. The thinner chain has diagonal loss 60 and
one subdiagonal of 60. The wider chain has geometrically spaced paired losses
from 0.03 to 120 and sixteen subdiagonals sharing 99% of each column's
outgoing rate. The input is one or eight normalized complex Gaussian columns,
seed 4321. Initial setup includes the CSR upload. Steady times are medians
of five batches with CPU affinity fixed. The SciPy reference is
`scipy.sparse.linalg.expm_multiply` on the same coordinates.

| Nonzeros, RHS, interval | Setup | First action | Steady action | Peak RSS (MiB) | Max abs error, branch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,599, one, 0.001 | 0.676 → 0.595 | 2.36 → 0.399 | 2.20 → 0.392 | 62.3 → 62.2 | 2.47e-16 |
| 3,599, one, 0.4 | 0.383 → 0.344 | 350 → 105 | 356 → 110 | 62.4 → 62.4 | 5.25e-15 |
| 3,599, eight, 0.02 | 1.20 → 0.550 | 144 → 90.1 | 141 → 46.0 | 63.2 → 63.1 | 1.33e-14 |
| 30,464, one, 0.4 | 3.06 → 5.26 | 550 → 661 | 592 → 590 | 61.2 → 61.0 | 5.31e-13 |
| 30,464, eight, 0.02 | 5.13 → 5.79 | 277 → 254 | 230 → 250 | 63.0 → 62.8 | 3.49e-14 |

On the same CPU, a separate 1,800-row, 19-band complex CSR product took
87.7 → 46.2 µs on one column and 717 → 380 µs on eight. Adding two
complex state arrays took 12.2 → 2.20 µs and 88.7 → 13.1 µs respectively.
These are medians of seven 80-call batches, with identical entry values
against NumPy/SciPy. The full solver times also include orthogonalization,
step selection, projections and memory allocation.

The 30,464-entry family remains expensive, with an 8.9% higher steady time
for eight RHSs in this run. Repeated pairs on this family ranged from modest
improvements to regressions. The action retains the CSR and releases its
polynomial or Arnoldi workspace at return.

For a full sparse endpoint, use $A=(-1+2i)I+0.7J$, with $J$ the lower
Jordan shift of order 576. At duration 0.05, compare all 331,776 entries
with the exact triangular exponential. Setup took 0.113 → 0.123 ms, the
first uncached matrix took 378 → 37.0 ms, and the median of five further
uncached matrices was 337 → 27.2 ms. Peak RSS was 92.7 → 69.8 MiB.
The branch's maximum entry error was $1.12\times10^{-16}$.

A separate 18-level Lindblad system admits a checked spectral basis. Here
$x$ ranges uniformly from 0 to 1, $H_{jj}=12000x_j^{1.7}$, nearest-neighbor
couplings are 3.25, and $L_{jj}=\sqrt{(1.2x_j)^{1.5}}$. The initial ket
has equal magnitudes and phases $0.31j$. Evolve its 324 density coordinates
for 45 calls cycling through durations 0.400, 0.401 and 0.402. Setup was
4.90 → 2.03 ms. The first call took 229 → 104 ms and the second took
0.420 → 219 ms as the new strategy prepared the eigensystem. Steady calls
took 0.113 → 0.112 ms. The first and last outputs agreed with a separately
assembled SciPy Lindbladian to $4.25\times10^{-12}$ or better. The retained
basis held 3,369,600 bytes and process RSS reached 72.4 → 73.3 MiB.

### Density preparation, one state and full output

Generator binding and layout preparation are timed separately. Each fresh
process evaluates one state, five repeats and then the full matrix. The two
recycling cases use a seeded random pure density (seed 852) and duration 0.32.
The independent state reference integrates the Hilbert-space density equation
with SciPy DOP853 at `rtol=1e-13`, `atol=1e-15`.

| Layout and channel | Bind | Prepare layout | First state | Steady state | First full matrix (s) | Peak after state / matrix (MiB), main → branch |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 30 levels, dense recycling | 22.4 → 8.98 | 843 → 19.7 | 5.96 → 0.675 | 4.97 → 0.532 | 5.30 → 0.374 | 144 / 144 → 76 / 108 |
| Two 24-level sectors, 1,152 retained coordinates | 2.52 → 2.96 | 51.0 → 20.3 | 2.33 → 0.300 | 1.47 → 0.263 | 3.45 → 0.407 | 79 / 223 → 77 / 109 |
| 30 levels, mixed state, all recycling suppressed | 8.61 → 8.52 | 166 → 4.60 | 5.01 → 0.410 | 3.96 → 0.0241 | 1.86 → 0.0193 | 69 / 154 → 56 / 75 |

In the first case, $H_{jj}=0.017j$ and the real and imaginary parts of the
full collapse matrix have standard deviation 0.025. In the second,
$H_{jj}=0.01j$ and adjacent levels couple at 0.31 within each sector.
$L_{jj}=0.2+0.002j$ and its upper diagonal within each sector is
$0.23+0.18i$ (here $j$ indexes the levels). The block-layout starting ket occupies the first sector. The largest absolute errors
in the resulting state or in the full matrix applied to that state were
$4.8\times10^{-16}$ across both revisions. The last case uses seed 9996,
a dense Hamiltonian and collapse matrix, and a positive rank-four input
with trace 0.83 at duration 0.42. The references are the unnormalized
$U\rho U^\dagger$ and the complete $\overline U\otimes U$ from SciPy.
Maximum branch errors were $4.2\times10^{-17}$ and $7.8\times10^{-16}$.

For a 128-level diagonal Hamiltonian with energies evenly spaced from −3
to 2, propagate all 16,384 density coordinates of a uniform superposition
through 0.42. Binding took 6.00 → 3.86 ms and layout preparation took
67.6 → 3.01 ms. The first action took 0.301 → 0.274 ms, with a median
of 0.333 → 0.243 ms for five repeats. Peak RSS was 33.4 → 31.3 MiB.
The analytic maximum entry error was $3.50\times10^{-18}$ on each revision.

### Harmonics, mutable coefficients and joint trajectories

| Workload | Prepare | First | Steady | Branch reference error |
| --- | ---: | ---: | ---: | ---: |
| Two-level cosine, finite harmonic | 1.51 → 1.48 | 0.285 → 0.247 | 0.172 → 0.173 | 4.49e-10 |
| Same cosine, opaque Python callback | 1.66 → 1.46 | 0.655 → 0.680 | 0.446 → 0.424 | 4.49e-10 |
| Noncommuting chirp and time-dependent decay, opaque callbacks | 1.74 → 2.78 | 0.708 → 0.667 | 0.562 → 0.549 | 1.66e-10 |
| Resonant one-way feed, 105 coordinates, state only | 2.44 → 2.62 | 2174 → 4.05 | 2080 → 0.0083 | 1.60e-13 |
| Eight periods plus tail, dense, 36 RHSs | 0.111 → 0.063 | 124 → 56.6 | 76.0 → 10.0 | 1.60e-11 |
| Same periods and RHSs, CSR | 0.0087 → 0.0109 | 72.3 → 49.6 | 70.2 → 8.28 | 1.60e-11 |
| 56 levels, four fixed jumps | 10.1 → 2.90 | 0.591 → 3.21 | 0.295 → 0.220 | 2.16e-14 |
| Entangled 36 × 72 × 3 × 3 ket, collective jump | 12.0 → 9.32 | 17.0 → 12.6 | 5.51 → 4.82 | 2.78e-16 |

The first two rows use $H(t)=\cos(4.5t)\sigma_x$, initial state $|0\rangle$,
and the interval [0.03, 3.93]. The reference integrates the commuting phase
analytically. The chirp uses
$H(t)=0.7\sigma_z+[0.4+\cos(1.75t^2)]\sigma_x$ and
$L(t)=[0.25+0.04\sin(t+0.2t^2)]|0\rangle\langle1|$. Its initial
density has populations 0.7 and 0.3 and upper off-diagonal entry $0.18i$.
DOP853 at relative and absolute tolerances $10^{-13}$ and $10^{-15}$ gives
the reference over [0.37, 2.77]. The chirp numbers are medians across
three fresh processes with nine warm calls per process. Peak RSS was
72.7 → 72.8 MiB. The resonant feed uses the 2+1+10 sectors in
`test_harmonic_resonance_and_silent_recycling`, angular frequency 10,000,
start 0.21, duration 0.72, `rtol=1e-10` and `atol=1e-12`. The caller
requests one state on each call. Peak RSS was 79.0 → 81.5 MiB. For period
powering, use 18 independent two-level swaps driven by $\cos(3t)$, all 36
basis columns, starting at 0.17 for eight periods plus 0.37. Both storage
forms use the analytic endpoint. The retained pair of complex FP64 period
matrices occupies 40.5 KiB. Period timings are medians across three
fresh-process pairs, each measuring nine repeats.

Both trajectory cases fix the uniforms for survival, channel selection and
the final no-event interval. Preparation includes the waiting representation.
For four jumps, use a tridiagonal $H$ with diagonal spanning $[-35,35]$ and
off-diagonal 10, and a diagonal jump with alternating signs. The four delays
are 0.08, 0.13, 0.09 and 0.17 within a window of 0.62. Check the piecewise
dense exponential against the full final ket. The second workload uses an
entangled excitation on the two larger factors and a collective jump that
writes its source into a three-level factor. Its two transition frequencies
are 7.2 and −3.5, decay rate 2, jump time 0.13 and endpoint 0.4. The
analytic comparison includes both complex amplitudes and their relative
phase. Trajectory errors in the table are ket 2-norm errors. Warm timings
are medians of 15 batches of four trajectories. Joint-case peak RSS was
66.4 → 66.1 MiB.

### Explicit maps, solves and cache charge

Use a 33-level space, $L=I$, duration 0.7 and suppress its recycling term.
For $M=I-R$ the exact matrix is $(1-e^{-0.7})I$ on 1,089 coordinates.
The solve uses a basis-state density. Both revisions return the same
matrix and solution as the analytic formula in this case. Measurements
include host export for `matrix()`. The steady statistic is the median of
three repetitions following the second call.

| Public request | Prepare | First | Second | Steady | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Export $M$ | 4.96 → 1.62 | 125 → 50.0 | 51.6 → 20.2 | 19.0 → 12.8 | 145 → 155 |
| Solve $MX=\rho$ | 4.78 → 1.56 | 54.3 → 48.4 | 0.819 → 0.694 | 0.707 → 0.715 | 84 → 102 |

A single matrix here is 18.1 MiB. Main's 16 MiB per-entry map limit excludes
it. The branch's per-execution pool charged 54.3 MiB for the expression and
its two operands, and the factor pool charged 18.1 MiB after solving. The
higher RSS and similar warm solve times illustrate the cost of keeping the
explicit results available. Cache admission is independent of preparing a
valid action on a single state.

In a separate lifetime check, 1,152 two-level models each used a fresh mutable
Python coefficient. After each batch of 192 models we released the caller's
references and collected garbage. Both revisions reached a plateau of 512
live callables. Peak RSS stayed at 18.2 → 18.3 MiB over the last three
batches. Releasing the prepared-generator pool at interpreter exit also
cleared the native-instance shutdown diagnostic in this experiment. A
callback that keeps a separately held native preparation alive through its
Python globals can still produce a shutdown diagnostic.
A weak-reference regression separately checks immediate release of an
oversized map operand when a sibling subtree already has a cached result.

The correctness suite runs locally with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q` after building
the CPU extension in Release mode. Main passed 217 tests with 63 skips.
The branch passed 250 with 79 skips, including 78 CUDA cases and one
unsupported FP32 general eigensolver case. It also tests FP32, changed callback
values across calls, defective spectra, small nonzero modes, absolute jump
times, and matrix action on columns of very different weights. The Linux
measurements above use framework models. The Windows and CUDA results in the
following sections are historical measurements on different hardware.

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
