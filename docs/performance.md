# Native performance

These timings compare the Python Native implementation at `f85d9bb` with
the C++ and CUDA implementations on Windows, Python 3.12, an Intel
i7-12700K and an NVIDIA RTX 2000 Ada (CUDA 13.2, driver 596.36). The reference
and default CPU figures use one CPU thread. The same model, initial state,
intervals, basis order and collapse decomposition were used for every
backend. FP64 used `rtol=1e-9`, `atol=1e-11` for adaptive steps. FP32
used its defaults and was checked against the FP64 reference.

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
lasted 0.45 µs. With the optional OpenBLAS 0.3.34 build, the warm CPU FP64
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
the timing when choosing between FP32 and FP64.

### Stiff block regression

An external 72-level model with 1,800 active density coordinates stress-tests
long-time propagation. A closed ground sector can use Hamiltonian propagation
when all other sectors are empty. This shortcut is unavailable if 18% of the
initial density is excited and 2% is in a metastable sector. With this mixed
input, durations of 0.40 and 0.41 µs, and requested `rtol=1e-8`, the baseline
with four OpenBLAS threads took 3.74 s at the first endpoint after 0.21 s of
model preparation, and 6.4 ms per warm endpoint. Native spectral preparation
took 14.4 s with four OpenBLAS threads and 4.32 s on CUDA, after model
preparation of 55 and 113 ms respectively. Reusing it cost 7.1 ms and 1.40 ms
per endpoint, with entry differences within $2.2\times10^{-12}$ of the
baseline. Default CPU without LAPACK took about 57 s per endpoint on the
general sparse flow, with a $5.3\times10^{-8}$ entry difference at 0.40 µs.
At `rtol=1e-9`, the optional CPU and CUDA spectral paths also reject their
residual bound and use the general sparse flow. No populated sector is dropped.
