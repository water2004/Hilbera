# Hilbera

[中文](README.cn.md)

Hilbera is a finite-dimensional quantum mechanics library. The examples below put the physical equation next to the corresponding code.

Install this checkout with `python -m pip install .`. Python 3.11 or later is required.

## Electron–nuclear hyperfine Hamiltonian

For two spin-$1/2$ degrees of freedom, define the electronic and nuclear spin operators in their own spaces. Use dimensionless spin operators and frequencies in MHz:

$$
\frac{H}{h} = \nu_e S_z + \nu_n I_z
+ A_\parallel S_z I_z + \frac{A_\perp}{2}(S_+ I_- + S_- I_+).
$$

~~~python
from hilbera import HilbertSpace, Ket, MHz, coherent, dag, evolve, matrix, ns

e0, e1 = Ket(), Ket()
electron = HilbertSpace(e0, e1)
n0, n1 = Ket(), Ket()
nucleus = HilbertSpace(n0, n1)

Sz = (e0 @ dag(e0) - e1 @ dag(e1)) / 2
Iz = (n0 @ dag(n0) - n1 @ dag(n1)) / 2
Sp = e0 @ dag(e1)
Ip = n0 @ dag(n1)
Sm, Im = dag(Sp), dag(Ip)

nu_e, nu_n = -5.0, -0.53
A_parallel, A_perp = 2.16, 2.70
H_mhz = (
    nu_e * Sz + nu_n * Iz
    + A_parallel * (Sz @ Iz)
    + A_perp / 2 * (Sp @ Im + Sm @ Ip)
)

psi0 = e1 & n0
psi = evolve(psi0, coherent(MHz(H_mhz)), ns(20))
H_matrix = matrix(H_mhz, space=electron & nucleus)
~~~

The input state $|e_1\rangle\otimes|n_0\rangle$ establishes the factor order. In that space, `Sz @ Iz` means $S_z\otimes I_z$, and `nu_e * Sz` means $\nu_e S_z\otimes\mathbb I_n$. `MHz(...)` converts $H/h$ in MHz to $H/\hbar$ in rad/µs.

Use `on(H_mhz, electron & nucleus)` to bind the joint space before a calculation. Space identity, rather than dimension, determines which factor an operator acts on. If the same space occurs twice, use an explicit placement such as `Sz & identity(electron)` to select the left factor.

## Independent decay channels

Take $L_e=\sqrt{\gamma_e}|e_0\rangle\langle e_1|$ and $L_n=\sqrt{\gamma_n}|n_0\rangle\langle n_1|$. The Lindblad equation is

$$
\dot\rho = -i[H/\hbar,\rho] + \mathcal D[L_e]\rho + \mathcal D[L_n]\rho,
\qquad
\mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L,\rho\}.
$$

~~~python
from math import sqrt
import numpy as np
from hilbera import dissipator, evolve_once, expectation

L_e = sqrt(0.10) * (e0 @ dag(e1))  # Rate in inverse microseconds
L_n = sqrt(0.01) * (n0 @ dag(n1))
dynamics = coherent(MHz(H_mhz)) + dissipator(L_e) + dissipator(L_n)

rho = evolve(psi0, dynamics, ns(100))
Iz_mean = expectation(rho, Iz)
psi_shot = evolve_once(psi0, dynamics, ns(100), rng=np.random.default_rng(7))
~~~

Each `dissipator(...)` adds its own channel. `evolve` returns the deterministic ensemble state; `evolve_once` returns the endpoint of one realization. A mixed input stays in the density-operator representation. `expectation(rho, Iz)` computes $\operatorname{Tr}[\rho(\mathbb I_e\otimes I_z)]$ from the local nuclear observable.

Write a time-dependent term $f(t)X$ as `time_coefficient(f) * X`, with $t$ in microseconds. Use `start=` for absolute time, `breakpoints=` for known discontinuities, and `max_step=` to bound the integration step. Use `compile(dynamics, space=electron & nucleus)` to prepare a model for repeated calls. QuTiP is the default backend; pass `backend=NATIVE` to select SciPy. For deterministic density evolution, `layout=` can be set at compilation.

## Photon measurement and conditional state

For $|\Psi\rangle=(|e_0,0\rangle+|e_1,1\rangle)/\sqrt 2$, a photon-number measurement contracts only the field factor:

$$
|\widetilde\psi_m\rangle=(\mathbb I_e\otimes\langle m|)|\Psi\rangle,
\qquad p_m=\|\widetilde\psi_m\|^2.
$$

~~~python
from hilbera import Instrument, density, instrument_map, measure, trace

vacuum, photon = Ket(), Ket()
field = HilbertSpace(vacuum, photon)
joint = ((e0 & vacuum) + (e1 & photon)) / sqrt(2)
read_light = Instrument({0: (dag(vacuum),), 1: (dag(photon),)})

outcome, electron_after = measure(joint, read_light, rng=np.random.default_rng(7))

click = instrument_map(read_light, 1)
rho_click = click @ density(joint)
p_click = trace(rho_click).real
~~~

`measure` samples an outcome and normalizes the remaining electron state. In the last three lines, the input density supplies the joint space. The click map removes the field and returns $\rho_{\rm click}=\mathcal I_1(\rho)$ on the electron space, with trace $p_1=1/2$. An outcome with several Kraus terms sums their contributions without sampling a Kraus index.

A follow-up decay acts on the electron space returned by `click`, with the click probability still in the trace:

~~~python
from hilbera import compile, evolution_map

wait = evolution_map(dissipator(L_e), ns(20))
read_then_wait = compile(wait @ click, space=joint.space)
rho_after_wait = read_then_wait @ density(joint)
~~~

The map retains its Kraus operators, evolution intervals, and composition. Once the context is known, `source` and `target` describe the Hilbert spaces without running a solver. `compile` prepares reusable actions; use `read_then_wait.matrix()` only when you explicitly need the superoperator matrix. For a square map, `E.solve(rhs)` uses a coordinate factorization. If the output cannot determine the input space uniquely, pass `space=` or `layout=`. An `OperatorSpace` selects coordinates, such as invariant direct-sum blocks.

## Optical driving across a direct sum

Let $G=\operatorname{span}\{|g\rangle\}$ and $E=\operatorname{span}\{|e_x\rangle,|e_y\rangle\}$. The dipole $D=|e_y\rangle\langle g|$ maps $G$ to $E$. In the declared direct sum $G\oplus E$, Hilbera places the dipole in the corresponding off-diagonal block:

$$
\widetilde D=J_e D J_g^\dagger,
\qquad \frac{H_{\rm opt}}h=\frac{\Omega}{2}(\widetilde D+\widetilde D^\dagger).
$$

~~~python
g, ex, ey = Ket(), Ket(), Ket()
G = HilbertSpace(g)
E = HilbertSpace(ex, ey)
optical = G | E

D = ey @ dag(g)
Omega = 10.0  # MHz
H_opt_mhz = Omega / 2 * (D + dag(D))
initial_optical = optical.left @ g
psi_exciting = evolve(initial_optical, coherent(MHz(H_opt_mhz)), ns(25))
~~~

The resonant pulse prepares $(|g\rangle-i|e_y\rangle)/\sqrt 2$. Here `initial_optical` supplies the direct-sum context; `D @ g` by itself still returns a ket in `E`. A local ground-state operator is zero on the other sectors, so `on(identity(G), optical)` is the ground-state projector. Use `H_ground | identity(E)` when the excited block should instead have an identity. If a space can be reached in more than one way, select the sector or factor explicitly.

## Development

Run `python -m pip install -e ".[tests]"` and `python -m pytest`.
See [the architecture](docs/architecture.md) for the placement rules and backend contract.
Hilbera is distributed under the [MIT License](LICENSE).
