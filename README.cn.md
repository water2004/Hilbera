# Hilbera

[English](README.md)

Hilbera 用态矢、算符和演化生成元描述有限维量子系统。以下例子逐一对照物理公式和代码。

安装：`python -m pip install .`。需要 Python 3.11 或更新版本。

## 电子与核：从超精细哈密顿量到演化

以两个自旋 $1/2$ 为例。电子和核各有一组基矢，初态为 $|e_1\rangle\otimes |n_0\rangle$。取自旋算符无量纲、频率用 MHz：

$$
\frac{H}{h} = \nu_e S_z + \nu_n I_z
+ A_\parallel S_z I_z + \frac{A_\perp}{2}(S_+I_- + S_-I_+).
$$

```python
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
```

`Sz` 只定义在电子空间，`Iz` 只定义在核空间。演化从 `psi0` 得到因子顺序后，`Sz @ Iz` 是联合空间中的 $S_z\otimes I_z$，`nu_e * Sz` 自动成为 $\nu_e S_z\otimes\mathbb I_n$。`MHz(...)` 把 $H/h$ 从 MHz 转为求解器使用的 $H/\hbar$，单位 rad/µs。

没有态作为上下文时，可以用 `matrix(H_mhz, space=electron & nucleus)` 检查矩阵，或用 `on(H_mhz, electron & nucleus)` 得到作用空间已确定的算符。框架按基矢所属空间匹配，维数相同也不会混用；位置有歧义时，例如同一空间在 `electron & electron` 中出现两次，可以用 `Sz & identity(electron)` 指定左侧。

## 自发跃迁：主方程与单条轨迹

若电子和核分别发生独立跃迁，取 $L_e=\sqrt{\gamma_e}|e_0\rangle\langle e_1|$、$L_n=\sqrt{\gamma_n}|n_0\rangle\langle n_1|$：

$$
\dot\rho = -i[H/\hbar,\rho] + \mathcal D[L_e]\rho + \mathcal D[L_n]\rho,
\qquad
\mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L,\rho\}.
$$

```python
from math import sqrt
import numpy as np
from hilbera import dissipator, evolve_once, expectation

L_e = sqrt(0.10) * (e0 @ dag(e1))  # 跃迁率单位为 1/µs
L_n = sqrt(0.01) * (n0 @ dag(n1))
dynamics = coherent(MHz(H_mhz)) + dissipator(L_e) + dissipator(L_n)

rho = evolve(psi0, dynamics, ns(100))
Iz_mean = expectation(rho, Iz)
psi_shot = evolve_once(psi0, dynamics, ns(100), rng=np.random.default_rng(7))
```

两项 `dissipator` 保留两个独立跳跃通道。`evolve` 解主方程，返回平均密度算符；`evolve_once` 抽取一次随机演化，只返回末态。传入混合态时，单次演化保持密度算符表示。`expectation(rho, Iz)` 计算 $\operatorname{Tr}[\rho(\mathbb I_e\otimes I_z)]$，只需给出核算符 `Iz`。

有时变包络时，可用 `time_coefficient(f) * X` 表示 $f(t)X$。`start=` 指定绝对时间，`breakpoints=` 指定段内已知的不连续点，`max_step=` 限制积分步长。`compile(dynamics, space=electron & nucleus)` 可先绑定空间并复用求解器；默认使用 QuTiP，`backend=NATIVE` 选择 SciPy 后端。确定性密度演化可以在编译时用 `layout=` 选定其表示。

## 光场测量：读出光子，留下物质态

设联合态为 $|\Psi\rangle=(|e_0,0\rangle+|e_1,1\rangle)/\sqrt 2$。探测结果 $m$ 对应光场的 bra，未归一化的电子末态为：

$$
|\widetilde\psi_m\rangle = (\mathbb I_e\otimes\langle m|)|\Psi\rangle,
\qquad p_m = \|\widetilde\psi_m\|^2.
$$

```python
from hilbera import Instrument, density, instrument_map, measure, trace

vacuum, photon = Ket(), Ket()
field = HilbertSpace(vacuum, photon)
joint = ((e0 & vacuum) + (e1 & photon)) / sqrt(2)
read_light = Instrument({0: (dag(vacuum),), 1: (dag(photon),)})

outcome, electron_after = measure(joint, read_light, rng=np.random.default_rng(7))

click = instrument_map(read_light, 1)
rho_click = click @ density(joint)
p_click = trace(rho_click).real
```

`measure` 按概率抽样，返回结果和归一化的条件态。最后三行从输入密度算符取得联合空间，测掉光场后返回电子空间中的 $\rho_{\rm click}=\mathcal I_1(\rho)$，其迹就是点击概率 $p_1=1/2$。同一结果有多个 Kraus 项时，各项的贡献相加。

点击后只剩电子空间。可以接上一段电子自发衰减，演化过程中仍保留点击的概率权重：

```python
from hilbera import compile, evolution_map

wait = evolution_map(dissipator(L_e), ns(20))
read_then_wait = compile(wait @ click, space=joint.space)
rho_after_wait = read_then_wait @ density(joint)
```

映射保留 Kraus 算符、演化时间和组合关系。确定上下文后，查询 `source` 和 `target` 只解析空间，不运行求解器。`compile` 准备可复用的计算；确实需要超算符矩阵时，再调用 `read_then_wait.matrix()`。对于坐标维度相同的映射，`E.solve(rhs)` 通过矩阵分解求解；若无法从右侧算符唯一确定输入空间，就传入 `space=` 或 `layout=`。`OperatorSpace` 用来指定坐标布局，例如直和空间中的不变分块。

## 基态与激发态：直和中的光学跃迁

设 $G=\operatorname{span}\{|g\rangle\}$、$E=\operatorname{span}\{|e_x\rangle,|e_y\rangle\}$。偶极 $D=|e_y\rangle\langle g|$ 从 $G$ 映到 $E$。在直和 $G\oplus E$ 上，Hilbera 将它放进基态到激发态的非对角块：

$$
\widetilde D=J_e D J_g^\dagger,
\qquad \frac{H_{\rm opt}}{h}=\frac{\Omega}{2}(\widetilde D+\widetilde D^\dagger).
$$

```python
g, ex, ey = Ket(), Ket(), Ket()
G = HilbertSpace(g)
E = HilbertSpace(ex, ey)
optical = G | E

D = ey @ dag(g)
Omega = 10.0  # MHz
H_opt_mhz = Omega / 2 * (D + dag(D))
initial_optical = optical.left @ g
psi_exciting = evolve(initial_optical, coherent(MHz(H_opt_mhz)), ns(25))
```

共振脉冲制备 $(|g\rangle-i|e_y\rangle)/\sqrt 2$。这里 `initial_optical` 提供了完整的直和空间；单独计算 `D @ g` 时，结果仍在 `E` 中。直和的局域项在其余扇区为零，所以 `on(identity(G), optical)` 是基态投影。需要激发块上也有单位算符时，显式写 `H_ground | identity(E)`。同一空间有多个可作用的位置时，需要明确指定扇区或因子。

## 开发

运行 `python -m pip install -e ".[tests]"` 和 `python -m pytest`。
空间推断的规则、两种后端的职责见 [架构文档](docs/architecture.md)。
许可证：[MIT](LICENSE)。
