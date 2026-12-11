# Hilbera

[English](README.md)

Hilbera 用态矢、算符、演化生成元和测量仪器描述有限维量子系统。C++17 核心持有数学对象、结构分析和数值执行，Python 提供公共建模接口。下面从两个自旋的哈密顿量出发，计算演化、测量概率和带权条件态。

[公共 API 参考](docs/public-api.cn.md) · [完整可运行示例](examples/public_api.py) · [通用数学示例](examples/math_completeness.py) · [数学完整性研究](docs/mathematical-completeness-study.cn.md)

[系统性结构研究](docs/systematic-structure-study.cn.md) · [数值核心研究](docs/numerical-core-study.cn.md) · [实际性能](docs/performance.md)

[精确低秩与收缩](docs/exact-low-rank-study.cn.md) · [高级数值算法](docs/advanced-numerics-study.cn.md) · [可运行示例](examples/advanced_numerics.py)

## 安装与配置

Windows 和 manylinux x86-64 的 CPU wheel 自带 LP64 OpenBLAS 和 LAPACK。Intel x86-64 处理器自动使用随依赖安装的 LP64 oneMKL，其它处理器使用 OpenBLAS。适用于 CPython 3.11 起带 GIL 的常规版本。正式发布后用 `pip install hilbera` 安装，不会下载 CUDA 依赖。

**CUDA wheel 暂只支持 Windows x86-64。** 用 `pip install "hilbera[cuda]"` 安装匹配的 CUDA 伴随包及 NVIDIA 运行库，再用 `hb.configure(backend="cuda", precision="fp64")` 选择后端。需要 Turing 或更新架构的 NVIDIA 显卡，以及支持 CUDA 13.2 或更新版本的驱动；无需 CUDA Toolkit、编译器或手动配置 DLL 路径。PyPI 发布前可[安装本地构建产物](docs/distribution.md#cuda-wheel)。

用 `python -m pip install ".[arrays]"` 从源码构建。需要 CPython 3.11 或更新版本、C++17 编译器、CMake 3.26 或更新版本，以及启用 LAPACK 的 LP64 OpenBLAS。若 OpenBLAS 不在默认搜索路径，可用 CMake 的 `CMAKE_PREFIX_PATH` 指定安装位置。Windows 源码构建可通过 `HILBERA_BLAS_DLL_DIR` 指定运行时 DLL 目录。

Linux/macOS 隔离构建会安装精确整数和有理数所需的 Boost 头文件。Windows 源码构建需安装 `>=1.87,<2` 的 Boost 头文件，并将 `BOOST_ROOT` 指向包含 `boost/` 的目录，或设置 CMake `HILBERA_BOOST_ROOT`。不需要编译 Boost 库，也不增加 Boost 共享运行库依赖。

`arrays` 提供 `matrix` 所用的 NumPy 导入导出接口，演化和测量不依赖它。安装 `.[qutip]` 可使用 FP64 的 QuTiP 参考后端。

也可以在 Windows 或 Linux 上从源码构建 CUDA 后端，需要兼容的 NVIDIA 驱动和 CUDA Toolkit：

```sh
python -m pip install ".[arrays]" --config-settings cmake.define.HILBERA_CUDA=ON --config-settings cmake.define.CMAKE_CUDA_ARCHITECTURES=native
```

Windows 使用 CUDA 工具链支持的 MSVC，并确保进程能加载工具链 DLL（通常通过 `CUDA_PATH`）。为别的显卡构建时，将 `native` 换成目标架构列表。

```python
import hilbera as hb

hb.configure(backend="native", precision="fp64", seed=7)
# hb.configure(backend="cuda", device=0, precision="fp32", seed=7)
# hb.configure(backend="qutip", precision="fp64", seed=7)
```

初始缺省值是原生 CPU、FP64。每次计算先采用显式的 `backend=`、`device=` 和 `precision=`，其余设置先从输入数值对象继承，再使用全局缺省值。多个输入有冲突时，须显式指定冲突的设置。单独指定设备编号即选择 CUDA；例如 `hb.configure(device=0)` 会切换缺省后端，同时保留原有精度。QuTiP 使用 FP64。自定义求解器适配器的扩展接口为 `hilbera.backends.Backend`。

显式切换会迁移本次计算所需的数据，原对象保持原来的存储。同一块 GPU 上的 FP32/FP64 转换在设备上完成。`hb.transfer(value, backend=..., device=..., precision=...)` 显式迁移已驻留的数值数据。省略目标时迁往全局缺省环境。基矢和导入后冻结的坐标在参与数值计算时使用该次计算的执行环境。`matrix` 显式把坐标导出到主机。每个执行环境的随机流由演化和测量连续使用。要复现跨环境的随机过程，可以分别为用到的环境设定种子，或向抽样操作显式传入 `rng`。

`hb.configure(cpu_threads=2)` 设置 Hilbera 在当前进程中的 BLAS 线程上限，`hb.cpu_threads()` 返回上限。默认沿用所用数值库的启动设置，再按可用逻辑核数限幅。oneMKL 的线程限制只在 Hilbera 调用时生效；Windows wheel 的 OpenBLAS 到第一次并行调用才建线程池。多进程跑独立轨迹时，在各 worker 的初始化函数中调用 `hb.configure(cpu_threads=1)` 即可。源码构建若与其它库共用同一个系统 OpenBLAS 实例，也会共用它的线程设置。

## 统一 Native 核心

空间和表达式在创建时就取得 Native 表示。核心持有持久物理身份、精确配置
Decision/Product DAG、真实映射端点和共享的不可变表达式节点。组合局域算符
直接构造这一份数学图，演化继续使用已有句柄；用户不需要预先编译模型，Python
也不维护另一套数学执行体系。

精确系数与支撑证明、可达坐标、压缩驻留数组、有限乘积和、数值准备及有界缓存
均由核心管理。数学维数和配置数使用任意精度整数，合法符号空间可以大于任何
可分配数组；真正请求数值坐标或存储时才检查容量。CPU 与 CUDA 共享数学对象、
结构证明和执行选择，设备相关工作集中在数值 Runtime。

Python 负责运算符语法、公共类型、NumPy 导入导出、用户回调、任意测量标签，
以及 QuTiP 和自定义 Backend 的边界。纯 Native 工作释放 GIL。涉及已知驻留
输入的跨 Runtime 调用按统一顺序取得锁，同 Runtime 回调可以重入。回调临时访问
另一个 Runtime、且与正在执行的反向锁请求冲突时，会抛出可恢复异常，不重试回调
或重放随机数。所有权和并发边界见[公共执行契约](docs/public-api.cn.md#执行环境保存和错误)
及[架构文档](docs/architecture.md)。

同一 Native 核心还提供[稳定 QR/SVD 与外积收缩](docs/stable-factorization-study.cn.md)、
[具有全域证书的结构化预条件求解](docs/preconditioned-solvers-study.cn.md)，以及
[三角指数和有界刚性含时传播](docs/advanced-propagation-study.cn.md)。框架自动选择
适用执行路径，保留误差和设备边界，不默认截断秩，也不要求用户选择内部求解器。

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

psi0 = hb.joint(e1, n0)
psi = evolve(psi0, coherent(MHz(H_mhz)), ns(20))
H_matrix = matrix(H_mhz, space=electron & nucleus)
```

`Sz` 只定义在电子空间，`Iz` 只定义在核空间。演化从 `psi0` 得到联合物理系统；`electron & nucleus` 与 `nucleus & electron` 是同一空间，`hb.joint(e1, n0)` 与 `hb.joint(n0, e1)` 是同一物理态。`Sz @ Iz` 是联合空间中的 $S_z\otimes I_z$，`nu_e * Sz` 自动成为 $\nu_e S_z\otimes\mathbb I_n$。`MHz(...)` 把 $H/h$ 从 MHz 转为求解器使用的 $H/\hbar$，单位 rad/µs。

每个独立自旋都有持久的空间身份。整个 Hilbert 空间由这些身份所组成的合法配置决定：张量积描述独立自由度共同存在，直和描述可以量子叠加的正交配置。交换顺序、改变括号以及按分配律展开都不改变空间。`electron & electron` 会报错，第二个独立自旋需要另行声明空间；直和中重复同一物理配置也会报错。演化从输入态取得联合空间；单独检查矩阵时用 `space=electron & nucleus` 提供完整系统。只有两个局域算符时，框架仍不会猜测它们应当属于张量积还是直和。

已有数值坐标时，用 `hb.ket(amplitudes, space=electron)` 导入态矢，用 `hb.operator(entries, source=electron)` 导入方阵。矩形算符还需给出 `target=`。默认坐标由物理配置族的规范因子化表示确定，原始空间内部按基矢声明顺序排列；按分配律等价的空间采用同一默认数组坐标。`hb.Basis(*vectors)` 则显式给出一组有序正交归一坐标基。导出用 `source_basis=`、`target_basis=`；导入态矢用 `basis=`，导入算符用 `source_basis=`、`target_basis=`。导入时一次转换到统一内部坐标，后续物理计算复用这些坐标。空间序列化现为 schema 3，保存持久身份、Native 配置 DAG 和原始基顺序。schema 1、2 明确拒绝，应先用旧版本导出坐标，再按原来的显式基底导入。

## 联合态、概率权重与显式归一化

`joint()` 组合独立系统，并完整保留每个输入内部的关联。Ket、Bra 和局域混态使用同一入口：

```python
psi_e = hb.normalize(e0 + .5j * e1)
psi_n = hb.normalize(n0 + n1)
psi_product = hb.joint(psi_e, psi_n)
bra_product = hb.joint(dag(psi_e), dag(psi_n))

rho_e = .6 * hb.density(e0) + .4 * hb.density(e1)
rho_n = .7 * hb.density(n0) + .3 * hb.density(n1)
rho_product = hb.joint(rho_e, rho_n)
rho_with_pure_factor = hb.joint(hb.density(psi_e), rho_n)

K_filter = .8 * (e0 @ dag(e0)) + .4 * (e1 @ dag(e1))
filtered = K_filter @ rho_product @ dag(K_filter)
filter_weight = hb.trace(filtered).real
conditional = hb.normalize(filtered)

ket_branch = K_filter @ psi_product
ket_weight = hb.norm(ket_branch)**2
ket_conditional = hb.normalize(ket_branch)
```

输入必须有完整物理空间，且不同输入不能含有重复或重叠的自由度。输入应同为 Ket、同为 Bra 或同为密度态；纯态与混态组合时由 `density()` 明确转换。`joint()` 保留已有精确乘积、有限乘积和、压缩坐标及因子内部关联，不在输入之间额外创造关联，也不改变权重。Ket/Bra 的 `&` 已删除；空间的 `&`、`|` 和 Ket/Bra 原有直和 `|` 保留。

`norm()` 是 Ket/Bra 的 Hilbert 范数。`normalize()` 将向量除以范数，将密度除以正实迹；零范数、零迹、非有限值和非法密度会报错，密度数值验证采用所选精度。零向量的 `norm()` 为零。普通 Operator 没有被猜测为某种范数或迹归一化；只有确实要作为密度使用时才用 `density(X)` 声明候选。归一化继承驻留设备与精度，通过局域缩放和完整 Gram 收缩保持结构；它能平衡极小乘积权重，但不能恢复已经因舍入丢失的数据。

Native 表达式分别记录密度角色、严格证明、数值验证、用户声明与未知性质。正性保持的和、非负倍、完整 `K @ rho @ dag(K)`、联合密度及可证明完全正的映射会传递相应证据。单位迹是另一项性质；减法、任意复数倍和一般坐标映射没有密度保证。上述操作都不自动归一化。`evolve`、`expectation` 仍要求归一化输入；保留 `filtered` 权重的传播写作 `evolution_map(...) @ filtered`。

电子空间上的态不能因为下一步操作需要电子与核，就自动变成联合态。加入核态应使用 `joint()` 或明确的制备映射；普通局域算符仍可从已有态取得系统并自动扩展，合法的制备、收缩和局域 Kraus 作用继续成立。

## 原生本征态与本征子空间

本征分解直接返回带原始物理空间身份的 Ket：

```python
system = electron & nucleus
energies, states = hb.eigh(MHz(H_mhz), space=system)
Q = states[0] @ dag(states[0]) + states[1] @ dag(states[1])
omega_rot = 1.7
frame = hb.identity(system) - Q + hb.harmonic(-omega_rot) * Q
H_rot = MHz(H_mhz) - omega_rot * Q

complex_values, right_states = hb.eig(Sp + .2j * Sz)
```

这里分解的是 H/ħ，本征值单位为 rad/µs。`eigh()` 返回两个元组：升序实本征值与归一化本征态。厄米性按所选精度数值验证；容许的舍入缺陷使用厄米部分，并对原输入检查残差。独立张量和及严格不变分块复用局域分解，本征态保留乘积结构或紧凑支撑。未解析的局域表达式需要 `space=`；非自映射不能作普通本征分解，含时算符应先用 `at_time()` 冻结。

本征态相位以及简并子空间内部的基底都不唯一。选择整个本征子空间后求外积和，其投影不依赖这些基底选择；如何按重叠识别物理支路由实验代码决定。数值接近的本征值不会自动合并成严格简并。`eig()` 返回按实部、虚部排序的复本征值和归一化右本征态；非正规或不可对角化算符的结果不保证正交或线性无关，小后向残差也不保证病态问题的前向误差很小。

`hb.eigh(H, k=4, which="lowest")` 请求最低四个厄米本征对；`which="highest"` 请求最高四个，两种结果都按本征值升序返回。不提供 `k` 时仍计算完整谱。稀疏子空间路径检查真实残差、正交性及完整定义域上的数值谱计数，再接受全局极值；独立张量和只生成所需组合。请求边界穿过简并子空间时返回所需数量的正交子集，不自动扩大为整个简并空间。未收敛时明确失败，不返回未标记的残缺结果。内部目标、一般非厄米部分谱和广义本征问题仍未提供；稠密回退有有限预算。数值误差和全局计数的支持条件见[高级数值研究](docs/advanced-numerics-study.cn.md)。

## 自发跃迁：主方程与单条轨迹

若电子和核分别发生独立跃迁，取 $L_e=\sqrt{\gamma_e}|e_0\rangle\langle e_1|$、$L_n=\sqrt{\gamma_n}|n_0\rangle\langle n_1|$：

$$
\dot\rho = -i[H/\hbar,\rho] + \mathcal D[L_e]\rho + \mathcal D[L_n]\rho,
\qquad
\mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L,\rho\}.
$$

```python
from math import sqrt
from hilbera import dissipator, sample_evolution, expectation

L_e = sqrt(0.10) * (e0 @ dag(e1))  # 跃迁率单位为 1/µs
L_n = sqrt(0.01) * (n0 @ dag(n1))
dynamics = coherent(MHz(H_mhz)) + dissipator(L_e) + dissipator(L_n)

rho = evolve(psi0, dynamics, ns(100))
Iz_mean = expectation(rho, Iz)
psi_shot = sample_evolution(psi0, dynamics, ns(100))
```

两项 `dissipator` 保留两个独立跳跃通道。`evolve` 解主方程，返回平均密度算符；`sample_evolution` 抽取一次随机演化，只返回末态。传入混合态时，单次演化保持密度算符表示。`expectation(rho, Iz)` 计算 $\operatorname{Tr}[\rho(\mathbb I_e\otimes I_z)]$，只需给出核算符 `Iz`。

下一次数值计算会继承输入态的后端和精度。

```python
psi32 = sample_evolution(psi_shot, dynamics, ns(20), backend="native", precision="fp32")
psi32 = sample_evolution(psi32, dynamics, ns(20))
Iz_mean32 = expectation(psi32, Iz)
```

安装 CUDA 伴随包后，将第一行改为 `backend="cuda"`，这三次计算都在同一块 GPU 上完成。后续调用可以传 `backend="native", precision="fp64"` 切回 CPU。此处模型不含时。对于含时驱动，各段需要用 `start=` 给出绝对起始时刻。

高斯包络与载波可直接用符号时间 `t` 表达。这里时间用 µs，$\omega$ 用 rad/µs，$\Omega$ 用 MHz：

```python
from hilbera import cos, exp, t

Sx = (Sp + Sm) / 2
Omega, omega, phi = 1.4, 8.0, 0.2
t0, sigma = 0.30, 0.08
H_drive_mhz = Omega * exp(-((t - t0) / sigma)**2 / 2) * cos(omega * t + phi) * Sx
psi_shot = sample_evolution(psi_shot, dynamics + coherent(MHz(H_drive_mhz)), ns(500), start=ns(100))
```

原生 CPU 和 CUDA 直接在积分器中求值这些系数。`time_coefficient(f)` 可在 CPU 或 QuTiP 上执行 Python 回调；CUDA 会明确报错。Native 分段表达式直接提供可分析的断点：

```python
pulse = hb.piecewise((.20, .24, 1.5), (.24, .30, .7 * hb.cos(omega * hb.t)))
pulsed = coherent(MHz(H_mhz + pulse * Sx))
psi_pulsed = evolve(psi0, pulsed, .4, start=.1)
```

每个三元组是 `(start, end, value)`，区间为绝对时间的左闭右开 `start <= t < end`，单位 µs。端点必须有限且满足 `start < end`；输入次序任意，可相邻但不能重叠。区间外及间隙使用 `default=0`。分段值与默认值均可为数值或 Scalar，其中 `t` 始终是原绝对时间，进入新段不会重置载波相位。普通加乘保留组合断点和各段的常量、有限谐波结构，无需为上例重复传 `breakpoints` 或按脉宽设置 `max_step`。

`start=` 仍描述物理起点，`rtol=`/`atol=` 描述精度要求，`max_step=` 是可选高级控制。对于不透明回调，仍需通过 `breakpoints=` 提供已知突变，并按需限制步长；框架不能自动发现隐藏的全部突变或快速变化。原生内部时间分段保持同一个随机生存过程和通道顺序。两种精度各有默认容差，时间和标量相位始终用双精度；小失谐、极小概率或严格容差宜使用 FP64。

模型首次计算时自动准备，后续复用结构证明和数值准备。原生执行将严格可达坐标
与局域张量作用结合，Ket 和算符可以在多次调用之间保留紧凑 Runtime 数组。
未保存的坐标具有明确的零语义，返回对象的完整物理空间不变。演化、Kraus 作用、
局域测量和偏迹可以继续使用这种存储；新生成元能够连接更多坐标时自动扩大。
不规则支撑及跨扇区相干均保留，直和空间并不意味着密度算符是块对角的

对 `psi = hb.joint(psi_A, psi_B)`，普通 `evolve` 能直接传播已有局域因子。有限个乘积态
的相干叠加、局域混态的乘积，也可以在有计算收益时持续保留。范数及集体跳跃
权重包含完整 Gram 交叉项。随机轨迹仍使用一个联合生存阈值和原始有序通道；
FP32 随机过程在压缩生存概率会破坏相位精度时保留原有等待执行

执行器比较完整、联合受限和局域受限张量问题的准备、批量及数据搬运成本。
乘积和的管理与收缩开销过大时自动展开，不截断非零振幅或 Schmidt 系数。
`matrix` 是明确的完整导出边界；`matrix(E)` 和 `solve(E, rhs)` 始终保留完整
映射定义域。公共调用没有布局或存储开关。实现范围、实测收益与退化见
[统一结构化执行研究](docs/structured-execution-study.cn.md)，通用用法见
[结构化执行示例](examples/structured_execution.py)

在 `evolution_map` 中，`no_jump=L_e` 选择该振幅唯一对应的衰减通道。同一振幅若被声明为两个独立通道，可用从零开始的序号分别选择。例如，`no_jump=1` 仅去掉第二个通道的跃迁回收项，两个通道的损失项均保留。

## 光场测量：读出光子，留下物质态

设联合态为 $|\Psi\rangle=(|e_0,0\rangle+|e_1,1\rangle)/\sqrt 2$。探测结果 $m$ 对应光场的 bra，未归一化的电子末态为：

$$
|\widetilde\psi_m\rangle = (\mathbb I_e\otimes\langle m|)|\Psi\rangle,
\qquad p_m = \|\widetilde\psi_m\|^2.
$$

```python
from hilbera import Instrument, density, instrument_map, measure, measurement_outcomes, trace

vacuum, photon = Ket(), Ket()
field = HilbertSpace(vacuum, photon)
joint = hb.normalize(hb.joint(e0, vacuum) + hb.joint(e1, photon))
read_light = Instrument({0: dag(vacuum), 1: dag(photon)})

outcome, electron_after = measure(joint, read_light)
branches = measurement_outcomes(joint, read_light)

click = instrument_map(read_light, 1)
rho_click = click @ density(joint)
p_click = trace(rho_click).real
```

`measure` 抽取一个测量结果，并返回该结果所对应的归一化电子态。用 `measurement_outcomes` 可以取得所有测量分支，本例中两者的概率均为 $1/2$。点击映射从输入密度算符取得联合空间。测掉光场后，电子空间上的带权算符为 $\rho_{\rm click}=\mathcal I_1(\rho)$，其迹就是点击概率 $p_1=1/2$。单个 Kraus 算符可直接传入，同一结果包含多个 Kraus 算符时，用元组列出，各项贡献相加。

点击后只剩电子空间。可以接上一段电子自发衰减，演化过程中仍保留点击的概率权重：

```python
from hilbera import evolution_map, solve

wait = evolution_map(dissipator(L_e), ns(20))
read_then_wait = wait @ click
rho_after_wait = read_then_wait @ density(joint)
recovered = solve(wait, rho_after_wait)
```

复合映射按顺序作用，`trace(rho_after_wait)` 仍为 $1/2$。解方程 $\mathrm{wait}(X)=\rho_{\rm after}$ 可以恢复衰减前的带权算符。`solve(E, rhs)` 要求映射在完整数学定义域上为方形且可逆；右端只有部分非零坐标不会缩小这个定义域。若需显式选择结果的执行环境，可用 `apply(E, rho, precision="fp64")`。各阶段显式指定的设置仍然有效。

### 用普通线性方程表示重复尝试

设 R 是失败重启映射，A 是接受映射。在级数收敛时，最终接受态为 $A\sum_{n\geq0}R^n\rho=A(I-R)^{-1}\rho$。直接使用实际算符映射恒等及通用求解：

```python
retry = .25 * hb.kraus_map(Sp + Sm)
accept = .75 * hb.identity_map(electron)
retry_input = .2 * hb.density(e1)
accumulated = hb.solve(hb.identity_map(electron) - retry, retry_input,
                       rtol=1e-9, atol=0)
accepted = accept @ accumulated
accepted_weight = hb.trace(accepted).real  # 0.2，保留输入权重
```

此处 R 是幺正通道的四分之一，级数在完整算符空间收敛。Native `solve` 自动选择共享的局域张量因子、包括单向耦合在内的稀疏分块、完整稀疏 LU、经过证明的矩阵无关迭代或有界稠密分解，并复用准备。CPU 稠密与稀疏因子均检查数值条件和残差；一般直接求解不要求先获得符号可逆性证明。矩阵无关路径须先取得完整域上的收缩证明；仅对一个右端迭代收敛不能证明映射可逆。未激活的奇异块仍会报错，不支持的大问题明确拒绝，不静默使用伪逆。加法和复合中的公共恒等旁观因子由映射作用与求解共享，但一般张量映射和的逆不被假定为可分解。

`solve(..., rtol=None, atol=None)` 的默认相对容差为 FP64 的 `1e-9`、FP32 的 `3e-5`，绝对容差默认零，避免极小分支权重被默认绝对误差掩盖。保留乘积和的路径按整体 Frobenius 范数检查原映射残差，包含所有交叉项；Sylvester 路径也检查完整原方程的 Frobenius 残差，其他一般数组路径使用最大模残差，数值分解的多右端检查逐列进行。残差、解误差、剩余失败概率是不同量，联系它们需要条件性或可证明收缩界。`solve` 不归一化结果，也不一般性保证正性；证明逆映射保持正性时才传递密度证据。算法、缓存和填充边界及实测见[数值核心研究](docs/numerical-core-study.cn.md)，结构能力与跨操作复用见[系统性结构研究](docs/systematic-structure-study.cn.md)。

`matrix(read_then_wait, space=joint.space)` 导出一个 $4 \times 16$ 的 NumPy 数组。四维输入空间上的全部算符按列堆叠后有 16 个坐标，二维电子输出空间上的算符有 4 个坐标。直接用 `@` 作用不需要构造这个矩阵。反过来，`hb.operator_map(entries, source=joint.space, target=electron)` 可以导入覆盖完整输入、输出算符空间的超算符坐标。先作用于一个具有特殊支撑的输入，不会改变该映射以后的 `matrix(E)`、`solve(E, rhs)` 或其他输入的作用。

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
initial_optical = optical.inclusion(G) @ g
psi_exciting = evolve(initial_optical, coherent(MHz(H_opt_mhz)), ns(25))
```

共振脉冲制备 $(|g\rangle-i|e_y\rangle)/\sqrt 2$。这里 `initial_optical` 提供了完整的直和空间；单独计算 `D @ g` 时，结果仍在 `E` 中。直和局域项在其余扇区为零，`Jg @ dag(Jg)` 是基态投影，其中 `Jg = optical.inclusion(G)`，`identity(optical)` 则是整体恒等算符。因此，先取局域零次幂再扩展，与先扩展再取整体零次幂，仍是不同的数学操作。`U_ground + identity(E)` 在激发态扇区保持单位作用。

同一个核自由度可以出现在两个互斥的电子配置中：

```python
shared = (G & nucleus) | (E & nucleus)
assert shared == (G | E) & nucleus
assert hash(shared) == hash((G | E) & nucleus)

common_nuclear = matrix(Iz, space=shared)
ground_nuclear = matrix(hb.identity(G) @ Iz, space=shared)
rho_electronic = hb.partial_trace(hb.density(hb.joint(psi_exciting, n0)), over=nucleus)
```

`Iz` 在两个配置中的同一个核上作用，`identity(G) @ Iz` 将作用限定在基态扇区。
这里的偏迹保留基态与激发态之间的相干，自动数值降维同样保留输入已有或生成元
能够产生的相干。任何空间都可使用 `S.inclusion(A)` 取得配置子空间 A 的
包含映射，不要求 S 最初通过直和语法构造

如果模型需要一个确实消除 G/E 扇区间相干的操作，用扇区投影明确声明：

```python
Jg, Je = shared.inclusion(G & nucleus), shared.inclusion(E & nucleus)
Pg, Pe = Jg @ dag(Jg), Je @ dag(Je)
dephase = hb.kraus_map((Pg, Pe))
rho_dephased = dephase @ hb.density(hb.joint(psi_exciting, n0))
```

这个映射执行 $\mathcal P(X)=P_gXP_g+P_eXP_e$，保留扇区内部的相干和迹，
其定义域是完整的 End(shared)。它的完整矩阵是奇异的，不能因为某个右端恰好
块对角就用 `solve` 将它反演。旧的 `OperatorSpace`、布局参数和 encode/decode
已移除。真正只定义在受限算符子空间上的旧映射，需要明确的数学扩域或保留旧版
处理，不会自动补零扩大定义域。具体迁移见[公共 API 迁移表](docs/public-api.cn.md#旧手动布局接口迁移)

### 局域跃迁与光子记录

设 `D` 是物质跃迁，`write = photon @ dag(vacuum)` 将光场从真空变为有光子。`dissipator(D @ write)` 作用于声明的物质与光场联合空间。两条不可区分路径的振幅可以写入同一个 `dissipator(D_A @ write_A + D_B @ write_B)`。分别调用两次 `dissipator` 则保留两个独立通道及其顺序。

Ket 插入独立自由度，Bra 收缩对应自由度，两者服从同一个局域映射规则：

```python
matter = electron & nucleus
psi_joint = vacuum @ psi0
psi_matter = dag(vacuum) @ psi_joint
J = vacuum @ hb.identity(matter)
K = hb.dag(J)
rho_joint = hb.kraus_map(vacuum) @ hb.density(psi0)
rho_branch = hb.kraus_map(hb.dag(photon)) @ rho_joint
```

`J` 从物质空间映到物质与光场的联合空间，`K` 是它的伴随。旁观自由度的振幅与相干均保留。密度分支的迹保留概率权重；上例从真空测得光子的分支为零。这些写法使用普通线性代数，不需要张量轴或空间绑定命令。矩形映射需要指定端点时，可以写 `identity(output) @ D @ identity(source)`。复数域这一张量单位与任何另行声明的一维物理空间都不同；收缩全部自由度后得到 Scalar，可用 `scalar_value` 检查。

自动插入要求所有输入配置均缺少该光场，自动收缩要求它是整个输入的共同张量因子。
若该自由度只在部分配置中存在，应通过真实输入、输出端点说明所需操作。已经声明
完整局域复合端点的映射，不会被无声截断成总系统中存在的那部分配置。
详见[局域映射规则](docs/operator-binding.cn.md)及[物理配置表示](docs/physical-configurations.cn.md)。

## 开发

运行 `python -m pip install -e ".[tests]"` 和 `python -m pytest`；CUDA 检查需要对应扩展和可用设备。
空间推断、数值执行和缓存的职责见 [架构文档](docs/architecture.md)。
`_core` 主扩展持有共有数学、结构证明、数值状态和执行计划。可选 `_cuda` 伴随
扩展只提供 CUDA Runtime，必须同时匹配私有 C++ Runtime ABI 和构建工具链。
原生演化和测量会利用模型已有的稀疏性及局域张量结构。
当前所有权、准备成本及端到端结果见[完整 Native 核心研究](docs/native-core-study.cn.md)；
此前的[结构化执行研究](docs/structured-execution-study.cn.md)保留对应阶段的历史数据。
大型量子轨迹的内存占用、刚性密度传播的首次准备与重复耗时，以及 CPU 和 CUDA 的误差对比见 [性能报告](docs/performance.md)。
许可证：[MIT](LICENSE)。
