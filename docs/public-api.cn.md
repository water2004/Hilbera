# 公共 API 参考

Hilbera 用具有身份的 Hilbert 空间、Dirac 代数、生成元、测量仪器和算符映射表达有限维量子力学。所有普通计算都自动准备数值执行。

```python
import hilbera as hb

a0, a1, b0, b1 = (hb.Ket() for _ in range(4))
A, B = hb.HilbertSpace(a0, a1), hb.HilbertSpace(b0, b1)
Xa = a0 @ hb.dag(a1) + a1 @ hb.dag(a0)
Zb = b0 @ hb.dag(b0) - b1 @ hb.dag(b1)
H = hb.MHz(0.4 * Xa + 0.2 * Zb + 0.1 * (Xa @ Zb))
psi = hb.evolve(a0 & b1, hb.coherent(H), hb.ns(100))
H_coordinates = hb.matrix(H, space=A & B)
```

完整可运行流程包括两个自旋、含时驱动、直和能级、单次随机演化、破坏性测量、带权分支及线性方程求解。[通用示例](../examples/public_api.py)

## 数学对象

| 对象 | 构造与意义 | 公开数学信息 |
| --- | --- | --- |
| `Space` | 所有 Hilbert 空间的公共类型，用于类型判断 | `dim` |
| `HilbertSpace` | `HilbertSpace(*kets)` 声明一组正交归一基矢及独立的物理空间身份 | `basis`、`dim` |
| 复合空间 | `A & B` 为有序张量积，`A \| B` 为有序直和 | `left`、`right` 均为子空间，`dim` 为维数 |
| 直和包含映射 | `S.inclusion(0)`、`S.inclusion(1)` 将左、右子空间分别嵌入 `S` | 返回具有确定端点的 `Operator` |
| `Basis` | `Basis(*vectors)` 为已有空间选择完整坐标基，空间由基矢取得，数值导出时检查正交归一性 | `space`、`vectors` |
| `Ket` | `Ket()` 声明尚待加入 HilbertSpace 的基矢标签，`ket(...)` 导入已有空间中的坐标 | `space`、`source`、`target` |
| `Bra` | `dag(psi)`，表示态矢的伴随 | `space`、`source`、`target` |
| `Operator` | Dirac 代数或 `operator(...)` 构造线性算符 | `source`、`target` |
| `Scalar` | 内积、符号时间和标量函数得到的复标量表达式 | `.conjugate()`，支持 Python `abs(...)` |
| `DensityOperator` | `density(psi)` 构造外积，`density(X)` 将方算符声明为密度候选 | `space`、`source`、`target` |
| `Dynamics` | `coherent(H)`、`dissipator(L)` 及其相加得到生成元 | `hamiltonian`、有序 `channels`，已知时的 `space` |
| `Instrument` | `Instrument({label: K, label2: (K1, K2)})` 规定可观测结果及 Kraus 分组 | 只读 `outcomes`、`source`、`target`、`refine()` |
| `MeasurementOutcome` | 全部测量结果中的不可变记录 | `outcome`、`probability`、`state` |
| `OperatorMap` | 作用于算符的线性映射，由以下映射构造函数生成 | `source`、`target`、`source_layout`、`target_layout` |
| `OperatorSpace` | `OperatorSpace(H)` 为完整算符坐标，`blocks=` 选择直和的分块对角子空间 | `space`、`blocks`、`dim`、只读 `indices`、`encode`、`decode` |

每次 `HilbertSpace` 声明产生独立身份。同维空间之间的转换需要实际的映射。每个原始 Ket 只能加入一个空间。组合表达式的总空间由输入态或计算参数确定，直接读取其端点也需要足够的空间信息。标量端点使用 `None`，例如 Ket 的定义域和 Bra 的值域。

`density(...)` 保留原来的迹。`evolve`、`sample_evolution`、`measure`、`measurement_outcomes`、`expectation` 在使用态时要求归一化及相应的物理约束。带权条件分支可直接交给 `OperatorMap`、`trace`、`matrix` 和 `partial_trace`。从分支取得归一化条件态可以显式计算 `density(X / trace(X))`，此操作要求分支权重大于零。

## 代数和空间作用

| 写法 | 数学意义 |
| --- | --- |
| `A + B`、`A - B`、`-A` | 相同最终端点上的线性组合 |
| `A @ B` | 从右到左复合，独立局域自由度由最终系统空间自动扩展 |
| `ket @ bra`、`bra @ ket` | 外积和内积 |
| `c * A`、`A / c` | 标量乘除，Dirac 表达式允许含时 `Scalar` |
| `A ** n` | 非负整数次幂，要求相同输入输出空间 |
| `dag(A)` | 伴随，交换定义域和值域 |
| `psi & phi`、`psi \| phi` | 态矢的张量积和直和堆叠，Bra 同样适用 |
| `identity(H)`、`zero(H)` | 指定空间上的恒等算符和零算符 |
| `reorder(source, target, order=...)` | 显式重排张量因子，`order` 按输出顺序列出输入因子编号，缺省保持顺序并允许重新分组 |
| `swap(A, B)` | 从 `A & B` 到 `B & A` 的交换映射 |

显式选定作用范围使用 `on(value, space, *, target=..., axes=...)`。它接受普通算符、Bra 和 OperatorMap。对于 OperatorMap，第二个参数也可以是 OperatorSpace。`axes` 是严格递增的张量因子编号元组，用于选择同一空间的重复出现。重复直和扇区由 `inclusion(index)` 选定。

例如对 A 上的方算符 X，取 `S = A | B`，`on(X ** 0, S)` 是 A 扇区的投影，`on(X, S) ** 0` 是 S 的恒等算符。确定范围会影响随后代数运算的意义。

```python
vacuum, photon = hb.Ket(), hb.Ket()
field = hb.HilbertSpace(vacuum, photon)
read = hb.on(hb.dag(photon), A & field)
insert = hb.dag(read)
```

`read` 的输入为 `A & field`，输出为 A。`insert` 保留 A 的所有振幅并插入光子态。矩形算符可用 `target=output` 明确输出总空间。OperatorMap 的输出必须具有存活的 Hilbert 空间。

## 数值导入和导出

| 操作 | 坐标及返回值 |
| --- | --- |
| `ket(entries, *, space=H)` | 接受 `(n,)` 或 `(n, 1)` 坐标，返回 Ket |
| `operator(entries, *, source=H, target=K)` | 接受 `(dim(K), dim(H))` 的密集或 SciPy 稀疏矩阵，省略 target 时使用 H |
| `operator_map(entries, *, source=H, target=K)` | 接受算符坐标矩阵，完整布局的形状为 `(dim(K)**2, dim(H)**2)`，端点也可传 OperatorSpace |
| `matrix(psi)`、`matrix(bra)`、`matrix(X)` | 返回独立的二维 NumPy 数组，形状分别为 `(n, 1)`、`(1, n)`、`(m, n)` |
| `matrix(E)` | 返回输入、输出算符坐标之间的二维 NumPy 数组 |
| `scalar_value(z, time=...)` | 返回 Python complex，接受有限普通数值或 Scalar |
| `trace(X, space=...)` | 返回 Python complex，保留未归一化迹 |
| `expectation(state, X)` | 对归一化态计算期望值，局域可观测量从输入态取得总空间 |
| `partial_trace(X, over=...)` | 对方算符线性收缩指定张量子树，Ket 输入按外积处理，保留输入权重 |
| `density_diagnostics(rho)` | 返回 `trace`、`hermiticity_error`、Hermitian 部分的 `minimum_eigenvalue` |
| `at_time(H, time, space=...)` | 固定算符的含时系数，返回保持结构的算符 |

`partial_trace(X, over=H)` 要求 H 在联合空间中唯一出现为一个张量子树。重复出现时，非空元组 `over=(0, 1)` 按空间树先取左子树，再取其右子树。该操作保留至少一个 Hilbert 自由度，整个算符的收缩使用 `trace(X)`。Ket 或 DensityOperator 输入返回 DensityOperator，普通 Operator 输入返回普通 Operator。

数值导入复制输入数据并检查形状、数值类型及有限性。`matrix` 的数组精度由所选执行环境确定，为 `complex64` 或 `complex128`。调用 `ket(matrix(psi), space=psi.space)` 可导回同一坐标。

Hilbert 空间导出接受 `source_basis=`、`target_basis=` 和瞬时时间 `time=`。`space=` 指定本次求值的总输入空间。Ket 可用 `target_basis` 选择坐标。局域 Bra 在联合空间中收缩后，可以用 `target_basis` 选择存活输出的坐标。

OperatorMap 导出接受 `space=` 或 `layout=`。传播时间由 `evolution_map` 的区间确定。两类导出分别检查其适用参数，错误的参数直接报错。

`OperatorSpace.encode(X, check=True, ...)` 返回按列堆叠的一维坐标。`decode(coords)` 返回普通算符。完整布局维数为 `n**2`，分块布局维数为各块维数平方之和。分块必须按声明顺序覆盖直和。默认拒绝有非零块间相干的输入，显式 `check=False` 对输入做分块对角投影。映射复合允许将分块坐标无损扩展到更完整坐标。

显式 `matrix(E)` 和 `solve(E, B)` 会构造超算符矩阵。完整 n 维系统的超算符有 `n**4` 个元素。普通 `E @ X` 按构成它的各个作用计算，继续使用局域、稀疏、分块和批量执行能力。

## 动力学、时间和单位

| 量或参数 | 契约 |
| --- | --- |
| Hamiltonian `H` | 传给 `coherent` 的是 `H/ħ`，单位 rad/µs |
| `MHz(x)` | 将 `H/h` 的 MHz 数值、Scalar 或 Operator 乘以 `2π` |
| `ns(x)` | 纳秒除以 1000，得到 µs |
| `duration` | 相对时长，有限且非负，单位 µs |
| `start`、`t`、`breakpoints` | 绝对时刻，单位 µs，breakpoints 严格位于本区间内部 |
| `max_step` | 正的最大积分步长，单位 µs |
| `rtol`、`atol` | 正的相对和绝对误差容限，FP64 缺省 `1e-9`、`1e-11`，FP32 缺省 `3e-5`、`3e-7` |
| 衰减率 `gamma` | 单位 µs⁻¹，以 `sqrt(gamma) * K` 传入 dissipator |

`coherent(H)` 加入 Hamiltonian 项，`dissipator(L)` 加入一个 Lindblad 通道。`dissipator(L1 + L2)` 先相加跃迁振幅，保留干涉。`dissipator(L1) + dissipator(L2)` 声明两个按顺序保存的独立通道。

| 调用 | 输入与输出 |
| --- | --- |
| `evolve(state, model, duration, ...)` | 确定性末态，纯态相干演化返回 Ket，耗散或显式 layout 返回 DensityOperator，密度输入保持密度表示 |
| `sample_evolution(state, model, duration, rng=..., ...)` | 一次随机实现的末态，Ket 输入返回 Ket，密度输入返回 DensityOperator |
| `evolution_map(model, duration, no_jump=..., ...)` | 线性算符映射，保持任意输入算符的线性权重 |

以上三个入口都支持 `start`、`breakpoints`、`max_step`、`rtol`、`atol` 及执行环境。`evolution_map` 可以从作用对象取得空间。`no_jump=L`、`no_jump=i` 或它们的可迭代组合选择省略回收项的通道，损失项继续作用。索引按原声明顺序从零开始，振幅必须唯一对应一个通道，重复使用同一振幅时使用索引。

`exp`、`sin`、`cos`、`sqrt`、`log` 接受普通数值和 Scalar，并返回符号 Scalar。`sqrt` 和 `log` 使用主复值。Python `abs(z)` 和 `z.conjugate()` 同时适用于普通复数与 Scalar。`harmonic(omega)` 表示 `exp(1j * omega * t)`，omega 单位为 rad/µs。`time_coefficient(f)` 接受 `f(absolute_time)`，原生 CPU 和 QuTiP 支持回调，CUDA 要求可编译的符号时间表达式。

## 测量与一般线性映射

`measure(state, instrument, rng=...)` 返回 `(label, conditional_state)`，`measurement_outcomes(...)` 按结果声明顺序返回 MeasurementOutcome 元组。条件态已经归一化。不可能结果的 state 为 None，耗尽全部自由度的破坏性测量也返回 None。在 measurement_outcomes 的记录中，可由 probability 区分这两种情况。一个结果含多个 Kraus 算符时对其贡献求和，纯输入可以得到混合条件态。

`Instrument.refine()` 将每个 Kraus 项定义为独立观测结果，标签成为 `(label, index)`。它改变测量可分辨的结果，适用于需要这一测量模型的情形。

| 映射操作 | 数学作用 |
| --- | --- |
| `kraus_map(K)`、`kraus_map((K1, K2))` | `X → Σ K X K†`，允许未归一化及一般复算符 |
| `instrument_map(instrument, label)` | 取指定结果的带权分支映射 |
| `identity_map(H)`、`identity_map()` | 算符上的恒等映射，后者从输入取得空间 |
| `E2 @ E1` | 先执行 E1，再执行 E2 |
| `E1 + E2`、`E1 - E2`、`c * E`、`E / c`、`-E` | 一般线性映射代数，系数为有限普通复数，除数须非零 |
| `E @ X` | 返回 Operator，保留结果的迹和完整复数坐标。恒等映射可以直接返回原输入 |
| `apply(E, X, backend=..., device=..., precision=...)` | 同一作用的显式执行环境入口 |
| `solve(E, B, space=..., layout=..., ...)` | 求 `E @ X = B`，返回普通 Operator，要求所选坐标中方阵且可逆 |

一般映射的输出按普通算符处理。完整恒等映射在沿用输入环境时直接返回原对象，因此 DensityOperator 输入会保留其类型。正性、保迹性或概率解释由具体的构造决定。固定的 Scalar 系数可以先用 `scalar_value` 求值后乘到有限时间映射上。

## 执行环境与错误

`configure(backend="native", precision="fp64", seed=7)` 更新给定的全局默认项。内置 backend 名称为 `"native"`、`"cuda"`、`"qutip"`。QuTiP 使用 FP64。`device` 仅为 CUDA 的非负设备编号，单独指定 device 会选择 CUDA。

每项设置按本次显式参数、输入驻留数值、全局默认的顺序取得。输入有冲突时显式给出冲突的设置。构造映射阶段指定的设置属于该阶段的数学计算约定，外层 `apply`、`matrix`、`solve` 的设置决定其余阶段及最终结果的环境。

`transfer(value, ...)` 返回已经驻留的数值叶子的迁移或精度转换结果，保留数学结构及权重。省略目标设置时迁移到全局默认。尚未求值的符号表达式在数值调用时选择环境。`synchronize(...)` 等待选定环境完成工作。`configure(cpu_threads=n)` 设置进程内 Hilbera 的 BLAS 线程上限，`cpu_threads()` 读取它。Intel oneMKL 与 OpenBLAS 的选择由已有后端规则完成。

每个 backend、device、precision 环境有连续随机流，`seed` 重置所选流。`sample_evolution` 和 `measure` 还接受具有 `random()` 的显式 RNG，其每次返回值应为 `[0, 1)` 中的有限实数标量。布尔值、复数和数组均会报错。需要自定义求解器时，通过 `hilbera.backends.Backend` 扩展动力学接口。[后端契约](architecture.md#numerical-boundary)

空间不兼容和位置歧义抛出 `SpaceError`，形状、数值和参数错误抛出 TypeError 或 ValueError，数值求解或后端不可用抛出有说明的运行时错误。显式选择不支持的精度或后端会报错。

所有已构成的数学对象按不可变值使用，导出的 NumPy 数组独立于内部数据。Ket 标签在加入 HilbertSpace 时取得一次空间身份。符号模型可序列化，相关模型、符号态和通道选择器应作为一个对象图一起保存。对数值演化得到的驻留态，先用 `matrix` 导出坐标并连同空间声明保存，恢复时使用 `ket` 或 `operator`，密度态再用 `density` 声明。驻留 Runtime 资源本身不支持 pickle，数值缓存由执行层管理。完整迁移关系和本轮验证边界见审查记录。[公共 API 审查](public-api-audit.cn.md)
