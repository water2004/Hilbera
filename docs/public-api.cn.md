# 公共 API 参考

Hilbera 用具有独立身份的物理空间、线性映射、生成元和测量仪器描述有限维量子系统。
数值计算自动准备。当前入口共 54 个导出名，本轮没有增加公共绑定或配置管理 API。
当前空间契约及迁移说明见[物理配置重构](physical-configurations.cn.md)；上一轮删除
旧接口的历史迁移表保存在[物理空间重构](physical-space.cn.md)。

```python
import hilbera as hb

a0, a1, b0, b1 = (hb.Ket() for _ in range(4))
A, B = hb.HilbertSpace(a0, a1), hb.HilbertSpace(b0, b1)
Xa = a0 @ hb.dag(a1) + a1 @ hb.dag(a0)
Zb = b0 @ hb.dag(b0) - b1 @ hb.dag(b1)
H = hb.MHz(.4 * Xa + .2 * Zb + .1 * (Xa @ Zb))
assert A & B == B & A
psi = hb.evolve(b1 & a0, hb.coherent(H), hb.ns(100))
H_coordinates = hb.matrix(H, space=A & B)
```

[完整可运行示例](../examples/public_api.py)展示通用空间、局域作用、演化、测量、
带权分支及线性求解。

## 数学对象及身份

| 对象 | 构造与含义 | 数学信息 |
| --- | --- | --- |
| `Space` | 所有 Hilbert 空间及标量张量单位的共同类型 | `dim`、`inclusion(subspace)` |
| `HilbertSpace` | `HilbertSpace(*kets)` 声明独立物理身份和正交归一基矢 | `basis`、`dim` |
| 张量空间 | `A & B`，组合同时存在的独立物理配置 | `parts`、`dim` |
| 直和空间 | `A \| B`，合并互不重复、可以量子叠加的正交配置 | `parts`、`dim` |
| 包含映射 | `S.inclusion(A)`，A 的全部配置须为 S 的配置子集 | 确定的 `source`、`target` |
| `Basis` | `Basis(*vectors)`，已有物理空间的一组有序坐标基 | `space`、`vectors` |
| `Ket` | `Ket()` 声明未归属的基矢；代数和 `ket` 得到一般态矢 | `source` 为标量张量单位，`target` 和 `space` 为 H |
| `Bra` | `dag(psi)`，H 到标量张量单位的映射 | `source`、`target`、`space` |
| `Operator` | 普通代数或 `operator` 构造 H 到 K 的一般线性映射 | `source`、`target` |
| `Scalar` | 内积、含时系数、完全收缩后的复标量 | `source`、`target` 均为张量单位，`.conjugate()` |
| `DensityOperator` | `density(psi)` 或 `density(X)`，保留原权重的密度候选 | `space`、`source`、`target` |
| `Dynamics` | `coherent(H)`、`dissipator(L)` 和加法得到的生成元 | `hamiltonian`、按声明顺序的 `channels`、已知时的 `space` |
| `Instrument` | 按可分辨结果分组的 Kraus 映射 | 只读 `outcomes`、自然 `source/target`、`refine()` |
| `MeasurementOutcome` | 结果记录 | `outcome`、`probability`、归一化 `state` |
| `OperatorMap` | 算符空间之间的线性映射 | `source/target`、`source_layout/target_layout` |
| `OperatorSpace` | 完整 End(H) 或指定分块子空间的坐标 | `space`、`blocks`、`dim`、`indices`、`encode/decode` |

原始空间以持久的独立身份判等，维数相同不代表空间相同。整个空间由合法配置族
决定，交换律、结合律和分配律均自然成立

```python
S1 = (G | E) & N
S2 = (G & N) | (E & N)
assert S1 == S2
assert hash(S1) == hash(S2)
```

张量积要求两端的原始身份集合独立，`A & A`、`(A | B) & A` 都报错。
直和要求配置不重复，`A | A`、`((A | B) & N) | (A & N)` 都报错。不会通过
集合去重改变维数。不同互斥配置可以共享同一个 N；配置本身不是经典概率分支

复合对象的 `parts` 是从配置族恢复的规范因子结构，不保存用户书写时的构造树。
没有公开 left/right、整数轴选择或 reorder。不同顺序或因子化写法构造的同一
物理态可以直接相加、作用、演化和测量。独立基矢只能在首次 HilbertSpace 声明时
获得一次物理归属

标量端点现在返回真正的张量单位对象，显示为 `UNIT`，不再返回 None。它与
`HilbertSpace(Ket())` 这种有身份的一维物理空间不同。常规计算无需单独导入单位
对象；例如 `f.source` 已给出 Ket 的标量定义域，`kraus_map(f) @ 1` 可以直接制备。
UNIT 是包含空配置的空间，也可以成为 `UNIT | A` 中的一个真实正交扇区

## 线性映射及局域作用

| 写法 | 含义 |
| --- | --- |
| `X + Y`、`X - Y`、`-X` | 相同最终端点的线性组合 |
| `X @ Y` | 从右到左复合，已有物理上下文决定合法局域扩展 |
| `a @ dag(b)` | 从 b.space 到 a.space 的外积映射 |
| `dag(a) @ b` | 同一空间上的内积；不同物理空间不能假装成内积 |
| `c * X`、`X / c` | 数值或符号 Scalar 的乘除 |
| `Scalar @ X`、`X @ Scalar` | 张量单位的局域作用，按标量乘法处理 |
| `Operator ** n` | 非负整数幂，必须具有或能够确定同一输入、输出空间 |
| `dag(X)` | 交换映射端点并取伴随 |
| `a & b`、`a \| b` | 显式乘积态或直和态；Bra 同样支持 |
| `identity(H)`、`zero(H)` | 有明确数学空间的恒等和零映射 |

普通算符不提供 `&` 或 `|`。多个独立局域算符的和与积仍需要实际联合空间确定
张量积或直和结构，不能仅凭局域项猜测。这个信息通常已由输入态提供。
Scalar 的幂继续接受数值或符号 Scalar 指数，不受算符整数幂的限制。

```python
vacuum, photon = hb.Ket(), hb.Ket()
field = hb.HilbertSpace(vacuum, photon)
joint = vacuum @ psi
matter = hb.dag(vacuum) @ joint
J = vacuum @ hb.identity(A & B)
K = hb.dag(J)
rho_joint = hb.kraus_map(vacuum) @ hb.density(psi)
rho_branch = hb.kraus_map(hb.dag(photon)) @ rho_joint
```

J 的定义域是 A&B，值域是 A&B&field，K 反向收缩。旁观自由度的全部相干保留。
自动插入要求所有配置均缺少 field，自动收缩要求 field 是整个输入的共同张量
因子。field 仅在部分配置中存在时自动推断报错。条件收缩或空配置到占据配置的
跃迁使用真实的输入、输出端点或包含映射表达。销毁一个自由度后，可以再用同一
身份插入

公开 `on` 已删除。普通计算使用其输入空间；需要固定一般矩形外端点时，用实际
恒等映射构成 `identity(T) @ X @ identity(S)`。直和中明确的投影是
`J_A @ dag(J_A)`，其中 `J_A = S.inclusion(A)`。局域 `X**0` 在 S 上扩展得到
A 扇区投影；整体算符取零次幂得到 `identity(S)`。

`Nop` 在 `S=(G & N)|(E & N)` 中自然作用于两个配置中的同一个 N，等价于
`I_(G|E) tensor Nop`。仅在 G 扇区作用使用 `identity(G) @ Nop`。已有复合端点
的算符保留其完整范围；一般 `X:A|B -> A|B` 不会自动压缩到只含 A 的空间。
完全找不到局域作用范围时会报错

同一映射在所有合法旁观上下文中的作用合成为一个完整振幅。显式给定完整端点时，
整个端点缺席的其他上下文贡献为零；一个被触及的复合端点仅有部分配置时则报错。
普通局域复合保留真实中间端点，不假定任意局域扩展都保持乘法。
仍有不同真实输出解释时需要补充数学端点。[详细端点规则](operator-binding.cn.md)

旧 `swap(A, B)` 只代表坐标重排，现已移除。真正的交换量子门可以用明确对应的
基矢构造，例如 `sum(|j_A,i_B><i_A,j_B|)`；同维数本身不指定这种对应关系。

## 数值导入、导出及偏迹

| 调用 | 坐标和结果 |
| --- | --- |
| `ket(entries, space=H, basis=None)` | 导入 `(n,)` 或 `(n,1)` 幅度，保留范数 |
| `operator(entries, source=H, target=K, source_basis=None, target_basis=None)` | 导入矩形密集或稀疏坐标；省略 K 使用 H |
| `operator_map(entries, source=H, target=K)` | 导入列堆叠超算符坐标，端点可使用 OperatorSpace |
| `matrix(psi/bra/X)` | 导出独立二维 NumPy 数组，行对应输出、列对应输入 |
| `matrix(E)` | 导出 OperatorMap 的算符坐标矩阵 |
| `scalar_value(z, time=...)` | 返回 Python complex，支持普通有限数值和 Scalar |
| `trace(X, space=...)` | 方映射的迹，支持 Scalar，保留权重 |
| `expectation(state, X)` | 归一化物理态的平均值，输入态提供局域观测量的系统 |
| `partial_trace(X, over=H)` | 证明完整输入为 R&H 后收缩 H，包括跨配置共同因子 |
| `density_diagnostics(rho)` | 迹、Hermitian 误差及 Hermitian 部分最小本征值 |
| `at_time(X, time, space=...)` | 固定普通算符的含时系数，保留结构 |

原始默认坐标按基矢声明顺序；组合默认坐标由配置族恢复的规范因子结构决定。
`A & B` 与 `B & A`，以及 `(G|E)&N` 与 `(G&N)|(E&N)` 的默认数组坐标相同。
需要 B 在外层、A 在内层的数值排列时，
直接使用 `Basis(*(b & a for b in B.basis for a in A.basis))`。导出传
`target_basis=` 或 `source_basis=`；导入使用相应 Basis，一次转换到统一内部坐标。
`ket(matrix(psi), space=psi.space)` 是默认坐标往返。

`matrix` 对 Hilbert 线性映射接受 `space=`、`source_basis=`、`target_basis=` 和
`time=`。例如 `matrix(vacuum, space=A)` 显式导出 A 到 A&field 的插入矩阵。
对 OperatorMap 接受 `space=` 或 `layout=`；传播区间已保存在映射中，不能另传
瞬时时间或 Hilbert Basis。Scalar 使用 scalar_value，不强制生成 1×1 矩阵。

数值导入复制输入并校验形状、类型和有限性。替代 Basis 校验正交归一性。
导出数组精度为所选环境的 complex64 或 complex128。相等物理空间的默认坐标
直接兼容；自行准备了其他坐标排列的数组，必须在导入时声明相应 Basis

偏迹不接受整数轴或树路径。`over=A & C` 可以收缩 A&B&C 中的 A 和 C；
`partial_trace(rho, over=N)` 在 `(G&N)|(E&N)` 上返回 G|E 上的算符，包括
G/E 非对角块的偏迹。若 N 只在部分配置中存在，则拒绝普通偏迹，不替换成扇区
投影或条件收缩。普通 Operator 输入返回普通 Operator；Ket 或密度输入返回密度
候选，保留原权重。收缩全部自由度得到 Scalar；对 UNIT 偏迹保留原算符

`OperatorSpace(H, blocks=(A | C, B))` 可以表达 H=A|B|C 的非连续分块。
`OperatorSpace((G|E)&N, blocks=(G&N, E&N))` 与以分配形式构造总空间的布局
完全相同。blocks 必须是全部配置的完备、互不重叠划分；分块列表顺序是算符
坐标顺序，包含在布局及缓存身份中。encode 默认拒绝块外相干；`check=False`
明确请求分块投影，decode 补零恢复普通方算符。演化还会验证所声明分块是否被
生成元保持，不因空间具有直和结构而自动删去相干。完整布局使用列堆叠，维数 n²；
分块布局维数为各块维数平方之和。UNIT 上的布局支持 Scalar 的 encode/decode

显式 `matrix(E)` 或 `solve(E,B)` 会请求完整算符坐标矩阵。n 维系统的完整
超算符有 n⁴ 个元素，常规 `E @ X` 继续使用分阶段、局域、稀疏及批量作用。

## 动力学与测量

| 参数或调用 | 契约 |
| --- | --- |
| `coherent(H)` | H/ħ，单位 rad/µs |
| `dissipator(L)` | 一个独立通道；L 包含平方根跃迁率，单位 µs⁻¹/² |
| `MHz(x)` | H/h 的 MHz 数值、Scalar 或 Operator 乘以 2π |
| `ns(x)` | 纳秒除以 1000，转为 µs |
| `duration` | 有限、非负相对时长 |
| `start`、`t`、`breakpoints` | 绝对时刻，单位 µs；breakpoints 严格位于区间内部 |
| `max_step` | 正的最大积分步长 |
| `rtol/atol` | FP64 默认 1e-9/1e-11，FP32 默认 3e-5/3e-7 |
| `evolve(state, model, duration, ...)` | 确定性末态；纯态相干演化返回 Ket，耗散演化或显式 layout 返回密度 |
| `sample_evolution(state, model, duration, rng=..., ...)` | 单次随机末态，保留输入的纯态或密度表示 |
| `evolution_map(model, duration, no_jump=..., space=..., layout=..., ...)` | 保留权重的一般线性作用，可从输入自动取得系统 |
| `measure(state, instrument, rng=...)` | `(label, normalized_state)` |
| `measurement_outcomes(state, instrument)` | 按结果声明顺序返回全部 MeasurementOutcome |

`dissipator(L1 + L2)` 先加振幅，再形成耗散项，保留交叉干涉。
`dissipator(L1) + dissipator(L2)` 则保留两个独立、有序通道。`no_jump=L` 或
`no_jump=i` 选择省略的回收项，损失项仍保留；多个选择器可用可迭代对象。
同一振幅重复声明时必须用原始通道序号，不能据空间排列调整通道顺序。
同一个 L 作用于多个配置时仍是一个通道；其扩展的不同作用块不会自动拆开。
Kraus 同样计算完整扩展振幅的 `K X K†`，保留不同旁观配置之间的相干

`exp/sin/cos/sqrt/log`、Python `abs`、`.conjugate()` 和 `harmonic(omega)`
构造 Scalar，原生求值保留。`time_coefficient(f)` 的 Python 回调只支持 CPU
和 QuTiP，CUDA 明确报错。时间及相位保持双精度。

Instrument 的单项或多项 Kraus 可以是 Ket、Bra、Operator、Scalar 或有限数值。
同一仪器中所有结果的 Kraus 项必须有共同输出空间；不支持按标签改变剩余物理
空间。完整性在测量时检查。`Instrument.refine()` 返回
把每个 Kraus 项分开的新仪器，标签变为 `(label,index)`。

可能结果的条件态已归一化。完全破坏性测量的可能结果返回值为 1 的 Scalar，零概率
结果返回 None。归一化单位标量也可作为制备仪器的输入。分支映射返回原始权重，
这与条件态的归一化严格区分。

完整 Bra 收缩的 Scalar 是复振幅；完整 Kraus 收缩的 Scalar 是算符上的分支权重。
`density(Scalar)` 将它视为 UNIT 上已有的算符并保留原值，不自动取模平方。
Scalar 可继续用于测量和算符映射；`evolve`、`sample_evolution` 的态输入仍为
Ket 或 DensityOperator，不提供空系统动力学入口。

## 算符空间映射

| 操作 | 数学意义 |
| --- | --- |
| `kraus_map(K, source=..., target=...)` | X → Σ KXK†，可插入或收缩自由度 |
| `instrument_map(instrument, label, source=..., target=...)` | 指定结果的带权分支 |
| `identity_map(H)`、`identity_map()` | 完整或指定布局的恒等映射，缺省由输入确定 |
| `E2 @ E1` | 按先 E1 后 E2 的顺序复合 |
| `E1 ± E2`、`c * E`、`E/c`、`-E` | 一般线性组合，c 为有限普通复数 |
| `E @ X`、`apply(E, X, backend=..., device=..., precision=...)` | 普通算符或 Scalar 上的线性作用，保留权重 |
| `solve(E, B, space=..., layout=..., ...)` | 求 E(X)=B，要求所选坐标矩阵方形且可逆 |

构造时可用 Space 或 OperatorSpace 声明端点。先在 A 上构造有限演化映射再扩展
到 A|B，会只保留 A 扇区；在 A|B 上演化局域生成元则保留 B 的单位演化与相干。
端点声明承担这个数学区别，不需要另一次空间绑定。

完整局域 OperatorMap 在每一对旁观坐标所对应的算符块上作用，包括 G/E 这样的
跨配置非对角块。因此 N 上的一般线性映射在 `(G|E)&N` 与 `(G&N)|(E&N)` 上
得到相同结果；差、复数倍和转置等作用也不需要转成 Kraus 分解

已声明在受限分块 OperatorSpace 上的有限映射，不自动补全到额外旁观系统。
需要相应分块计算时，在映射构造处明确提供总系统的分块布局。

一般映射返回普通 Operator，完全收缩返回 Scalar；完整恒等映射在无环境覆盖时
可原样返回输入。`density(X)` 不改变迹，归一化态计算在使用时验证正性和单位迹。
从非零带权分支取得归一化密度可显式使用 `density(X / trace(X))`。

## 执行环境、保存和错误

`configure` 仅修改给定项。内置 backend 为 native、cuda、qutip；QuTiP 只使用
FP64。每次操作先取显式设置，再取唯一驻留输入设置，最后取全局默认。device
单独给出时选择 CUDA。冲突、不可用后端和不支持的精度明确报错。

`transfer` 显式迁移数值对象，不改变权重、空间身份或规范坐标。`synchronize`
等待设备完成。`configure(cpu_threads=n)` 与 `cpu_threads()` 管理、读取已有
BLAS 线程策略；oneMKL/OpenBLAS 选择规则保持。随机流属于各执行环境，seed
只重置选定流；显式 rng.random() 必须返回 [0,1) 中有限实标量。

符号对象图可序列化，持久身份和规范坐标关联得以保存，跨进程恢复后仍保持判等及
坐标契约。与模型关联的通道选择器应一起保存。不兼容的旧空间格式明确拒绝；
先用旧版本导出坐标，再通过原坐标 Basis 导入。驻留 Runtime 资源不直接 pickle，
先导出数组并保存对应空间

SpaceError 表示物理端点不兼容或真实歧义；TypeError/ValueError 表示类型、坐标
或参数不合法；执行环境和数值求解失败提供运行时错误。自定义后端仍使用
`hilbera.backends.Backend`。[架构和数值边界](architecture.md)
