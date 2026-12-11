# 公共 API 参考

Hilbera 用具有独立身份的物理空间、线性映射、生成元和测量仪器描述有限维量子系统。
数学对象由 Native 核心持有，数值计算自动准备。公共导出集中于 `hilbera.__all__`，普通演化
自动选择有效坐标，不提供公共布局对象或优化开关。当前六项通用数学能力见
[数学完整性研究](mathematical-completeness-study.cn.md)，最新共享结构与数值能力见
[系统性结构研究](systematic-structure-study.cn.md)、[数值核心研究](numerical-core-study.cn.md)、
[精确外积与收缩](exact-low-rank-study.cn.md)和[高级数值研究](advanced-numerics-study.cn.md)，核心所有权见
[完整 Native 核心研究](native-core-study.cn.md)。更早的公共接口迁移见
[旧手动布局接口迁移](#旧手动布局接口迁移)，此前的数学依据和测量保留在
[统一结构化执行研究](structured-execution-study.cn.md)。空间表示
见[物理配置重构](physical-configurations.cn.md)，更早的接口历史保存在
[物理空间重构](physical-space.cn.md)

```python
import hilbera as hb

a0, a1, b0, b1 = (hb.Ket() for _ in range(4))
A, B = hb.HilbertSpace(a0, a1), hb.HilbertSpace(b0, b1)
Xa = a0 @ hb.dag(a1) + a1 @ hb.dag(a0)
Zb = b0 @ hb.dag(b0) - b1 @ hb.dag(b1)
H = hb.MHz(.4 * Xa + .2 * Zb + .1 * (Xa @ Zb))
assert A & B == B & A
psi = hb.evolve(hb.joint(b1, a0), hb.coherent(H), hb.ns(100))
H_coordinates = hb.matrix(H, space=A & B)
```

[完整可运行示例](../examples/public_api.py)展示通用空间、局域作用、演化、测量、
带权分支及线性求解。[通用数学示例](../examples/math_completeness.py)完整展示联合态、
归一化、性质保持、分段驱动、本征子空间和反馈级数求解。

## 联合态、归一化与性质证据

| 调用 | 输入、返回及数学定义 |
| --- | --- |
| `joint(*states)` | 至少一个输入，同为 Ket、同为 Bra 或同为 DensityOperator；返回同类联合态 |
| `norm(state, *, backend=None, device=None, precision=None)` | Ket/Bra 的 Hilbert 范数，返回 Python float |
| `normalize(state, *, backend=None, device=None, precision=None)` | Ket/Bra 除以范数，DensityOperator 除以正实迹；返回同类态 |

`joint(*states)` 用已有独立态构造联合系统，支持同类 Ket、Bra 或密度算符；
纯态与混态混用时先显式调用 `density(psi)`。输入内部的关联、物理身份和权重
保留，不在不同输入之间额外产生关联。每个输入都须有明确完整空间；自由度重复、
重叠子系统、混合输入种类、普通算符和 Scalar 都不能作为这一联合构造的输入。
Ket/Bra 的旧 `&` 已移除，空间的 `&`、`|` 和 Ket/Bra 原有直和 `|` 保留。

```python
psi = hb.joint(hb.normalize(a0 + 2j*a1), b0)
bra = hb.joint(hb.dag(a0), hb.dag(b0))
rho_A = .6*hb.density(a0) + .4*hb.density(a1)
rho_B = .7*hb.density(b0) + .3*hb.density(b1)
rho = hb.joint(rho_A, rho_B)
rho_with_pure_factor = hb.joint(hb.density(a0), rho_B)
```

数学定义为

\[
\|\psi\|=\sqrt{\langle\psi|\psi\rangle},\qquad
\operatorname{normalize}(\psi)=\psi/\|\psi\|,\qquad
\operatorname{normalize}(\rho)=\rho/\operatorname{Tr}\rho.
\]

Bra 使用相应对偶范数，`norm(0*psi)` 为零；`normalize` 拒绝零范数、零迹、
非有限值和非法密度。密度正性、厄米性及实迹按已有证据或所选精度验证；声明为
DensityOperator 本身不意味着已经验证。普通 Operator 不适用两个接口，
DensityOperator 也不适用 `norm`：一般算符的谱范数、Frobenius 范数和迹不是
同一操作。只有确实作为密度使用时才用 `density(X)` 声明候选。

数值参数沿用显式设置、驻留输入和默认环境的优先顺序；未显式改变环境时保持
设备与精度。联合范数/迹利用局域因子，有限乘积和使用完整 Gram 交叉项。局域
尺度平衡支持极小的非零权重，并保持原有精确结构；已经在输入中下溢为零的数据
不能恢复。`norm` 的标量结果仍受 Python float 可表示范围限制。

密度角色与正性证据由 Native 表达式持有。`K @ rho @ dag(K)`、非负倍与和、
联合态及完全正映射作用保持密度角色。减法、任意复数倍与一般坐标 OperatorMap
没有这项保证。证据区分未知、声明、数值验证和严格证明；单位迹另行记录，
上述操作均不自动归一化。`evolve` 继续要求单位范数/单位迹输入，带权线性传播
使用 `evolution_map`；测量保留既有的归一化条件态约定。

```python
K_filter = .8*(a0 @ hb.dag(a0)) + .4*(a1 @ hb.dag(a1))
weighted = K_filter @ rho @ hb.dag(K_filter)
weight = hb.trace(weighted).real
conditional = hb.normalize(weighted)
ket_branch = K_filter @ psi
ket_weight = hb.norm(ket_branch)**2
```

性质证明分析完整表达式，因此中间 `K_filter @ rho` 可以是普通 Operator，完整
共轭乘积恢复可证明的密度角色。数值验证不会被当成严格等式或严格简并，也不会
用经验阈值推断精确零元；证明预算不足时保留未知，不改变数学对象的含义。

密度作为普通算符参与代数时可以局域扩展；作为物理状态进入演化、测量或算符
映射时，它的系统已经确定。A 上的态不会被隐式解释成 `rho_A` 与 B 上单位算符
的乘积，更不会自动给 B 指定最大混态。新增独立态用 `joint()`，明确的制备映射、
收缩映射和对已有联合态的局域 Kraus 作用仍然合法。

## Native 所有权与 Python 适配

`HilbertSpace`、Ket、Bra、Operator、Scalar、Dynamics、OperatorMap 和 Instrument
在构造时就持有 Native 数学对象。空间身份、配置 DAG、表达式子节点、真实端点和
局域旁观空间由 C++ 管理。后续调用复用这些句柄，不在每次计算时重新解析并复制
一套 Python 数学图。运算符写法、公共类型和属性保持不变。

`evolve`、`sample_evolution`、映射作用、`measure`、偏迹、迹和期望值通过粗粒度
Native 入口执行主要工作。C++ 负责精确结构证明、有效坐标、数值状态、执行策略及
缓存；CPU 和 CUDA 共用这一核心。缓存按数学依赖和执行环境区分，具体输入的
表示不会改写映射的数学定义域，也不需要公共 `compile()` 或 `prepare()`。

Python 保留具有语言意义的参数形式转换、运算符重载、公共包装、任意可哈希
测量标签、显式 RNG、NumPy 等数组导入导出和用户回调。QuTiP 与自定义 Backend
继续通过原扩展契约接收模型及数值参数，不需要第二套 Python 空间或表达式算法。
用户回调和外部后端可以执行 Python 代码；其调用边界与纯 Native 数学分析不同。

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
| `OperatorMap` | 完整 End(H) 与 End(K) 之间的线性映射 | 物理端点 `source/target` |

原始空间以持久的独立身份判等，维数相同不代表空间相同。整个空间由合法配置族
决定，交换律、结合律和分配律均自然成立

`space.dim` 返回精确的 Python 整数，Native 内部也保存任意精度数学维数和配置数。
例如 128 个独立二选一配置因子仍可紧凑表示 $2^{128}$ 个合法配置。超过 64 位
不使符号空间构造、判等或序列化失效；真正请求可寻址数组、Runtime 索引或
BLAS/LAPACK 计算时分别检查容量，超出范围明确报错。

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
| `joint(a, b)`、`a \| b` | 独立系统的联合态或原有直和态；Bra 同样支持 |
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
| `operator_map(entries, source=H, target=K)` | 导入完整列堆叠超算符坐标，形状为 `(K.dim**2, H.dim**2)` |
| `operator_map(left=A, right=B, source=None, target=None)` | 构造双边线性作用 `X -> A @ X @ B`；省略的一侧为恒等作用 |
| `matrix(psi/bra/X)` | 导出独立二维 NumPy 数组，行对应输出、列对应输入 |
| `matrix(E)` | 导出完整定义域上的 OperatorMap 矩阵，与先前输入支撑无关 |
| `scalar_value(z, time=...)` | 返回 Python complex，支持普通有限数值和 Scalar |
| `trace(X, space=...)` | 方映射的迹，支持 Scalar，保留权重 |
| `expectation(state, X)` | 归一化物理态的平均值，输入态提供局域观测量的系统 |
| `partial_trace(X, over=H)` | 证明完整输入为 R&H 后收缩 H，包括跨配置共同因子 |
| `density_diagnostics(rho)` | 迹、Hermitian 误差及 Hermitian 部分最小本征值 |
| `at_time(X, time, space=...)` | 固定普通算符的含时系数，保留结构 |

原始默认坐标按基矢声明顺序；组合默认坐标由配置族恢复的规范因子结构决定。
`A & B` 与 `B & A`，以及 `(G|E)&N` 与 `(G&N)|(E&N)` 的默认数组坐标相同。
需要 B 在外层、A 在内层的数值排列时，
直接使用 `Basis(*(hb.joint(b, a) for b in B.basis for a in A.basis))`。导出传
`target_basis=` 或 `source_basis=`；导入使用相应 Basis，一次转换到统一内部坐标。
`ket(matrix(psi), space=psi.space)` 是默认坐标往返。

`matrix` 对 Hilbert 线性映射接受 `space=`、`source_basis=`、`target_basis=` 和
`time=`。例如 `matrix(vacuum, space=A)` 显式导出 A 到 A&field 的插入矩阵。
对 OperatorMap 可用 `space=` 提供实际输入系统，导出完整列堆叠坐标；传播区间
已保存在映射中，不能另传瞬时时间、Hilbert Basis 或布局。
Scalar 使用 scalar_value，不强制生成 1×1 矩阵

数值导入复制输入并校验形状、类型和有限性。替代 Basis 校验正交归一性。
导出数组精度为所选环境的 complex64 或 complex128。相等物理空间的默认坐标
直接兼容；自行准备了其他坐标排列的数组，必须在导入时声明相应 Basis

偏迹不接受整数轴或树路径。`over=A & C` 可以收缩 A&B&C 中的 A 和 C；
`partial_trace(rho, over=N)` 在 `(G&N)|(E&N)` 上返回 G|E 上的算符，包括
G/E 非对角块的偏迹。若 N 只在部分配置中存在，则拒绝普通偏迹，不替换成扇区
投影或条件收缩。普通 Operator 输入返回普通 Operator；Ket 或密度输入返回密度
候选，保留原权重。收缩全部自由度得到 Scalar；对 UNIT 偏迹保留原算符

显式 `matrix(E)` 请求完整算符坐标矩阵。n 维系统的完整超算符有 n⁴ 个元素。
`solve(E,B)` 保留同一完整数学问题，但可以利用结构而不物化这份矩阵；常规
`E @ X` 继续使用分阶段、局域、稀疏及批量作用。
对形状 `(n,n)` 的普通算符做列堆叠，可在显式导出后使用
`matrix(X).ravel(order="F")`；导入反向使用 `operator` 及声明的 Hilbert 空间

## 本征分解与本征子空间

```python
energies, states = hb.eigh(H, space=A & B)
Q = states[0] @ hb.dag(states[0]) + states[1] @ hb.dag(states[1])
U = hb.identity(A & B) - Q + hb.harmonic(-2.0)*Q
H_rot = H - 2.0*Q
```

| 调用 | 返回 |
| --- | --- |
| `eigh(H, *, k=None, which="lowest", rtol=None, atol=0., space=None, backend=None, device=None, precision=None)` | `(values, states)`；values 为升序实数元组，states 为对应归一化 Ket 元组 |
| `eig(H, *, space=None, backend=None, device=None, precision=None)` | `(values, states)`；values 为按实部、虚部排序的复数元组，states 为对应归一化右本征 Ket 元组 |

输入必须是 Operator，并在真实物理空间上构成自映射。有明确端点时直接计算；
未解析的 `H_A + H_B` 等表达式需要 `space=`，不默认采用张量积或直和。
含时算符先用 `at_time(H, time, space=...)` 冻结。本征值的单位就是输入算符的单位；
例如 `MHz(H_mhz)` 表示 H/ħ，其本征值为 rad/µs。

`eigh` 数值检查所选精度下的厄米性；容许的舍入缺陷采用 `(H+H†)/2`，但残差仍
对原始 H 检查。计算同时检查归一化和正交性，不把数值结果变成严格的符号证明。
本征态的整体相位和简并空间内部基底不唯一。选定整个本征子空间后，外积和是
独立于该基底选择的投影；选哪些态代表物理支路由调用方判断。近似相等的本征值
不会自动合并，选择的一部分简并基矢也不代表唯一的物理子空间。

`eig` 不承诺正交性或线性无关性。缺陷矩阵可能没有完整本征基，病态非正规矩阵
即使后向残差很小也可能具有很大的本征值/向量前向误差。没有自动正交化、伪逆、
相位对齐或物理支路识别。

独立张量和复用局域谱，严格支撑证明得到的不变分块分别分解；本征 Ket 保留
乘积结构、局域关联或紧凑坐标，并可直接进入后续代数、`joint`、测量及演化。
省略 `k` 仍返回完整谱，完整返回对象数随 Hilbert 维数增长。一般相互作用算符在
无法证明更小结构时采用稠密数值分解。`eig` 仍只提供完整一般谱，没有新增广义
本征问题或公开 Schur 接口。
稠密回退的一份矩阵限 256 MiB，分解工作区另计；不能证明更小问题且超出预算时
明确报错。CPU 支持 FP32/FP64；CUDA 依赖相应 cuSOLVER 能力，不支持时明确拒绝，
不隐式下载到 CPU 代算。该轮 Linux CPU 验证没有 CUDA 实机结论。

### 部分厄米谱

```python
energies, states = hb.eigh(H, k=4, which="lowest", rtol=1e-10, atol=0)
upper_energies, upper_states = hb.eigh(H, k=3, which="highest")
```

`k` 是本征对数量，必须为正整数且不超过实际空间维数；`which` 选择最低端或
最高端，返回值始终升序。`k=None` 时不接受 `which="highest"`、显式 `rtol`
或非零 `atol`，避免把部分谱误差参数解释成原完整谱调用的参数。

每个归一化本征向量的部分谱验收为

\[
\|H\psi-E\psi\|_2\leq\mathrm{atol}+\mathrm{rtol}\|H\|_1
\]

默认 `rtol` 为 FP64 的 `64*eps`、FP32 的 `8*eps`，默认 `atol=0`。
局域恒等能量偏移会先中心化；独立张量和再对完整作用和全部交叉项验收，不能
因为分别解了局域问题就忽略联合误差。过严的容差可以明确失败。

CPU 的一般稀疏部分谱使用重启厄米子空间、再正交化、原始作用残差与全域本征值
计数验证；适合时由现有 SparseLU 提供谱界外的移位逆作用。没有计数依据的几个
Ritz 值不会作为全局最低本征值返回。独立张量和只组合需要的局域本征态，严格
不变分块用谱界排除不会进入所求范围的块。小问题、高密度问题或请求比例较大时
仍可采用完整局域分解，然后选取所需结果。

若请求边界穿过简并簇，只取补足 k 个结果所需的正交子集，不保证包含该简并能级的
全部重数。迭代未收敛或计数验证不成立时报错，不返回一个未标明的部分成功结果。
计数属于数值验证，不是符号谱证明；一般非正规谱对扰动的敏感性也不能由一个
小残差排除。当前不提供内部目标、一般非厄米部分谱、广义本征问题或缺乏全域
依据的任意矩阵无关极值谱。CUDA 未提供新稀疏惯性验证能力时明确拒绝该路径。

## 自动有效演化空间

普通调用已经启用自动结构分析：

```python
rho1 = hb.evolve(rho0, model1, duration1)
rho2 = hb.evolve(rho1, model2, duration2)
E = hb.evolution_map(model1, duration1, space=rho0.space)
weighted = E @ (0.3 * rho0)
```

原生密度传播从完整生成元和本次输入寻找封闭的坐标集合。既保留输入已有的坐标，
也保留 Hamiltonian、所有损失项和实际保留的回收项能够产生的坐标。同一个跳跃
振幅的各部分在分析中仍是一个整体。所得空间是包含真实轨迹的不变上界，不承诺
为严格最小的线性不变子空间。坐标可以是不连续的，也可以包含非对角相干

物理空间采用 `A | B` 不会自动把密度算符变成块对角。只有生成元保持相应算符
子空间、输入也属于其中时，才会采用该范围。初态已有 A/B 相干或新增相干驱动，
都会参与实际分析。返回对象始终保留完整物理空间身份，后续生成元可以扩大支撑

支撑证明可以经过一般算符代数、Kraus 作用、测量、偏迹和数值迁移继续使用。
传播表达式的加减、复数倍及复合保留带权线性作用，不要求输入具有正性、Hermitian
性质或单位迹。无法证明的表达式、未知驻留数据、过大分析，以及不支持受限执行
的后端使用完整表示。具体输入的执行选择不会改变 E 的数学端点或以后其他输入的作用

含时分析保留所有可能作用的空间关系，不根据一个瞬时系数为零删除耦合。Native
分段表达式提供已知断点，显式 `breakpoints` 可补充数值分段，`start` 仍是绝对时刻。Python 标量回调不能改变
它所乘的固定算符端点；对其系数按整个区间可能非零处理，不采样未来值猜测支撑。
自动优化不截断小非零项，不进行额外的物理近似，也不改变随机通道或联合等待阈值

### 连续驻留与精确乘积结构

上述调用的返回值仍是原有 Ket、DensityOperator 或 Operator。内部既可以保存完整
数组，也可以只保存已证明的坐标，或者使用已有 tensor/add 表达式保留局域数值叶。
调用者不需要转换状态类型，也不能指定存储策略。下一次演化、带权映射、局域测量
及偏迹能够继续使用已保留的结构；新的相互作用使支撑或乘积项数增加时自动调整

```python
psi = hb.joint(psi_A, psi_B)
psi = hb.evolve(psi, dynamics_A + dynamics_B, dt)
psi = (L_A + 1j * L_B) @ psi
weight = hb.norm(psi)**2
psi = hb.normalize(psi)
psi = hb.evolve(psi, hb.coherent(H_A + H_B), dt)

# 独立混态的联合构造与纯态使用同一入口
rho = hb.joint(rho_A, rho_B)
rho = hb.evolve(rho, dynamics_A + dynamics_B, dt)
reduced = hb.partial_trace(rho, over=B)
```

这里按整个态的范数归一化，假设该分支的范数非零。实际条件演化通常使用
`sample_evolution` 或 `measure` 返回的归一化结果；带权分支使用 `evolution_map`
及 `kraus_map`，避免把分支权重隐式改成一。有限乘积和的归一化包含不同乘积项
之间的复相位和 Gram 交叉项，不是分别把每一项归一化后相加

局域密度传播在每个旁观坐标对上执行，包含非对角相干；不能只根据两个约化密度
来决定联合算符支撑。算符映射仍接受一般复数、非 Hermitian、未归一化输入。
同一个映射对不同输入可以采用不同执行问题，显式导出和求解始终使用完整定义域

结构来自声明表达式、严格可达关系及已有数值叶的零语义。不对任意稠密数组做
Schmidt/SVD 分解，不用阈值猜测零元。未知后端返回的完整数组不会自动继承一个
可能比实际数值存储更小的支撑证明。数值迁移只移动或转换已有叶，不重新从下溢
或抵消得到的零数值中推断数学结构

## 动力学与测量

| 参数或调用 | 契约 |
| --- | --- |
| `coherent(H)` | H/ħ，单位 rad/µs |
| `dissipator(L)` | 一个独立通道；L 包含平方根跃迁率，单位 µs⁻¹/² |
| `MHz(x)` | H/h 的 MHz 数值、Scalar 或 Operator 乘以 2π |
| `ns(x)` | 纳秒除以 1000，转为 µs |
| `duration` | 有限、非负相对时长 |
| `start`、`t` | 绝对物理时刻，单位 µs |
| `breakpoints` | 可选的额外绝对分段点，严格位于演化区间内部；Native 已知分段点自动取得 |
| `max_step` | 可选高级控制，正的最大积分步长；不是描述 Native 分段表达式的必要参数 |
| `rtol/atol` | FP64 默认 1e-9/1e-11，FP32 默认 3e-5/3e-7 |
| `evolve(state, model, duration, ...)` | 要求归一化物理态，返回确定性末态；纯态相干演化返回 Ket，耗散演化或密度输入返回密度 |
| `sample_evolution(state, model, duration, rng=..., ...)` | 单次随机末态，保留输入的纯态或密度表示 |
| `evolution_map(model, duration, no_jump=..., space=..., ...)` | 保留权重的一般线性作用，可从输入自动取得系统 |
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

### 原生分段标量

```python
pulse = hb.piecewise(
    (1.10, 1.20, .7),
    (1.20, 1.40, .7 * hb.cos(5 * hb.t)),
    default=0,
)
driven = hb.coherent(H + pulse * Xa)
psi_after = hb.evolve(hb.joint(a0, b0), driven, .6, start=1.0)
```

`piecewise(*intervals, default=0)` 的每个区间是 `(start, end, value)`。
端点必须是有限实数且 `start < end`，语义为左闭右开 `[start,end)`；
区间可以按任意顺序给出，允许相邻、不允许重叠。未覆盖的所有时间和区间间隙
使用 `default`，缺省为零。值和默认值可以是有限数值或现有 Scalar 表达式，
也可以嵌套分段表达式；只求值当前活动分支。

所有端点和分支中的 `t` 都使用绝对时间，而不是相对区间起点。上例最后一个分支
在时刻 t 的系数是 `.7*cos(5*t)`，不会在 1.20 重新启动相位。相加、相乘、伴随
以及其他标量代数保留可分析的分段信息；传播自动合并必要边界，并在各区间分析
常量、有限谐波、能够证明的周期或一般连续结构。有限时间窗内的谐波不因此成为
整个时间轴上的周期函数。

`evolve`、`evolution_map` 和 Native `sample_evolution` 使用这些边界，不要求
调用方再写一份 `breakpoints`。随机轨迹跨内部区间继续同一个生存阈值和原有
有序通道，不因分段重新抽样。对于不透明 Python 回调，框架不能发现其所有突变、
快速变化或周期；可显式补充 `breakpoints`、`max_step` 及精度要求。QuTiP 支持
分段确定性演化，但当前拒绝需要跨分段保持单一生存过程的耗散随机调用，
不会将若干独立抽样的片段拼成一条轨迹。

### 测量分支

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
| `identity_map(H)`、`identity_map()` | 完整 End(H) 上的恒等映射，缺省由输入确定 |
| `E2 @ E1` | 按先 E1 后 E2 的顺序复合 |
| `E1 ± E2`、`c * E`、`E/c`、`-E` | 一般线性组合，c 为有限普通复数 |
| `E @ X`、`apply(E, X, backend=..., device=..., precision=...)` | 普通算符或 Scalar 上的线性作用，保留权重 |
| `solve(E, B, *, space=None, backend=None, device=None, precision=None, rtol=None, atol=None)` | 在完整数学定义域求 E(X)=B，要求完整坐标矩阵方形且可逆 |

构造时用 Space 声明实际 Hilbert 端点。先在 A 上构造有限演化映射再扩展
到 A|B，会只保留 A 扇区；在 A|B 上演化局域生成元则保留 B 的单位演化与相干。
端点声明承担这个数学区别，不需要另一次空间绑定。

完整局域 OperatorMap 在每一对旁观坐标所对应的算符块上作用，包括 G/E 这样的
跨配置非对角块。因此 N 上的一般线性映射在 `(G|E)&N` 与 `(G&N)|(E&N)` 上
得到相同结果；差、复数倍和转置等作用也不需要转成 Kraus 分解

`matrix(E)` 导出全部输入算符基对应的列，`solve(E,B)` 检查完整问题的可逆性。
右端的特殊支撑不会将一个奇异的完整映射变成可逆的受限映射，也不会删除完整
方程中其余坐标的约束。

完全正映射作用于密度时保留密度角色和权重。一般线性映射返回普通 Operator，
完全收缩返回 Scalar；完整恒等映射在无环境覆盖时可原样返回输入。
`density(X)` 不改变迹，归一化态计算在使用时验证正性和单位迹。非零带权密度
使用 `normalize(X)`；如果一般结果确实应作为密度候选，使用
`normalize(density(X))` 明确声明并验证，不通过类型转换偷偷归一化。

### 结构化线性方程

双边作用可直接表达 Sylvester 和 Lyapunov 方程：

```python
# A、B、C 是在同一实际物理空间上的普通算符
equation = hb.operator_map(left=A) + hb.operator_map(right=B)
X = hb.solve(equation, C, rtol=1e-10, atol=0)  # A @ X + X @ B == C
lyapunov = hb.operator_map(left=A) + hb.operator_map(right=hb.dag(A))
Y = hb.solve(lyapunov, C)                      # A @ Y + Y @ dag(A) == C
```

`right=B` 表示直接右乘 B，不隐含伴随。一般 `operator_map(left=A, right=B)`
也可作用于矩形 A/B：若输入为 End(H)、输出为 End(K)，A 的端点是 H→K，B
的端点是 K→H。系数映射的端点必须在数学上相容，不能用维数相等替代物理身份。
它不能与坐标 `entries` 同时提供。一般双边映射不自动具有完全正性。

Native 分析共享加法、复数倍、复合、局域扩展和 Kraus 展开的双边作用证明；仅当
完整方程确实等于 `AX+XB` 时，`solve` 才自动使用 CPU 的直接 Schur/TRSYL 路径。
不构造 n⁴ 个 Kronecker 系数，原方程仍按完整 Frobenius 残差验收。谱相交、数值
奇异、无法可靠恢复 TRSYL 缩放或容差不满足时明确报错，不用一个 RHS 的收敛
推断全域可逆。分解缓存与原有映射缓存共用生命周期和字节预算。

当完整方程为 `AX+XB+R(X)`，已有数学结构还可以自动提供预条件逆作用。
例如 `equation - hb.kraus_map(K)` 始终保留完整的 `-K X dag(K)` 项；在完整定义域
的严格 coercivity/扰动证书成立且数值成本合适时，框架复用 Sylvester 因子并通过
共享 FGMRES 解原方程。用户不选择预条件器、重启宽度或内部分解。证书只是充分条件，
无法证明时保留其他完整分解路线，不以一次 RHS 收敛代替完整可逆性。

公共 `OperatorMap` 仍连接 End(H) 与 End(K)；上述 `solve` 解的是方形密度/算符
未知量。底层数值原语支持 m×n 的 Sylvester 未知量，但本轮没有增加公共 Hom(H,K)
上的矩形未知量接口。低秩 C 不保证 X 同秩，常规 Sylvester 解保留一般矩阵。

```python
retry_channel = hb.kraus_map(Xa, source=A & B, target=A & B)
R = .25 * retry_channel
accept = .75 * hb.identity_map(A & B)
rhs = .2 * hb.joint(hb.density(a1), hb.density(b0))
X = hb.solve(hb.identity_map(A & B) - R, rhs, rtol=1e-9, atol=0)
accepted = accept @ X
accepted_weight = hb.trace(accepted).real  # .2；没有自动归一化
```

这是通用方程 `(I-R)X=rhs`。本例 R 是权重 .25 的保迹完全正映射，因此几何级数
收敛，`X=sum(R**n @ rhs, n>=0)`；随后施加 accept 得到接受态。`solve` 本身
不会把任意逆映射解释成这类概率过程，也不会为一般可逆映射宣称 Neumann 级数
收敛。输出只有在逆作用的正性能够证明时才自动保留 DensityOperator。

执行复用已有的局域映射和精确支撑分析：适用时使用局域逆与多右端批量求解、
简单对角结构、稀疏图的完整强连通分块和块三角代入。每个对角块都必须通过
可逆性检查，即使本次右端在该块为零；之后才可把已得到的解保存在紧凑坐标。
适用的复合映射按逆序复用各因子求解，准备结果和数值分解有界缓存。

加法与复合中的公共恒等旁观因子由共享数学分析提取。例如
`I_AB-q*(E_A⊗I_B)` 在完整域等价于 `(I_A-q*E_A)⊗I_B`；映射作用与求解均可
使用这一结果，不要求用户提供内部布局或优化选项。有限乘积和保留原系数与旁观相干。
CPU 还支持一般不可约稀疏块的 CSC/SparseLU 分解、条件估计和残差精化，不要求
每个直接求解问题都有严格符号逆证书。

大问题的矩阵无关迭代只在已有结构给出完整定义域上的收缩证书等充分条件时
使用。证书中的常数使用精确系数与保守界，数值验证过的保迹/迹非增性不冒充
严格证明。仅仅对一个右端迭代收敛，不能证明完整映射可逆。未知的大型问题
不会静默使用伪逆、任取一个解或只求初态可达坐标；可用时使用完整稀疏分解或
有界稠密回退，超出支持范围则明确报错。映射数值缓存为 256 MiB/64 项；CPU
稠密准入包含原矩阵、LU 和主元，稀疏因子按保留容量计费。稀疏分解期间的动态
填充另有准入估计，当前提供者不能保证硬峰值 RSS 上限。一般张量积和/张量和的逆
不被假定为独立因子的逆。

`rtol` 默认为 FP64 的 `1e-9`、FP32 的 `3e-5`，`atol` 默认为零。两个参数
必须有限且非负，至少一个大于零；用于相应求解路径的残差与迭代验收，不是
额外归一化或支撑截断阈值。过严且当前精度无法满足的要求可以报错。小残差
不直接代表小解误差；前向误差还依赖条件性。同样，线性残差不是剩余失败概率，
后者需要对具体 R 的收敛和尾项另作数学估计。

需要原映射复验的结构化、迭代路径，以及显式给出容差的一般数组路径，均通过完整
原方程残差的 Frobenius 范数验收 `||B-L(X)||F <= atol + rtol*||B||F`。有限乘积和
包含所有 Gram 交叉项，不只检查局域因子；数组复验也不再用最大元素残差替代完整
矩阵残差。多 RHS 分解有自身逐列后向误差检查，局域旁观分组还分配整体绝对预算，
最后仍验收原矩阵。未显式给出容差的纯稠密直接回退保留 Runtime LU 对原系数的后向
误差检查，不额外承诺一次原 MapPlan 作用复验。
相消时可自动使用完整分量的经济 QR 小核心和最终对象数值余量；小矩阵保留已有
直接坐标回退。直接回退限制为 8 MiB，无法在预算内判断则明确失败，不无条件展开联合态。
这些仍是残差条件，不是一般前向误差保证。细节、实测规模与支持边界见
[数值核心研究](numerical-core-study.cn.md)。

### 稳定因子与高级传播的执行边界

QR/SVD、数值秩诊断、三角指数和预条件器均为内部执行能力，没有新增用户需要选择的
表示或算法参数。数值小奇异值不会删除真实分量，也不会写入严格支撑或精确秩证明。
物理空间、原始权重和显式精度/设备设置继续决定执行语义。

`evolution_map(model, duration, no_jump=...) @ rho` 在全部 recycling 通道被排除且
原态有可保持的有限外积结构时，可以分别传播左右因子；输出 trace 仍是联合未归一化
权重。保留部分 recycling 时不能假定原秩不变。适用的极强刚性含时确定性振幅可自动
使用 Native 隐式积分，但当前没有隐式连续输出，因此随机跳跃定位继续使用既有方法。
这些选择不会改变绝对时间、含时相位、原始随机阈值和通道顺序，也不会自动修剪负本征值。
详细条件与实测成本见[稳定因子研究](stable-factorization-study.cn.md)、
[预条件研究](preconditioned-solvers-study.cn.md)和[高级传播研究](advanced-propagation-study.cn.md)。

## 旧手动布局接口迁移

| 旧接口或用途 | 当前写法或边界 |
| --- | --- |
| `psi_A & psi_B`、`bra_A & bra_B` | `joint(psi_A, psi_B)`、`joint(bra_A, bra_B)`；只移除态的 `&` |
| `density(identity(A & B) @ rho_A @ rho_B)` 用于独立态构造 | `joint(rho_A, rho_B)` |
| 手动求内积开方后归一化；密度手动除迹 | `norm(psi)`、`normalize(psi)`、`normalize(rho)`，不改变普通代数的权重语义 |
| `OperatorSpace(system, blocks=...)` 仅用于传播加速 | 移除声明，直接 `evolve(rho, model, duration)` |
| `evolve(..., layout=layout)` | 移除 `layout`，由态确定完整物理系统 |
| `evolution_map(..., layout=layout)` 仅用于数值优化 | 改用 `space=system` 声明原来的完整物理系统，或从输入取得系统 |
| `operator_map`、`identity_map`、`kraus_map`、`instrument_map` 的布局端点 | 只传真实 Space；坐标导入必须覆盖完整 End(H) 与 End(K) |
| `source_layout`、`target_layout` | 使用 `source`、`target` 查看物理端点 |
| `matrix(E, layout=...)` | `matrix(E)`，返回完整定义域上的矩阵 |
| `solve(E, rhs, layout=...)` | `solve(E, rhs)`，遵循完整方程与可逆性要求 |
| `layout.encode(X, check=False)` 的分块投影 | 用各扇区投影作为一个 Kraus 组明确表达 |
| `encode/decode` 仅用于完整坐标导入导出 | `matrix`、列堆叠与 `operator` |
| 只在旧受限算符子空间上有定义的映射或方程 | 本轮没有等价公共受限域对象，不自动补零扩域或改成完整域求解 |

例如用 A、B 两个正交扇区消除其间相干：

```python
system = A | B
J_A, J_B = system.inclusion(A), system.inclusion(B)
P_A, P_B = J_A @ hb.dag(J_A), J_B @ hb.dag(J_B)
dephase = hb.kraus_map((P_A, P_B))
rho = hb.density(hb.normalize(J_A @ a0 + J_B @ b0))
projected = dephase @ rho
```

这里明确执行

$$
\mathcal P(X)=P_AXP_A+P_BXP_B
$$

它在完整 End(system) 上有定义，会消除 A/B 相干；这项物理操作与执行层保留
已知零坐标是不同的数学问题。它的完整矩阵奇异，`solve(dephase, projected)`
仍然报错。若旧映射确实只定义在受限算符子空间上，需要保留旧版处理，或自行
明确整个定义域上的数学扩展及所需约束。不能把缺失列当作零列，也不能仅凭一个
右端选择受限解。旧受限域数值矩阵在新构造器中会因形状不符合完整端点而报错

## 执行环境、保存和错误

`configure` 仅修改给定项。内置 backend 为 native、cuda、qutip；QuTiP 只使用
FP64。每次操作先取显式设置，再取唯一驻留输入设置，最后取全局默认。device
单独给出时选择 CUDA。冲突、不可用后端和不支持的精度明确报错。

`transfer` 显式迁移数值对象，不改变权重、空间身份或规范坐标。`synchronize`
等待设备完成。`configure(cpu_threads=n)` 与 `cpu_threads()` 管理、读取已有
BLAS 线程策略；oneMKL/OpenBLAS 选择规则保持。随机流属于各执行环境，seed
只重置选定流；显式 rng.random() 必须返回 [0,1) 中有限实标量。

纯 Native 数学分析、坐标准备和数值执行在适当绑定边界释放 GIL。Python 含时
回调、显式 RNG 和外部 Backend 进入用户代码时重新取得 GIL，异常传回调用者。
同一 Runtime 的数值事务使用递归锁，允许回调重入；多个线程可共享不可变数学
模型，准备缓存自行同步。已知输入跨 Runtime 或精度时，核心预先收集其驻留 owner
并按一致顺序取得锁，两个方向的普通数据迁移不会相互等待成环。

回调可能临时访问数学图中未声明的另一个 Runtime。这种访问若与其他线程的
反向事务锁发生冲突，会抛出包含 `cross-Runtime callback lock conflict` 的
RuntimeError；已取得的锁会释放，执行环境仍可继续使用。核心不会为消除冲突而
重试用户回调、重置 RNG 或重放抽样。需要这种跨 Runtime 回调时，应在调用前
准备所需数值，或由调用方避免两个相反方向的回调同时执行。此规则不增加线程池、
公共任务调度器或多线程控制接口。

符号对象图可序列化。空间格式现为 **schema 3**，保存持久身份、Native 配置 DAG
和原始基顺序；相关表达式和模型按版本化对象图恢复。与模型关联的通道选择器应
一起保存。跨进程恢复不依赖原进程的指针或缓存；fork 继承的空间保持身份，新声明
使用独立命名空间。Python 包装对象销毁不会使仍由 Native 子图持有的空间或表达式失效。

旧空间 schema 1、2 和不兼容的旧模型对象明确拒绝，不按新的坐标或身份静默解释。
应先用旧版本导出坐标和物理基标签，再通过原坐标 Basis 导入。驻留 Runtime 资源
不直接 pickle，先导出数组并保存对应空间。

SpaceError 表示物理端点不兼容或真实歧义；TypeError/ValueError 表示类型、坐标
或参数不合法；执行环境和数值求解失败提供运行时错误。自定义后端仍使用
`hilbera.backends.Backend`。[架构和数值边界](architecture.md)
