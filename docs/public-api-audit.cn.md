# 公共 API 系统性审查

> 本文是 `7868204` 的历史审查记录，不是当前接口规范。其中有序空间、on、reorder、swap、整数扇区及 None 标量端点已被后续重构替代；空间身份、共同自由度和局域作用现采用统一物理配置语义。当前契约以[公共 API 参考](public-api.cn.md)、[物理配置重构](physical-configurations.cn.md)和[局域映射规则](operator-binding.cn.md)为准。本文保留当时的决定与验证数据，不能据此恢复已删除接口或构造树匹配机制。
>
> 后续[通用数学完整性研究](mathematical-completeness-study.cn.md)已用 `joint()`
> 统一独立 Ket、Bra 和密度态的联合构造，并删除 Ket/Bra 的 `&`。空间的 `&`、`|`
> 与 Ket/Bra 的 `|` 保留；新增归一化、性质证明、分段标量及结构化求解/本征分解
> 使用同一 Native 数学核心。本文的历史导出数量和验证结果不代表当前版本。

本轮从远端 `main` 的 `5a40bc0822f2d411bcc111012b7c0b9a6d73e112` 建立 `refactor/public-api`。审查覆盖起点的 62 个导出名，以及这些类型的构造、属性、方法、运算、实际调用和序列化。最终普通入口导出 57 个名称，求解器扩展保留在 `hilbera.backends`。

## 设计原则与对象体系

1. Hilbert 空间身份描述物理自由度，定义域和值域描述线性映射。维数只用于数值坐标检查。
2. 空间和态矢通过张量积及直和组成。算符通过普通线性代数运算组成，输入态或显式求值空间确定局域扩展。
3. 数学对象保留可观察的数学信息。表达式节点、正性证明、执行计划和缓存由内部实现管理。
4. 数值坐标统一使用 `matrix` 导出。数值导入使用数据在前、空间身份为关键字的构造函数。
5. 归一化态计算、随机实现、带权线性映射各有明确的输入输出。条件分支的权重通过其迹保存。
6. 显式空间操作用于确定数学范围、出现位置和端点。普通计算直接取得可用的上下文。
7. 数值执行自动准备，沿用显式设置、驻留输入、全局默认的优先顺序。

最终对象分为 Hilbert 空间及其坐标基、Ket/Bra/Scalar、普通算符及密度候选、Lindblad 生成元、测量仪器、算符空间及其线性映射。普通算符作用于 Hilbert 向量，OperatorMap 作用于普通算符，两者各自保留定义域和值域。OperatorSpace 记录完整 End(H) 或受限分块子空间的坐标。

## 起点全部导出项的结论

以下逐项记录数学职责、使用理由、与现有能力的关系及最终处理。参数、形状和返回值的现行契约列在参考文档中。[公共 API 参考](public-api.cn.md)

### 空间、代数和密度

| 起点接口 | 数学职责及必要性 | 审查决定与实际修改 |
| --- | --- | --- |
| `Space` | 各类 Hilbert 空间的共同类型 | 保留抽象类型和 `dim`，适合参数标注及检查 |
| `HilbertSpace` | 用独立基矢声明物理自由度 | 保留一次赋予身份的构造，数值维数匹配继续不足以交换独立空间 |
| `TensorSpace` | 有序张量积的具体表示 | 从顶层构造入口移除，通过 `A & B` 构造，内部类型继续服务空间树和已有 pickle |
| `SumSpace` | 有序直和的具体表示 | 从顶层构造入口移除，通过 `A \| B` 构造，规范子空间和包含映射的访问 |
| `Basis` | 同一物理空间上的坐标基 | 改为 `Basis(*vectors)`，由向量取得空间，移除重复的 `Space.with_basis` |
| `Ket` | 基矢标签及一般态矢类型 | 保留 `Ket()` 声明标签和结果类型，数值坐标由 `ket` 导入 |
| `Bra` | 对偶向量类型 | 保留数学类型，由 `dag(ket)` 得到 |
| `Operator` | Hilbert 空间上的一般线性映射 | 保留类型，Dirac 代数或 `operator` 构造，表达式属性转为私有 |
| `Scalar` | 复内积和含时标量表达式 | 保留类型和普通复数运算约定，使用 Python abs 和 conjugate 方法 |
| `DensityOperator` | 明确指定将作为密度态使用的方算符 | 保留独立类型，归一化及正性在态计算时验证，构造保留权重，证明属性转为私有 |
| `OperatorSpace` | End(H) 或直和分块子空间的数值坐标 | 保留高级对象，常规映射接受 Space 即可，只有受限坐标需要显式布局 |
| `ket` | 数值向量导入指定空间 | 改为 `ket(entries, space=H)`，支持一维与单列二维输入，形成矩阵往返 |
| `operator` | 数值矩阵导入线性映射 | 保留数据在前的方式，target 缺省为 source，继续支持稀疏坐标 |
| `density` | 外积或密度候选声明 | 保留一次构造入口，保持原迹，正性检查和数值归一化各有明确使用时机 |
| `identity` | 指定 Hilbert 空间的恒等算符 | 保留精确结构，支持局域扩展及零次幂语义 |
| `zero` | 指定 Hilbert 空间的零算符 | 保留精确结构及空间身份，零作用也需遵守歧义检查 |
| `dag` | Dirac 对象的伴随 | 保留统一的端点交换与复共轭操作 |
| `on` | 固定作用范围、重复出现位置或矩形端点 | 统一覆盖 Operator、Bra、OperatorMap，移除对象方法形式，自动计算直接使用输入空间 |
| `reorder` | 重排因子及重组张量树 | 保留显式映射，处理排列带来的数学区别 |
| `swap` | 交换两个有序子系统 | 保留常用交换映射，通过 reorder 实现 |
| `SpaceError` | 数学空间约束失败 | 保留 TypeError 子类，错误提示描述缺失空间、端点或出现位置 |

### 数值检查

| 起点接口 | 数学职责及必要性 | 审查决定与实际修改 |
| --- | --- | --- |
| `matrix` | 数学对象在所选坐标中的二维数组 | 扩展到 OperatorMap，按对象校验可用关键字，显式导出复制 host 数组 |
| `scalar_value` | 复标量求值和 host 标量归约 | 保留并接受普通有限数值，与 Scalar 求值形成一致入口 |
| `trace` | 一般方算符的迹 | 保留任意复数及权重，支持显式总空间 |
| `expectation` | 归一化态中的算符平均 | 保留输入态提供上下文和状态验证的契约 |
| `partial_trace` | 张量子系统上的线性收缩 | 扩展到一般方算符及未归一化输入，返回数学类型并保存迹 |
| `density_diagnostics` | 检查密度候选的数值性质 | 保留显式诊断，返回迹、Hermitian 误差及最小特征值 |
| `at_time` | 冻结算符的瞬时系数 | 保留算符结构，Scalar 求值使用 scalar_value，错误信息明确指出对应操作 |

### 动力学和测量

| 起点接口 | 数学职责及必要性 | 审查决定与实际修改 |
| --- | --- | --- |
| `Dynamics` | Hamiltonian 与有序 Lindblad 通道组成的生成元 | 保留类型，内部节点构造转为私有，新增数学属性 hamiltonian 和 channels |
| `coherent` | 加入 Hamiltonian 对易子生成元 | 保留清晰的生成元构造，不承担数值准备 |
| `dissipator` | 加入一个独立 Lindblad 通道 | 保留振幅先相加与独立通道相加的区别，声明顺序继续决定索引 |
| `evolve` | 确定性归一化末态 | 保留纯态和密度态的输出契约 |
| `evolve_once` | 一次随机实现的归一化末态 | 删除旧名，改为 `sample_evolution`，名称明确随机抽样，返回末态 |
| `evolution_map` | 一个有限时间区间的线性算符作用 | 保留带权数学能力，补齐绝对 breakpoints，no_jump 接受单个或多个选择器 |
| `Instrument` | 按测量结果分组的 Kraus 作用 | 保留构造及真实的结果细分操作，单项和多项输入共享验证，新增符号序列化 |
| `MeasurementOutcome` | 结果、概率和归一化条件态的记录 | 保留不可变数据类型，使用状态为空表达不可能结果或完全破坏性测量 |
| `measure` | 随机抽取一个测量结果 | 保留 `(label, state)` 的常用解包形式，RNG 与演化共享实数区间契约 |
| `measurement_outcomes` | 计算全部结果概率及条件态 | 保留有序记录返回，对零概率结果使用 None |
| `kraus_map` | 各 Kraus 项的未归一化作用之和 | 单项与 Instrument 一致，端点接受 Space 或 OperatorSpace，沿用共享空间解析 |
| `instrument_map` | 取指定仪器结果的线性分支 | 保留结果标签选择，接续演化时保留迹权重 |

### 算符映射

| 起点接口 | 数学职责及必要性 | 审查决定与实际修改 |
| --- | --- | --- |
| `OperatorMap` | End(H) 之间的一般线性映射 | 保留数学类型，数值导入移至 `operator_map`，四种计算成员方法统一为函数，补齐有限复系数运算 |
| `identity_map` | 算符空间中的恒等作用 | 保留，接受 Space 或 OperatorSpace，缺省由作用对象取得空间 |

### 时间和标量

| 起点接口 | 数学职责及必要性 | 审查决定与实际修改 |
| --- | --- | --- |
| `t` | 绝对时间 Scalar | 保留 µs 单位及原生符号程序 |
| `time_coefficient` | 用户提供的一元时间函数 | 保留 CPU/QuTiP 回调能力，对不支持的后端明确报错 |
| `harmonic` | 固定角频率的复指数 | 保留 `exp(iωt)` 的结构信息和既有周期优化 |
| `exp` | 符号复指数 | 保留，接受普通数值或 Scalar |
| `sin` | 符号复正弦 | 保留，接受普通数值或 Scalar |
| `cos` | 符号复余弦 | 保留，接受普通数值或 Scalar |
| `sqrt` | 符号主复平方根 | 保留，接受普通数值或 Scalar |
| `abs` | 复数模 | 删除顶层函数，统一为 Python `abs(z)`，保留 Scalar.__abs__ |
| `log` | 符号主复对数 | 保留，接受普通数值或 Scalar |
| `conjugate` | 复共轭 | 删除顶层函数，统一为 `z.conjugate()`，伴随也可使用 dag |
| `MHz` | MHz 形式 H/h 到 rad/µs 形式 H/ħ | 保留实验模型中有明确含义的换算，并补齐 Scalar 支持 |
| `ns` | 纳秒到微秒 | 保留脉冲时长的常用换算，验证有限实数 |

### 执行环境

| 起点接口 | 数学职责及必要性 | 审查决定与实际修改 |
| --- | --- | --- |
| `configure` | 默认数值环境和随机流策略 | 保留显式项更新，先验证和创建环境再提交默认项及线程修改 |
| `transfer` | 已驻留数值数据迁移与转换 | 保留显式迁移，添加错误类型检查，保持权重与原数学空间 |
| `synchronize` | 数值任务完成边界 | 保留用于设备操作和计时，使用同一环境选择逻辑 |
| `cpu_threads` | 查询 Hilbera BLAS 线程上限 | 保留查询，设置通过 configure 完成 |
| `Backend` | 自定义求解器扩展契约 | 从普通顶层移至 `hilbera.backends`，保留实际文档及测试所用扩展能力，修复已序列化内置适配器识别 |
| `NATIVE` | 内置 CPU 后端的另一种选择形式 | 删除常量，统一为 `backend="native"` |
| `CUDA` | 内置 CUDA 后端的另一种选择形式 | 删除常量，统一为 `backend="cuda"` |
| `QUTIP` | 内置 QuTiP 后端的另一种选择形式 | 删除常量，统一为 `backend="qutip"` |

最终新增顶层名为 `operator_map`、`apply`、`solve`、`sample_evolution`。移除 9 个旧名后由 62 项收敛为 57 项。

## 类型成员与运算审查

| 成员或运算 | 结论与依据 |
| --- | --- |
| `Space.__and__`、`Space.__or__` | 保留张量积与直和的有序结构构造 |
| `Space.with_basis` | 删除重复入口，Basis 从向量取得空间 |
| `HilbertSpace.basis`、所有空间的 `dim` | 保留基矢声明顺序和维数 |
| 复合空间 `.left`、`.right` | 统一表示子空间，旧 SumSpace.left/right 的包含映射职责移至 inclusion |
| `SumSpace.left_space/right_space` | 删除旧成员，现为统一的 left/right |
| `SumSpace.inclusion(index)` | 命名明确的包含映射，索引 0/1 选择直接子扇区 |
| `Basis.space/vectors` | 保留坐标含义和顺序，Orthonormality 在实际精度下检查 |
| Ket/Bra 的 `space`，Dirac 对象的 `source/target` | 保留数学端点，读取组合表达式的端点需要唯一总空间 |
| `.expression`、`.positive_by_construction` | 转为私有实现属性，普通用户使用数学属性及诊断函数 |
| Dirac `+ - @ * /`、取负、伴随 | 保留通常的线性代数含义和自动局域扩展 |
| Operator 非负整数幂 | 保留方算符语义，局域范围及显式整体范围分别处理 |
| Ket/Bra 的 `&`、`\|` | 本阶段保留联合向量与堆叠向量构造；后续已用 `joint()` 替代态矢 `&`，`\|` 保留。算符的显式张量积和直和入口继续移除 |
| Scalar 的算术、乘方、`__abs__`、`.conjugate()` | 使用 Python 复数相同的表达习惯，含时求值继续延迟 |
| Dynamics 的节点列表构造和公开 coherent_terms/collapse_terms | 转为私有，公共 hamiltonian/channels 返回数学算符，通道身份继续由振幅与声明槽位决定 |
| Dynamics 加法 | 保留 Hamiltonian 相加和通道有序连接 |
| Instrument 的 outcomes/source/target | 保留只读 Kraus 分组及已知端点，局域测量由输入态取得旁观空间 |
| Instrument.refine | 保留测量数学操作，其结果是新的仪器和更精细的标签 |
| MeasurementOutcome 构造及三个字段 | 保留简单的不可变结果记录 |
| OperatorMap `.on/.apply/.matrix/.solve` | 删除方法形式，统一函数使用原执行路径 |
| OperatorMap `source/target/source_layout/target_layout` | 保留定义域、值域和数值坐标，访问不准备求解器 |
| OperatorMap `+ - @ * /`、取负 | 保留线性作用与复合，补齐固定复系数，直接作用使用同一 apply |
| OperatorSpace 构造及 `space/blocks/dim/indices` | 保留坐标子空间说明，pickle 只保存数学字段以恢复只读索引 |
| OperatorSpace `encode/decode` | 保留一维列堆叠坐标转换，matrix 负责二维矩阵；显式 `check=False` 执行分块投影 |
| `Backend(name, prepare)` | 保留高级扩展，检查名称与可调用工厂，调用层自动提供执行环境 |
| Python 表示及序列化 | 保留可读数学表示，缓存和内部节点名称从公共表示移除；已验证旧符号对象图可读取 |

## 关键数学决定

### 空间范围

对于局域算符 $A:H_s\to H_t$，显式作用范围确定包含映射 $J_s,J_t$ 和旁观空间 R，其实际作用为

$$
\widetilde A=J_t(A\otimes I_R)J_s^\dagger
$$

普通输入态已经给出总系统时，沿用自动解析。`on` 保留实际改变作用范围的功能，OperatorMap 也采用这一入口。它同时覆盖指定重复因子、矩形端点、破坏性收缩及其伴随。算符映射与普通算符共享已有位置解析。

在 $H_A\oplus H_B$ 中，先在 A 上取零次幂再扩展得到 $P_A$，先扩展再取零次幂得到 $I_{A\oplus B}$。局域演化映射先固定在 A 再扩展，会保留其扇区作用范围。将局域 Hamiltonian 放入整个系统后求演化，则 B 扇区也有恒等演化。这些区别决定显式范围操作应当保留。

### 表示、线性作用和求解

`matrix(E)` 的矩阵作用于列堆叠的算符坐标。完整 H 到 K 的形状为 $(\dim K)^2\times(\dim H)^2$。分块布局明确规定一个较小的坐标子空间。坐标扩展保留所有已有条目，输入或中间作用有未被布局表示的相干时报告错误。

一般映射可以是转置、复数倍、差或非保迹作用，输出采用普通 Operator。完整恒等映射沿用输入环境时直接返回原对象，也会保留 DensityOperator 类型。`solve` 要求所选坐标中可逆的方阵，返回相应源空间的算符。`E @ X` 共用函数 apply 的数值实现，按阶段执行。显式矩阵或线性方程求解才请求完整矩阵，既有缓存继续按对象和环境复用。

**后续替代：**当前公共映射定义在完整 `End(H)`，旧受限布局入口已删除。
能够严格证明的完全正映射与完整 `K @ rho @ dag(K)` 结构会自动保持密度角色和
正性证据，单位迹另行判断；一般映射、减法和任意复数倍仍不因此获得密度性质。
`solve()` 的结构化执行不再普遍要求完整稠密矩阵，但完整方程可逆且具有唯一解的
契约保留，不能只按某个右端的支撑缩小定义域。

### 分支权重和随机计算

同一 Instrument 供应随机测量、全部结果枚举和分支映射。测量返回归一化条件态，分支映射保留 $\mathcal I_m(X)$ 的迹。局域 Kraus 作用保留旁观者的非对角相干。`partial_trace` 扩展后可以直接接续这些分支。

确定性演化、单次随机末态和带权传播映射使用同一生成元。通道槽位、相干振幅内的干涉、联合等待阈值及原有抽样过程沿用既有算法。显式 no_jump 省略所选回收项并保留损失项。breakpoints 在全部三个动力学入口中使用绝对时间。

### 参数与数值环境

`source/target` 表示数学端点，`space` 提供本次总输入上下文，`axes` 选择张量出现位置，`source_basis/target_basis` 选择 Hilbert 坐标，`layout` 选择算符坐标。冲突空间及不适用参数均报错。构造通常由输入取得信息，方算符与方映射省略重复 target。

全局默认、驻留输入和单次显式设置继续按既有优先顺序工作。映射阶段的显式设置属于各阶段，外层调用补足其余设置并选择最终结果。原生 CPU、CUDA、QuTiP 的协议沿用既有 Runtime 边界。oneMKL/OpenBLAS 的选择、LP64、ABI3 和 companion 的构建与加载契约继续由原分发层管理。

## 迁移对照

| 旧写法 | 新写法 |
| --- | --- |
| `ket(H, entries)` | `ket(entries, space=H)` |
| `operator(entries, source=H, target=H)` | `operator(entries, source=H)`，显式相同 target 仍有效 |
| `OperatorMap(S, T, entries)` | `operator_map(entries, source=S, target=T)` |
| `E.matrix(...)` | `matrix(E, ...)` |
| `E.apply(X, ...)` | `apply(E, X, ...)`，默认环境使用 `E @ X` |
| `E.solve(B, ...)` | `solve(E, B, ...)` |
| `E.on(H)`、`E.on(layout=S)` | `on(E, H)`、`on(E, S)` |
| `E.on()` | 普通计算直接使用 E；需要固定当前范围时用 `on(E, E.source_layout)` |
| `evolve_once(...)` | `sample_evolution(...)` |
| `Basis(H, vectors)`、`H.with_basis(*vectors)` | `Basis(*vectors)` |
| `S.left`、`S.right` 原直和包含映射 | `S.inclusion(0)`、`S.inclusion(1)` |
| `S.left_space`、`S.right_space` | `S.left`、`S.right` |
| `TensorSpace(A, B)`、`SumSpace(A, B)` | `A & B`、`A \| B` |
| `abs(z)` 原 hilbera 导入 | Python 内建 `abs(z)` |
| `conjugate(z)` 原 hilbera 导入 | `z.conjugate()` |
| `NATIVE`、`CUDA`、`QUTIP` | `"native"`、`"cuda"`、`"qutip"` |
| `from hilbera import Backend` | `from hilbera.backends import Backend` |
| `Dynamics(space, expression_terms, ...)` | `coherent(H) + dissipator(L)` |
| `model.coherent_terms/collapse_terms` | `model.hamiltonian/channels` |
| `obj.expression`、`rho.positive_by_construction` | 数学运算及公开数学属性，数值诊断用 density_diagnostics |

## 验证记录

本地 Release 构建使用 Linux x86-64、CPython 3.12.16、GCC 14、nanobind 3.1。链接已有 LP64 OpenBLAS 0.3.29，Intel 主机运行时自动选择 oneMKL 2026.2.2。可选 QuTiP 5.3.1 参与参考验证。

针对性检查包括 FP32/FP64 数值导入往返、一般复映射、NumPy Kronecker 参考、非正映射的旁观相干、破坏性矩形端点、加减与固定系数、线性方程、分块布局、概率权重、独立 SciPy 非对易脉冲传播和错误参数。既有结构测试继续禁止在普通作用和局域测量时生成联合密集矩阵或完整超算符。

两份 README 的 16 个 Python 代码块逐段执行。通用示例对照解析概率 $0.5e^{-0.7\times0.2}=0.434679\ldots$，并验证测量条件态、带权映射、线性解及精度继承。另用实际起点版本生成的 pickle 验证联合空间、直和包含态、替代坐标基、密度、生成元和条件映射的恢复，相关输出在 $2\times10^{-14}$ 的绝对误差内一致。

最终执行 `python -m pytest -q -ra`，结果为 **355 passed、117 skipped**，耗时 13.02 秒。跳过项中 116 项需要 CUDA，1 项需要当前精度可用的通用特征分解。唯一警告来自运行环境的 anyio pytest 插件，内容为 pytest 类型名弃用。代表性性能的方法、首次调用波动、热耗时和解析误差记录在性能文档中。[公共 API 性能对照](performance.md#public-api)

## 当前边界

- 本机提供 CPU，CUDA 的检查覆盖 Python 分派、共享 Runtime 调用及 companion 接口的源码兼容性，GPU 数值执行留待具备 CUDA 的环境验证
- 算符映射要求保留输出 Hilbert 空间，完全破坏性测量由 measure 和 measurement_outcomes 返回概率及空条件态
- 有限时间映射使用固定数值标量，含时系数由生成元及传播区间表达
- 受限分块坐标需要声明有序分块，并通过完整子空间的作用验证，超出该子空间的相干会报错
- 符号对象图支持已验证的 pickle 恢复，驻留数值态需要先导出坐标并保存对应空间，Runtime 资源本身不支持 pickle
- 当前检查使用 CPython 3.12 的本地扩展，ABI3 跨 Python 版本安装和 CUDA companion 分发测试继续由已有分发验证流程负责

本轮分步提交并同步远端开发分支。仓库唯一工作流只接受手动触发及指定 wheel-check 标签，开发提交附带 `[skip ci]`。
