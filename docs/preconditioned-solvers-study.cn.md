# 结构化预条件、完整定义域证书与共享迭代求解

## 1. 本轮实际实现

本轮起点为 `c6e85a5`，仍在未合并的 `refactor/math-completeness` 分支。
新增能力是**原始完整方程上的右预条件 FGMRES**，以及能自动消费已有 Schur/Sylvester
因子的数学选择路径。没有建立第二个线性求解引擎或 PreconditionerManager。

| 层 | 本轮能力 | 保留的边界 |
|---|---|---|
| 数学分析 | 从现有 BilateralView 分出 `AX+XB` 与所有真正双边项 | 分解恒等式属于精确数学结构，剩余项完整保留 |
| 全域证书 | 精确有理 Hermitian 部下界与双边扰动范数上界 | 充分条件失败只表示未证明，不表示方程奇异 |
| 数值执行 | 共享右预条件 FGMRES、实际预条件方向、两遍正交化 | RHS 收敛不能证明完整映射可逆 |
| 数值准备 | 原有 SylvesterFactorization、原有 Context 映射缓存 | 不重新实现 LU、Schur 或 TRSYL |
| 多 RHS | 共用数学证明和数值因子，逐列独立尺度与误差检查 | 尚非 block GMRES，不跨 RHS 假定 Krylov 子空间仍有效 |
| 隐式阶段 | 同一 FGMRES 可消费冻结 LU 逆与阶段误差预算 | 新矩阵作用与原始阶段残差始终存在 |

现有 `certified_linear_solve` 不再自带一套 MGS/GMRES 实现，而把原有
`a(I-R)` 迹范数证书转换为逆范数放大界，调用相同的共享核。直接分解、对角、SCC、
共同旁观因子及完整 Sylvester 方程的适用范围继续保留。

## 2. 从数学结构到可用预条件

设完整映射为

\[
L(X)=AX+XB+\sum_j c_jC_jXD_j
\]

已有的有限双边证明负责展开恒等、Kraus、普通双边映射、加减、复合和共同旁观扩展。
`map_sylvester_split` 把含恒等右因子的项放入 A，含恒等左因子的项放入 B，其他项放入
完整 remainder。该结果缓存在同一不可变 Native Map，直接 Sylvester 与预条件消费者
共享这次拆分。右乘因子仍按书写的 D 解释，没有多加或漏掉共轭。

令主部 \(M(X)=AX+XB\)。若能够建立

\[
\lambda_{\min}\!\left(\frac{A+A^\dagger}{2}\right)+\lambda_{\min}\!\left(\frac{B+B^\dagger}{2}\right)\ge\alpha>0
\]

则在完整 Frobenius 内积空间中

\[
\operatorname{Re}\langle X,M(X)\rangle_F\ge\alpha\|X\|_F^2
\]

由 Cauchy–Schwarz 不等式得到 \(\|M(X)\|_F\ge\alpha\|X\|_F\)，有限方形定义域上
M 因而可逆且 \(\|M^{-1}\|_{F\to F}\le1/\alpha\)。这一步适用于一般非正规 A/B，
不要求 A/B 同时对角化，也不依赖某一个 RHS 的占据支撑。

实现用精确系数计算两个 Hermitian 部，再以逐行 Gershgorin 下界得到 α。
复数模使用 \(|\operatorname{Re}z|+|\operatorname{Im}z|\) 的保守上界，避免把浮点平方根
误当成有理证明。对剩余项使用

\[
\|R\|_{F\to F}\le\sum_j|c_j|\|C_j\|_2\|D_j\|_2\le\rho
\]

每个 Hilbert 算符的 2 范数再由
\(\max(\|C\|_1,\|C\|_\infty)\) 上界，行列和同样使用精确有理绝对值上界。
所有输入坐标均来自已声明数学表达式，不读取设备数组来猜测零。证明有条目、位宽、
工作量和内存预算；不透明数值叶不能获得这份精确证书时，返回未证明。

当 \(\rho<\alpha\) 时

\[
\|M^{-1}R\|_{F\to F}\le\frac\rho\alpha<1
\]

\[
\|L^{-1}\|_{F\to F}\le\frac1{\alpha-\rho}
\]

这同时给出完整可逆性和残差放大界。最终用于执行的 double 上界必须向外舍入，且舍入后
仍须有限。它是完整有理推导的数值表示，与 Schur 因子自身的数值条件估计是两类证据。

这条路径能处理大 Hamiltonian 反厄米作用与较小 recycling 共存的问题：反厄米部分在
Hermitian 部中严格消去，不能因为 H 的范数大就把其全部当作破坏收缩的扰动。
反之，一般 Lindblad 隐式阶段的 recycling 也可能大到使 \(\rho\ge\alpha\)；本轮不会
把特殊漂移的逆界错误推广到这种完整生成元。

**数学证书不删除 R。** 每次 FGMRES 矩阵作用仍通过原 MapPlan 的完整 `columns`，
包括全部 recycling 和原始复系数。Sylvester 逆只生成搜索方向。

## 3. 共享 FGMRES 数值契约

实现位于 `cpp/propagation/linear_solve.*`，采用 Saad 的 flexible 右预条件形式。
第 j 步保存实际的 \(z_j=M_j^{-1}v_j\)，对 \(Lz_j\) 进行 Arnoldi 正交化，最终更新
\(x=x_0+\sum_jy_jz_j\)。因此预条件作用可以随迭代改变，不会把它错误地从整个
线性组合外面提出来。固定 Sylvester 因子是该契约的一个普通消费者。

- 正交化消费已有 `runtime_ops::orthogonalize_twice`，基向量和预条件向量驻留在选定 Runtime。
- Hessenberg 的小数组和旋转在宿主控制；只有小投影系数从 Runtime 返回。
- 每个 RHS 使用独立二进制尺度。极小概率权重不会因另一个大 RHS 而被吞掉。
- 支持已有初值；隐式阶段可从旧因子解开始，再针对实际新阶段矩阵修正。
- 允许 `rtol=0`、正 `atol`，把积分控制器分配的阶段绝对误差预算直接交给同一求解器。
- 最大重启宽度 48，最多 32 个周期，工作向量按约 96 MiB 的驻留预算准入。
  输出、原方程 action 自己的工作区和数值因子另计；该数值不是整个进程峰值内存保证。

Hessenberg 估计只结束当前周期，不能直接接受答案。实际验收重新计算完整原残差
\(r=b-Lx\)，逐 RHS 要求

\[
\|r\|_2\le\mathrm{atol}+\mathrm{rtol}\|b\|_2
\]

\[
\|L^{-1}\|_2^{\mathrm{bound}}\|r\|_2\le\mathrm{atol}+\mathrm{rtol}\|x\|_2
\]

在列堆叠矩阵空间中，这里的向量 2 范数就是矩阵 Frobenius 范数。公共 MapPlan 还执行
原始数学分阶段作用的完整 Frobenius 残差检查，避免只验收数值组装出来的另一个矩阵。
这一原映射复验由结构化、迭代、Sylvester、稀疏及局域分组路线强制启用；显式给出
容差的一般数组路线也启用。默认且未给容差的纯稠密直接回退继续使用 Runtime LU
对原系数的逐列后向误差检查，没有在本轮增加额外的 MapPlan 作用复验。

局域旁观分组把一个原矩阵 RHS 变为 s² 个子 RHS 时，绝对预算按 atol/s 分配；
最终仍验收原矩阵的整体 Frobenius 残差。一个 16×4 的实际回归例在旧最大元素验收下，
rtol=0、atol=0.1 却返回整体残差 0.27405；新路径满足原预算。恢复最终物理权重后也
重新验收实际返回数组，不能让只在归一化坐标上合格的解在恢复尺度时静默下溢。

原有 `a(I-R)` 路径继续使用 \(\sqrt d/(1-q)\) 的保守放大界。它与新增 Frobenius
coercivity 证书不同，不能把两者的 q 或范数无条件混用。零 RHS 仍先完成全域可逆性
分析或完整数值分解，再返回零；没有新增“零 RHS 总能成功”的后门。

算法出处：[Saad, A Flexible Inner-Outer Preconditioned GMRES Algorithm,
SIAM J. Sci. Comput. 14(2), 461–469 (1993)](https://doi.org/10.1137/0914028)。
预条件成本、停止准则及方法适用条件参考
[Netlib Templates for the Solution of Linear Systems](https://netlib.org/templates/templates.html)。

## 4. 自动选择、缓存和公共使用

直接完整 Sylvester 方程仍先走原来的直接解。新增路线从 Hilbert 维数 16 起考虑；
对已获严格 q<1 证书的候选，再要求 q≤0.8 作为当前保守成本准入。这不是额外数学定理，
也不是任意问题的通用最优阈值。标量主部不提供有效预条件，完整对角问题也应由原有
直接/SCC 路径处理，因此均不选此路线。

新增因子与证明引用进入原有 256 MiB/64 项 MapStorage，不增加独立缓存或管理器。
缓存键仍包含数学 Map 和执行 Context，精度/设备改变不会复用另一 Runtime 的因子。
Native 私有诊断增加 preconditioners、iterations、preconditioner_calls、iterative_actions，
用于检验执行路径与性能；用户没有预条件器、重启长度或算法选择参数。

现有公共数学接口即可表达例如

```python
import numpy as np
import hilbera as hb

space = hb.HilbertSpace(*(hb.Ket() for _ in range(16)))
h = np.eye(16, k=1) + np.eye(16, k=-1)
a = hb.operator(0.5 * np.eye(16) + 1j * h, source=space)
k = hb.operator(0.1 * np.roll(np.eye(16), 1, axis=0), source=space)
L = hb.operator_map(left=a) + hb.operator_map(right=hb.dag(a)) - hb.kraus_map(k)
B = hb.operator(np.eye(16), source=space)
X = hb.solve(L, B)
```

这仍是 \(L(X)=B\) 的一般唯一解，不会因为 B 是正矩阵就给 L 声称自伴正定。
CG、MINRES、一般 ILU/ILUT 和左预条件尚未增加为生产自动路径；右 FGMRES 已覆盖
当前有价值的一般非正规主部。未来 CG 需要完整映射正定证据，MINRES 需要预条件内积
的自伴性，不能借用输入 DensityOperator 的 PSD 属性。

CUDA 缺少 Sylvester capability 时不走这条 CPU 因子路线，不把设备驻留数组静默下载到
CPU。原有适用的 Runtime 算法继续工作；Windows、oneMKL 实机与 CUDA 本轮没有验证。

## 5. 端到端代表问题和测量方法

代表问题为 \(L(X)=AX+XA^\dagger-KXK^\dagger\)，
\(A=2I+2iH+0.125J\)，J 是第一超对角移位，H 为固定种子的实对称稠密矩阵。
K 的复随机元素尺度为 0.16/n，固定种子 9207。已知一般复 X，直接生成完整 RHS。
这包含真实非正规主部和 genuine recycling 项，是通用数学基准，不是 NV 实验运行。

基准脚本 `benchmark_preconditioned.py` 位于本轮独立研究归档。每点独立进程、CPU 7、
Hilbera 与参考 BLAS 均单线程。首次计时包含公共 `solve` 的数学证明、数值准备、迭代和
原映射验收；热时间为 9 次完整公共调用中位数。输入表达式构造在计时之外。原始 JSON
记录源码 HEAD、实际二进制 SHA256、计数器、缓存、导出参考前峰值 RSS 与全方程误差。
FP64 比较使用 rtol=2e-14、atol=0，FP32 使用 rtol=3e-5、atol=0，并同时报告实际误差。

### 5.1 最终公共求解结果

表中起点为 `c6e85a5`，本轮预条件实现对应 `10d59b3`，稀疏精修修复对应 `ac77b41`。
实际测量的是同一最终候选二进制，SHA256 为
`b34067af9f3cdf71cb13aca47dfb3298e4e5db9ade82594d93dd1d529c99a22e`。
测量时尚未拆分提交，JSON 的 HEAD 为 `f871198`；四个核心求解文件的顺序拼接 SHA256 为
`f2e598d4556a1f3e52d1194ea6fb8bf062da30fb591a743f148db73c5a3e739e`，
归档脚本记录文件顺序与实际二进制，不把 HEAD 单独当成已构建源码快照。

| Hilbert 维数 / 精度 | 首次 ms，起点→本轮 | 热 ms，起点→本轮 | 相对解误差，起点→本轮 | 本轮首次迭代数 |
|---|---:|---:|---:|---:|
| 16 / FP64 | 25.684 → 3.695 | 0.179 → 0.372 | 9.67e-16 → 4.56e-16 | 5 |
| 16 / FP32 | 5.088 → 3.244 | 0.122 → 0.174 | 5.22e-07 → 2.88e-07 | 2 |
| 32 / FP64 | 501.785 → 12.873 | 2.399 → 1.301 | 1.45e-15 → 2.09e-15 | 4 |
| 32 / FP32 | 109.853 → 11.626 | 1.618 → 0.645 | 8.64e-07 → 2.26e-07 | 2 |
| 48 / FP64 | 2655.419 → 31.080 | 13.446 → 3.350 | 1.73e-15 → 7.81e-16 | 4 |
| 64 / FP64 | 预算拒绝 → 57.372 | — → 6.948 | — → 8.49e-16 | 4 |
| 32×4 旁观 / FP64 | 648.727 → 31.101 | 12.178 → 19.155 | 1.41e-15 → 2.22e-15 | 64 |
| 32×4 旁观 / FP32 | 200.012 → 20.318 | 7.069 → 8.699 | 8.58e-07 → 2.33e-07 | 32 |

“32×4 旁观”使用不透明的 128×128 联合矩阵 RHS；局域求解产生 16 个矩阵 RHS。
迭代数是一次完整公共求解的合计数，非平均每列次数。所有本轮测量均只建立一个
Sylvester 预条件因子，完整超算符物化计数为零；每个迭代方向仍消费完整 recycling。
把实际求得的解代入省略 recycling 的方程，残差为 4.89e-5 至 3.49e-4，明显大于
完整方程的残差与目标；该诊断记录的是同一个解在改动模型上的残差，并非另跑一次
删项方程求解。
本轮最终原残差 FP64 为 3.97e-16 至 1.20e-15，FP32 为 1.42e-7 至 2.09e-7。

| Hilbert 维数 / 精度 | Map 缓存 KiB，起点→本轮 | 峰值 RSS MiB，起点→本轮 |
|---|---:|---:|
| 16 / FP64 | 6145.1 → 24.5 | 46.23 → 39.12 |
| 16 / FP32 | 3073.1 → 12.5 | 41.65 → 39.16 |
| 32 / FP64 | 98308.1 → 96.5 | 159.35 → 39.21 |
| 32 / FP32 | 49156.1 → 48.5 | 98.95 → 39.12 |
| 48 / FP64 | 248841.1 → 216.5 | 528.21 → 43.21 |
| 64 / FP64 | — → 384.5 | — → 48.42 |
| 32×4 旁观 / FP64 | 98308.1 → 96.5 | 161.55 → 42.01 |
| 32×4 旁观 / FP32 | 49156.1 → 48.5 | 101.17 → 41.00 |

RSS 是各自独立进程在完整求解之后、导出参考之前的高水位，包括 Python、动态库、
输入、因子和工作区；缓存计费是原有 Context 中保留的对象，两列不是同一内存指标。
48 维起点的 528 MiB RSS 可以超过 256 MiB 缓存上限，因为准备时的临时矩阵不全驻留在
最终缓存。64 维起点实际执行后报告完整稠密求解超预算、无已认证替代路线；表中没有
给未完成基线虚构时间或结果。

![完整 recycling 方程的首次、热执行、缓存和实际误差](figures/preconditioned-bilateral-scaling.png)

### 5.2 成本分界及当前不足

32 维 FP64 首次下降约 39 倍，热调用约 1.84 倍；48 维分别约 85 倍和 4.01 倍。
这些结果来自同一原方程和机器精度量级的实际误差。FP32 32 维首次约 9.45 倍、热调用
约 2.51 倍，实测误差也低于原生稠密基线。

**小问题和批量热调用并非全部获益。** 16 维 FP64 的首次准备由 25.684 降至 3.695 ms，
但热调用从 0.179 升至 0.372 ms；按这组时间估算，额外约 114 次热复用后原稠密因子
累计时间可以反超。FP32 对应约 35 次。自动准入选择目前优先避免首次超算符准备和
持续 n⁴ 缓存，不会依据尚未发生的未来调用次数承诺最优。

32×4 旁观批量时，本轮共用因子却仍逐 RHS 建立 Krylov 基，热调用分别比起点慢约
57%（FP64）和 23%（FP32）。首次时间和缓存有明确收益，但不能据此声称多 RHS 热吞吐
已经优化完成。具有独立数学价值的下一步是批量 Sylvester 作用与块 Krylov 复用、根据
长期重复次数及内存预算调整已有表示；无需新增预条件管理器。

### 5.3 聚焦本地验证

在上述最终二进制上运行 `test_preconditioned_solve.py`、`test_structured_solve.py`、
`test_bilateral_solve.py` 和 `test_sparse_direct_solve.py`，得到 **69 通过、1 跳过**。
跳过是既有 FP32 近奇异收缩例，不是本轮新增跳过。覆盖 FP32/FP64、非正规完整 recycling、
因子复用、联合旁观 RHS、全域隐藏零空间与零 RHS、极小权重、原方程整体 Frobenius
预算，以及物理尺度恢复后 FP32 无法表示结果的明确拒绝。这是与修改直接相关的验证，
不冒充全项目测试计数。

不能将 Hilbert n 与向量化维数 n² 混淆；实际完整系数需要 n⁴ 个复数。
新路线没有展开完整超算符，仍保留 n² 大小的一般解及 Krylov 方向；不宣称解本身低秩。

## 6. 高填充稀疏提供者实际对照

`benchmark_sparse_provider.py` 生成固定种子 719 的复非对称随机图矩阵。n=1024，
每行产生 8 个随机连接，合并及加对角后 nnz=9,184。对角取 2 加该行非对角模之和，
保证严格对角占优。所有提供者使用同一数学矩阵、同一精度、同一 RHS 和单线程。
这是一般不可约高填充负载，不是上一轮规则带状网格的重复测试。

SciPy 1.17.0 提供的 SuperLU 输出 L/U 共 558,703 个非零，填充比约 60.83；
ILUT 采用 drop_tol=1e-3、fill_factor=8，仅作为研究对照。完整误差全部由原 A、B 重新计算。

| 精度 / RHS | 提供者 | 准备 ms | 热完整 solve ms | 相对解误差 | 最大逐列原残差 |
|---|---|---:|---:|---:|---:|
| FP64 / 1 | 起点 Hilbera Eigen SparseLU | 109.771 | 1.112 | 8.75e-16 | 8.70e-16 |
| FP64 / 1 | SciPy SuperLU | 108.548 | 0.786 | 8.41e-16 | 8.36e-16 |
| FP64 / 16 | 起点 Hilbera Eigen SparseLU | 109.064 | 30.413 | 1.24e-16 | 1.18e-16 |
| FP64 / 16 | SciPy SuperLU | 169.593 | 8.740 | 8.73e-16 | 9.28e-16 |
| FP32 / 16 | 起点 Hilbera Eigen SparseLU | 89.618 | 26.389 | 6.68e-8 | 2.67e-8 |
| FP32 / 16 | SciPy SuperLU | 104.224 | 10.096 | 3.45e-7 | 3.59e-7 |
| FP64 / 16 | SciPy ILUT + GMRES | 23.538 | 22.916 | 5.95e-12 | 9.35e-12 |

**这里不是完全相同检查成本的裸内核比赛。** Hilbera SparseLU 的准备包括完整逆条件
估计，solve 包括独立列缩放、宽精度原残差和必要修正；SciPy 对照执行其 SuperLU solve
后增加逐列原残差检查，但没有冒充同一个 GECON/LACN2 与宽精度验收实现。
FP64 16 RHS 的原生结果更准确，也发生了相应额外工作。ILUT 的误差目标是 1e-11，
明显不同于完整 LU 的机器精度结果，不能仅按耗时宣称等精度胜出。

Hilbera FP64 因子保留计费 13,654,296 B；SuperLU 可见 L/U 数组载荷 11,182,260 B，
后者不含提供者所有容量、原矩阵和工作区，二者不能直接当作同一种“完整因子内存”。
独立进程 FP64/16 RHS 的峰值 RSS 为约 75.16 MiB 与 71.64 MiB，分别包含各自 Python、
已加载库、输入和提供者。ILUT 的可见 L/U 载荷 919,960 B，填充比 4.96，峰值约
51.35 MiB；16 RHS 合计 114 次 GMRES 迭代，每次求解都保留完整原矩阵作用。

### 6.1 由实测定位到的生产修复

原有 SparseLU 热循环只要一列未通过宽精度后向残差，就对整批列重新回代修正。
本轮改为把尚未通过的残差列按递增索引原地压到现有残差工作区左侧，只回代这些列，
并只重新验收实际更新的列。因为第 j 个失败列的原索引不小于 j，原地打包不会覆盖后续
尚未读取的源列，也没有新分配一份矩阵 slab。所有列第一次完整验收仍在，
完整矩阵 LU、逆条件估计、列尺度、非有限检查和每列原有 `8*epsilon` 后向阈值均保留。
这项优化不要求换提供者。

为排除同时工作的系统负载波动，对同一矩阵作紧邻基线/本轮配对，得到

| 精度 / 16 RHS | 热 solve ms，起点→本轮 | 相对解误差，起点→本轮 | 本轮最大逐列原残差 |
|---|---:|---:|---:|
| FP64 | 32.928 → 22.281 | 1.24e-16 → 7.16e-16 | 9.42e-16 |
| FP32 | 25.330 → 14.680 | 6.68e-8 → 3.48e-7 | 3.76e-7 |

FP64 保持机器精度量级；FP32 原先已经合格的列被其他列带着多精化一次，本轮取消这份
额外工作，因此最终实测误差有所升高。不能把这组结果说成逐位一致或完全相同的实际误差。
两者都满足未改动的后向精度契约；本轮 FP32 的实际误差也与 SuperLU 对照处于同一量级。

准备过程完全未改，FP64/FP32 因子载荷和条件估计也逐值相同。配对准备时间分别是
155.978→113.741 ms 和 101.823→100.355 ms；这是独立调用的波动，不宣称因子准备获益。
热中位数下降约 1.48 倍和 1.73 倍；样本中仍有系统抖动，原始五次热时间完整保留。
一组较早本轮热样本从 21.3 ms 跳至 36.4 ms，因系统负载不稳定没有用它计算加速比，
但原始 `sparse-eigen-selective-*.json` 仍保留。配对结果使用 `sparse-eigen-paired-*.json`。

![同高填充负载下提供者、逐列修正成本与实际误差](figures/preconditioned-sparse-providers.png)

测量表明，SuperLU 的多 RHS 吞吐具有继续原生集成研究的价值，不能再说只是文献候选。
本轮尚未把 SciPy 的封装变成 Hilbera 生产依赖：仍缺与既有完整条件估计、宽残差、因子
生命周期及预算一致的 C++ 提供者，以及 Windows 和 wheel 打包验证。没有因研究脚本能
调用它就假装已实现生产级可选提供者。

[SuperLU 官方](https://portal.nersc.gov/project/sparse/superlu/)给出实/复单/双精度、
顺序、多线程和分布式不同版本，以及顺序包的 ILUTP 能力。
[源码许可证](https://github.com/xiaoyeli/superlu/blob/master/License.txt)允许附带条款的源码
和二进制再分发；未来引入需要保留版权、许可及免责声明，并明确选择的整数索引 ABI。
这不是本轮新增依赖，未改变现有 LP64 BLAS/LAPACK、MIT 项目许可和 nanobind ABI3。

## 7. 稀疏不定分解和后续边界

现有稀疏惯性计数仍消费经重构残差与逆扰动边界验证的 LDLT 候选，尚未变成通用带主元
稀疏 Hermitian 不定求解器。SuperLU 的 LU 和 ILUTP 也不能仅凭 U 对角符号提供正确惯性。

oneMKL PARDISO 文档明确包含 `mtype=-4` 的复 Hermitian 不定系统，`iparm[20]` 可选
1×1/2×2 Bunch–Kaufman 主元，并有惯性输出。依据来自
[矩阵类型说明](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/intel-onemkl-pardiso-parameters-in-tabular-form.html)
与 [iparm 文档](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/pardiso-iparm-parameter.html)。
这些是提供者能力信息，**本轮没有 PARDISO 实机性能数据**。必须处理扰动主元、近零
分界、原 Hermitian 作用的重构误差和完整谱计数后，才能替换当前惯性路径。

后续有价值的工作是：扩大非 coercive 的全域逆证书来源、对已认证完整 sparse 系数自动
生成不完全分解、真正复用稀疏符号分析和块 Krylov 子空间，并在同一原方程误差预算下
评估 SuperLU/PARDISO。当前不把随机探测、一次 RHS 收敛或少量 Ritz 值充当这些证书。
