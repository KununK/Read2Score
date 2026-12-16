# 阶段 6.1 的 CAT 对照实验

## 样本与训练边界

八个主池及补充的 Clean150 采用阶段六样本顺序和五折种子 20261211。Clean150 使用阶段 5.1 的 CleanReader 题序与 Tree-File-2Call 读题结果。相同系统在同一切片内的所有方法共享折号。每次拟合只读取该折训练行，七个系统的 Controlled100 每折只有五或六个训练系统，结论受样本规模限制。全卷标签只用于训练行拟合、已选题作答及最后的评价。每份选择记录均以对未观测结果取反的方式复核，选择和预测应保持不变。静态历史选择在仅输入训练行的函数中完成。

Clean150 对所有阅卷人使用阶段 5.1 的 shared Domain，主模块固定为同一份历史 DeepSeek OpenHands 读仓记录。其他池保持阶段六的领域距离不变。不同阅卷人提供自己的难度及有效掩码。领域和难度各占 0.5。静态核心在每个领域按比例分配名额，先做确定性 BUILD 初始化，再在各簇内更新 medoid，复用阶段三函数，无全局交换搜索。无效记录坐标为零，静态核心和分批路由均只允许选有效题。两种逐题 Fluid 遵循相同的官方引擎，在全部未作答题中选信息量最大者，保留中性难度题。遇到相同信息量，采用固定题序中的首个最大者。

## 选样规则与 MAP

- Static 一次选满 K 道公共题。MoE 取向上取整的 75% 作为公共题，第二波对每个领域设置上限，取其全卷占比乘第二波题量并向上取整。所有领域均达到上限时按冻结实现放宽。
- Unlocked75 只移除上限。Unlocked 50/50 继续把公共题改为向上取整的 50%。Unlocked25 与 BatchCAT 第一批题相同，取 max(1, round(K/4))，Python 对正好半整数取最近偶数。Unlocked25 一次选完剩余题，BatchCAT 则均分三波并依次将余数加在前几波，K 小于 4 时只做 K 波。
- 每次选择新批次前用已有全部响应拟合能力，批内固定能力，按 4p(1−p) 加 0.5 倍最近已选题的双视图距离贪心选题。每新选一题即更新距离，批内不会读取本批响应。
- 零历史概率为 sigmoid(θ − 0.5b)。使用独立高斯先验 N(0,4)，MAP 得分方程的正则项为 −0.25θ。常规路径使用仓库 48 次二分求根。逐题路径直接调用 [Fluid 官方实现](https://github.com/allenai/fluid-benchmarking/tree/d704b147489dc6b80051b1646561979cf7468f0a)，传入单位区分度和 0.5b 的题目阈值，起点为 0，sigma0 为 2，能力范围为 ±30，根容差为 10⁻¹¹。若改用 0.5 区分度和原始 b，则能力、先验标准差和能力边界必须同时扩大两倍。cat_tests.py 验证了两种参数化和仓库二分求根所得概率一致，也逐步核验选题次序。
- 标准读出对全部题目的拟合概率求均值。observed 读出对已测题使用实际结果，再对全卷求均值。两种读出共用完全相同的题目和能力。对残差校正的影响只在同一次选择上比较。

## 历史参照与机制分解

训练折拟合阶段六的 2PL，logit 为 aθ − d，Fluid 接收的阈值为 d/a。gp-IRT 与历史 Fluid 使用同一折的同一组参数。前者选择历史题目响应曲线的 medoid，读出以训练折估计的偏差和方差决定簇均值与已测真值回填的混合比例。后者每次按 a²p(1−p) 选一题，沿用阶段六引擎默认先验 N(0,1)、能力边界 ±4 和容差 10⁻⁶。MAE 的正向增益可按前一算子的 MAE 减后一算子的 MAE 计算，逐步相加恢复端点差。路径不同，各阶段的归因也会变化。

1. 同一训练参数下，从 gp-IRT 依次切换至 Hist-Static-2PL 的 observed、Hist-Static-2PL 的标准读出、Fluid-IRT-CAT。三步分别改变簇权重收缩、真值回填、逐题选样。冻结历史先验精度 1，最后一步也含默认引擎数值限制的影响。
2. 同一逐题策略下，从 ZeroHist-Fluid-CAT 依次切换至 Hist-Online-Intercept、Hist-Online-2PL-Matched、Fluid-IRT-CAT。先将 0.5b 换成历史 2PL 的 d 并维持 a=1；再恢复 a，维持先验精度 0.25 和相同求解参数；最后恢复阶段六先验及引擎默认边界、精度。单位斜率对照沿用已拟合截距 d，未重新拟合 1PL。该切换同时改变在线题目选择和最终读出。
3. 分批路径从 MoE 切换至 Unlocked75、Unlocked 50/50、Unlocked25、BatchCAT。最后两者首批完全相同，分别采用一次和三次自适应微批，便于估计刷新次数的贡献。

## 静态与在线的交叉核验

共同先验精度为 0.25。cat_factorial.py 仅对 DeepSeek 的九池进行如下 3×2 交叉计算。表中括号为存放位置，主文件按系统逐条记录每波索引。

|选题策略|冻结 DeepSeek 参数|训练折 2PL 参数|
|---|---|---|
|冻结双视图静态题集|Read2Score-Static（主文件）|Hist-DSCore-2PL-Matched（补充文件）|
|训练折 gp-IRT 静态题集|DS-GPCore-Matched（补充文件）|Hist-GPCore-2PL-Matched（补充文件）|
|逐题在线 Fluid|ZeroHist-Fluid-CAT（主文件）|Hist-Online-2PL-Matched（主文件）|

同一行的两种静态读出严格使用相同题集，逐题行根据各自参数实时重选。gp-IRT 静态题集即便使用冻结难度读出也依赖历史选题。可对每个静态起点分别做两因素分解。以 A、B 表示静态从左至右的 MAE，C、D 表示逐题从左至右的 MAE，按两条改变顺序等权平均，参数贡献为 ((A−B)+(C−D))/2，在线策略贡献为 ((A−C)+(B−D))/2，两者之和为 A−D。估分在相同折和预算上配对，结果描述已选算法的替换效应，不能外推至其他先验或能力分布。独立脚本使用 Brent 法重新拟合所有单元格的已测响应，核对已有三格的读出以及每折静态 gp 题集，并翻转所有未观测标签复核新增三格。

## 计时和复算

静态建图、离线训练、首次生成固定核心及最终读出沿用既有模拟口径。静态方法无在线路由。分批方法累计从上批全部响应返回至选完下批的时间。逐题方法测实际官方引擎运行时间，包含最后一次 MAP 更新。主方法逐系统取五次 perf_counter_ns 的中位数，供 8-worker 模拟使用。补充参数对照仅测一次，未用于主时间表。计时不包括独立反事实复核。

在仓库根目录调用实验环境的 Python，并指定 -B 避免向旧代码目录写入字节码。原始运行按池并行，命令可增加 --pool 选定子集并用 --workers 控制 CPU 进程数。第二步须有完整的新画像。

```sh
python -B experiments/phase6_1/cat_run.py DS History
python -B experiments/phase6_1/cat_run.py Astra Luna Ensemble
python -B experiments/phase6_1/cat_factorial.py
python -B experiments/phase6_1/cat_tests.py --final
```

主文件保存在 outputs/p61-cat 下，每池每画像一份 JSONL。data/phase6_1/cat 下存放各池的矩阵、题序、能力配对、回放核验及补充的 factorial.jsonl。cat_io.records(extra=True) 读取主文件与消融，cat_io.factorial() 读取三个额外交叉单元格。所有 waves 元素均为各池题目清单的零起始索引。

## 额外敏感性检查

```sh
python -B experiments/phase6_1/cat_mask.py
python -B experiments/phase6_1/cat_bound.py
```

第一条命令在 DeepSeek 有缺失的池上只改变逐题在线的选题资格，移除无效题后的候选题保持原序。最终积分仍使用包含中性难度题的整卷，标准结果完全保留。见 data/phase6_1/cat/invalid_sensitivity.csv 和 invalid_choices.csv。

第二条命令在同一训练折 2PL 与 ridge=1 下，比较能力边界 ±4 和 ±30 对两种选题策略的影响。静态对同一 gp-IRT 题集的 MAP 无约束根投影到 ±4，严格凹目标下与有界最优解等价。在线每次更新都可能碰到边界并改变后续题目，因此按 ±30 重新运行完整官方引擎。另将求解容差从 10⁻⁶ 收紧到 10⁻¹¹，检查参数改变和数值误差的区别。见 data/phase6_1/cat/boundary_sensitivity.csv 和 boundary_systems.csv。表中正向 gain 均指左端 MAE 减去右端 MAE，单位为百分点。
