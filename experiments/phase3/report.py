"""Chinese report and linked evidence, based on the frozen study."""
from collections import Counter
import json
import numpy as np
from audit import summarize
from evaluate import REPORT, PROFILE, ROOT, DATA, load, write_json
from tables import appendix, table, index, md, fmt, COLD, WARM, ABLATE, NAMES

data = json.loads((REPORT/'study.json').read_text())
rows = [json.loads(s) for s in PROFILE.read_text().splitlines()]
audit = summarize(data,rows)
lookup = index(data)
appendix(data)
parts = []


def add(text):
    parts.append(text.strip())


def routed(pool,k):
    return [r for r in data['routes'] if r['pool']==pool and r['k']==k]


def coverage():
    lines=[]
    for r in audit['repositories']:
        lines.append([r['series'],r['n'],r['valid'],r['model_calls'],r['forced_final_call'],
            fmt(100*r['p_mean']),f"{r['b50']:.2f} [{r['b25']:.2f}, {r['b75']:.2f}]",
            f"{r['output_tokens']:,}",fmt(r['cost_yuan'],3),fmt(r['seconds_avg'],1)])
    return md(['仓库或题池','题数','合规','调用','收尾','平均 p / %','b 中位数 [Q1, Q3]','输出 Token','费用 / ¥','秒/题'],lines)


def transfer():
    lines=[]
    for r in audit['auc_summary']:
        if r['metric'] != 'auc_b':
            continue
        rest={x['metric']:x['mean'] for x in audit['auc_summary'] if x['pool']==r['pool']}
        lines.append([r['pool'],r['n'],f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]",
                      f"{r['minimum']:.3f}–{r['maximum']:.3f}",fmt(r['median'],3),
                      fmt(rest['auc_p'],3),fmt(rest['auc_valid'],3)])
    return md(['题池','可算 AUC 的提交数','−b 平均 [95% CI]','范围','中位数','仅 p','−b 仅合规'],lines)


def router():
    lines=[]
    for k in [20,40,60]:
        group=routed('Public500',k)
        unique=lambda key:len(set(tuple(r[key]) if isinstance(r[key],list) else r[key] for r in group))
        def span(key):
            values=[r[key] for r in group]
            return f"{min(values):.2f}–{max(values):.2f}"
        lines.append([k,len(group[0]['shared']),len(group[0]['routed']),unique('routed'),
                      span('routed_mean_b'),unique('hits'),unique('theta')])
    return md(['K','公共','路由','不同路由序列','路由题平均 b 范围','不同命中数','不同能力值'],lines)


def paired():
    lines=[]
    for p in ['Public500','Rest400','Clean150','Controlled100']:
        for k in sorted({r['k'] for r in data['paired'] if r['pool']==p}):
            values=[]
            for key in ['mae','tau']:
                r=next(r for r in data['paired'] if r['reference']=='Read-Static' and r['pool']==p
                       and r['k']==k and r['metric']==key)
                values.append(f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
            lines.append([p,k,*values])
    return md(['题池','K','动态减静态 ΔMAE / pp','动态减静态 Δτ-b'],lines)


def intro():
    add("""# Read-MoE-CAT 在新题和新 Agent 上能还原多少整卷信息？

阶段三 · SWE-bench Verified · 固定实做预算的回放实验

**一份读题难度图可以跨 Agent 区分成败。动态选题能降低部分预算下的估分误差，但增益随题池和预算变化。** 同一个 DeepSeek Flash 读题器的难度序在 67 个公开提交上的平均 AUROC 为 0.743，在封存 150 题上为 0.775。全 500 题中，仅用一次读题的口头概率给每个 Agent 打分都会得到 74.69%，公开提交实测从 0.4% 到 79.2%，均值 57.09%。

- **固定实做题数。** 在 500 题中实做 20、40、60 题，动态版 MAE 为 6.34、3.97、3.52 pp，均低于随机抽样的 7.93、5.50、4.35 pp。动态版的 τ-b 为 0.804、0.788、0.847，只有 K=20 超过均匀随机。
- **固定难度曲线。** 相对静态版，动态版在 K=40 的 MAE 降低 0.68 pp，τ-b 降低 0.061。K=20 的动态版 MAE 反而高出 1.47 pp。新题 Rest400 上 K=40 的 MAE 从 7.26 降到 3.98 pp。公开 500 题的结果不足以支持稳定的动态路由优势。
- **冻结检验。** Clean150 上 K=20、40、60 的动态版 MAE 为 6.50、3.36、2.57 pp。同预算的 gp-IRT 为 5.53、2.69、1.86 pp。未见题上零历史方案节省了目标题池的历史训练矩阵，具备历史矩阵时仍有明显精度差距。
- **跨 Harness 迁移。** 原五档的迁移 AUROC 为 0.766–0.822。修复后的 Qwen2.5-Coder 7B、14B 只有 1 和 7 道成功题，对应 AUROC 为 0.515 和 0.684。K=20 时七档动态版 MAE 为 4.65 pp，τ-b 为 0.905。公开提交缺少统一 150 步的可核验预算，漂移对照使用 62 个混合预算训练提交。

[完整数表及置信区间](tables.md) · [指标 CSV](metrics.csv) · [逐 Agent 估分与偏差](predictions.csv) · [逐题路由](routes.csv) · [实验 JSON](study.json) · [质量审计](audit.json)
""")
    add("""## 1　从口头自评到共享难度图

前两阶段提供了三个可以单独检验的观察。仅看题面的 A2 在 96 道格式有效的题上预测均值为 90.01%。DeepSeek Flash 高思考的三档解题上限从 15 步放宽到 150 步，真实通过率从 55% 升至 85%，各自 B2 的整卷预测只相差 0.93 pp。加入 NoThink 后四档 B2 的 τ-b 为 0。MATH-500 全思考自评消耗了实做思考 Token 的 98.21%，单题比值中位数达到 1.22。思考量支持自评成本接近解题的判断，仅凭 Token 数无法还原思考内容。[阶段一](../12_10/report.md) · [阶段二](../12_11_phase2/report.md) · [数学统计](../12_11_phase2/math_reasoning.csv)

同一模型不同预算的各自 B2 在前三档上取得约 0.769–0.807 的 AUROC，NoThink 为 0.638，Qwen3-Coder-30B 自身为 0.575。阶段三把读题器固定为 H150 的 B2，以同一份排序对所有 Agent 的真实标签计分，直接检验可迁移性。[原始自评分项](../12_11_phase2/swe_main.csv)

### 1.1　数据边界与费用

采用官方 Parquet 的原始行序，前 100 和后 400 个 ID 不重叠，并集为 500。后 400 题按任务清单投影到 ID、仓库、初始提交、镜像、公开题面五列，镜像 400/400 齐全。特征仅来自公开列、原始仓库阅读动作与自评调用日志。构建画像时只读逐题自评记录，避开带配对分数的汇总。源文件 SHA-256 为 030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25。[官方固定版本](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/78f471bf655a3137b2e8a75af1501690ec009ec3) · [后 400 题](../../../Read2Score/data/verified-rest400.json) · [画像 CSV](../../../Read2Score/data/read2profile-verified500.csv) · [画像 JSONL](../../../Read2Score/data/read2profile-verified500.jsonl)

前 100 题复用原 B2。后 400 题使用相同的 DeepSeek Flash high thinking、OpenHands 默认 CLI 工具与 repo_prob 模板，目标 150 步、1,800 秒，至多 5 次调用，末次关闭工具，8 路并行。三道冒烟分别使用 4、5、5 次调用。首次整批有一道 requests-1142 在检出阶段遇到镜像残留的未跟踪 build/，在一次性容器中清理后单独补齐，第一次模型调用数为 0。正式 400 题共 1,899 次请求均为 HTTP 200，累计墙钟 2,004.37 秒，计费 ¥14.714，另计冒烟 ¥0.098。[批次审计](scan_runs.csv)

500 题合计 2,360 次模型调用，输入 25,729,138 Token，命中缓存 18,363,136，未命中 7,366,002，输出 2,693,625，含思考 2,347,983。沿用阶段一每百万 Token 命中 ¥0.02、未命中 ¥1、输出 ¥4 的核算费率，共 ¥18.508。逐题时长之和 19,907.28 秒，平均 39.81 秒。首轮画像是一次性成本，K 只计每个新 Agent 的实做题数。公开评测来自历史标签回放，无法据此计算各提交同人民币预算下的排名。""")
    add(coverage())
    add("""![仓库分布与公开 AUROC](panorama.png)

左图箱体为四分位区间，须线延伸到距箱体 1.5 倍四分位距内最远的观测。Flask 仅 1 题、Seaborn 仅 2 题，极端中位数受小样本影响。右图最低和最高值分别来自 RAG GPT-3.5 和 RAG GPT-4，前者全卷只解决两题，后者解决 14 题。[矢量图](panorama.pdf) · [仓库明细](repositories.csv)

### 1.2　三维视图的可观测边界

- **Domain** 使用仓库名、动作触及最多的前两级目录、题面字符数、代码块和 Traceback 标记。主目录是阅读位置的代理量。
- **Interaction** 使用调用数、显式文件路径去重数、目录数、搜索动作占比和强制收尾。文件路径来自终端命令及编辑器路径，目录跨度也计入显式搜索路径。递归搜索展开、命令失败和路径歧义使该项有测量误差。搜索动作按含检索子命令的动作计数，分母为终端和编辑器动作。
- **Read-Difficulty** 记录口头概率、累计思考和输出 Token、合规性。按概率从高至低、同概率时输出从少至多排序，完全相同取平均秩。令易到难的秩为 r，u = 1 − (r − 0.5)/N，b = −ln[u/(1−u)]。每个题池单独排秩，b 越大越难。保持次序及并列关系的整体平移不会改变 b。裁剪或取整导致的新并列会改变次序。""")
    checks=audit['actions']
    total=lambda k:sum(r[k] for r in checks)
    add(f"""500 题中 493 题合规，5 题格式无效，2 题达到调用上限。兜底概率按原协议置零并保留在总体中，代表题和边界题优先用合规项。本次实际入选的 CAT 题全部合规。500 个工作区结束时均干净。

这里“零实做”指画像阶段没有提交补丁和运行官方评分。默认工具下的提示词约束不能证明全程纯静态。共 {total('events'):,} 个动作，日志命中缓存目录、git fsck/cat-file 或 curl 共 {total('outside')} 次，Python 命令 {total('python')} 次，其中含仓库导入字样 {total('import_like')} 次，常见测试命令模式命中 {total('test_like')} 次。动作文本只记录请求意图。排除含这些越界、Python 或测试命令的题目后，余 {audit['clean_count']} 题的平均 AUROC 为 {audit['clean_auc']:.3f}。[逐题动作审计](actions.csv) · [特征实现](../../../Read2Score/experiments/phase3/profiles.py)""")
    add(transfer())
    add("""AUROC 以成功为正类，用 −b 或 p 打分，并列计半。用 b 预测失败所得数值相同。每个提交等权，单类标签的 AUC 记缺失。公开 500 题的 −b 与 p 相差约 0.003，排序大部分信号来自口头概率本身。[逐提交 AUROC](transfer.csv) · [汇总](auc_summary.csv)""")


def design():
    add("""## 2　开发、冻结与评测对象

**官方记录。** 固定 SWE-bench/experiments 的提交 40f164d5b8f1d249bf95a6df8b74b577fd8e519d，仅取评测摘要、元数据和说明。182 个目录中 47 个缺少官方逐题结果列表，6 个旧格式记录无法闭合到 500 个题号，41 个有缺失日志，21 个空生成超过 5 题。其余 67 个评测向量互异，所有成功题号均属于官方全集。按 resolved 成员关系记 1/0，实际对象是提交配置，同一框架可能有多个版本或模型。[官方固定目录](https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified) · [逐项筛选](submissions.csv) · [归档摘要](../../../Read2Score/external/swebench-experiments/download.json)

| 题池 | 提交数 | 题目和覆盖规则 | 用途 |
|---|---:|---|---|
| Public500 | 67 | 500 题均有官方计分口径，零缺日志，最多 1% 官方空生成 | 覆盖 OpenHands、SWE-agent、Agentless、Moatless、AutoCodeRover 等 |
| Strict500 | 30 | 上述提交中空生成也为零 | 检查来源覆盖对结论的影响 |
| Rest400 / Strict400 | 67 / 30 | 官方后 400 题，未参与选参 | 未见题泛化 |
| Clean150 / Strict150 | 67 / 30 | 原封存题号，均在后 400 题内 | 冻结后一次评估 |
| Controlled100 | 7 | 原始前 100 题，两个本地配置重新实做 | 已见题上的新 Agent 和 Harness 漂移 |
| Drift6 | 6 | 受控池去掉 DS-Flash-H150 | 专看受控变体 |

Public500 中额外的 37 个提交共有 78 个官方空生成项，沿用榜单分母计失败。旧格式若明确记录 reset_failed 也保留榜单口径，共 4 项。严格组限定提交和日志覆盖，仍可能包含官方运行异常。公开池含 4 个早期 RAG 基线，能力跨度会影响排序相关性。Clean150 与 Rest400 嵌套，两者都包含在 500 题总表中。抽样回放使用同一批原始标签，不能将三块结果当作三次独立复现。[公开矩阵](../../../Read2Score/data/phase3/public.csv) · [零空生成矩阵](../../../Read2Score/data/phase3/strict.csv) · [受控矩阵](../../../Read2Score/data/phase3/controlled.csv)

**开发协议。** 从全卷未纳入的提交中选出 first100 日志齐全且无空生成的 17 个配置，排除可识别的 DeepSeek 和 Qwen 系列。开发程序只消费这 17×100 个标签，和公开、受控测试提交分离。first100 仅覆盖 Django 和 Astropy，合计 78 与 22 题。零历史指应用已冻结策略时，冷启动方法无需目标新题池的历史实做矩阵。研究过程利用过这份开发标签，Full500 包含开发题，跨题结论重点看 Rest400 和 Clean150。

动态比例 50% 或 75% 公共题，静态 100% 公共题。斜率取 0.25、0.5、1，动态多样性权重取 0、0.5、1。用 K=10、15、20、30 四档等权平均 MAE 最小化，平局先比 τ-b 再比 RMSE。动态版和静态版分别选参，主消融固定同一斜率。评测前冻结配置、实现与输入哈希。封存文件只读提取题号并对照阶段一 SHA-256，未对该清单发起新实做。[开发矩阵](../../../Read2Score/data/phase3/development.csv) · [冻结记录](../../../Read2Score/data/phase3/freeze.json) · [全部 21 组](grid.csv)""")
    best=[]
    for share in [.5,.75,1.]:
        r=min((r for r in data['lock']['grid'] if r['shared']==share),key=lambda r:r['mae'])
        best.append([f'{share:.0%}',r['alpha'],r['diversity'],fmt(r['mae']),fmt(r['rmse']),fmt(r['tau'],3),fmt(r['rho'],3)])
    add(md(['公共比例','α','多样性权重','开发 MAE','RMSE','τ-b','ρ'],best))
    add(r"""## 3　Read-MoE-CAT 的两次决策

1. **固定公共题。** 三个视图的距离等权。领域距离中仓库不同占 0.6，模块不同占 0.2，其余 0.2 取三项题面特征的平均绝对秩差。交互距离取五个交互量的平均绝对秩差。难度距离取 Logistic 分位坐标之差的绝对值。按仓库题量分配向上取整的 0.75K 个席位，在各仓库用贪心 BUILD 初始化和簇内中心迭代选 medoid。选择中心时优先取合规读数，极小仓库可能只在路由阶段入选。
2. **估能力。** 只有已选题的成败进入能力拟合。给定观测集 \(I\)，求解 \(\sum_{i\in I}[Y_i-\sigma(\theta-0.5 b_i)]-0.25\theta=0\)。高斯先验让全对、全错仍有有限解。用二分法估计第一阶段的 \(\hat\theta_1\)。
3. **动态边界题。** 固定第一阶段能力，令 \(p_i=\sigma(\hat\theta_1-0.5b_i)\)。对尚未实做的题，按 \(4p_i(1-p_i)+0.5\min_{j\in I}d(i,j)\) 贪心选择。后一项随已选题更新。每仓路由名额以上取整的比例配额为上限，全部饱和时放宽。该阶段一次决定全部边界题，期间没有查看路由题成败。这里的专家是题目集合。
4. **整卷还原。** 用全部 K 个二值结果更新能力，估分 \(\hat S=N^{-1}\sum_i\sigma(\hat\theta-0.5b_i)\)。GREG 版按最近入选题构造后分层，将每个代表的观测残差按覆盖份额加回 \(\hat S\)，截到 [0,1]。确定性选题下校正量带模型假设。单独的无偏均值版用三视图聚成 K 个簇，每簇等概率抽 1 题，按簇大小加权。该随机设计让每道题都有正入选概率。[算法代码](../../../Read2Score/experiments/phase3/methods.py)

![同一 K 下的公共覆盖、能力边界与估分](routing.png)

蓝点为公共题，绿点为每个 Agent 的路由题，纵轴用实测通过率排序仅用于作图。右图每个点是一个提交的一次全卷估计。[矢量图](routing.pdf) · [路由清单及能力值](routes.csv)""")
    add(router())
    add("""K=20 时全卷直接计数的步长为 5 pp，实际命中数只有 14 种，曲线估分产生 26 个能力值。相同公共题得分会产生相同路由，同一路由下总命中数相同仍然并列。该设计缓解了量化平局，保留了二值观测的信息上限。

### 3.1　同 K 的冷、热启动对照

- **冷启动。** Uniform 等概率无放回，Repo 按仓库规模分配整数名额并保证每层至少 1 题，按层大小加权。Issue-Medoids 仅用公开题面的一元和二元词 TF-IDF 向量、余弦距离和 K-Medoids，按簇大小加权。该对照测量词法表示。Read-Static 用全部 K 个固定三视图中心与相同 α。另列开发集独立选出的静态 α=0.25。
- **跨 Agent 评测。** 公开池固定种子打乱后分五折，每个测试提交仅在其留出折预测一次。每折只在训练行拟合、选锚、做线性校准。合并全部折外估计计算整榜相关性。相同题池的全量真分仅用于事后计分。热启动方法需其他 Agent 在该题池上的历史全量标签。
- **Mid。** 按训练历史通过率闭区间 30%–70% 选题，在集合内无放回抽 K 题，分别报告均值与训练行普通最小二乘校准。论文协议使用整个中间区间，本实验为配平 K 加了抽样。150 题池有些折不足 K，此时取完整区间，并从区间外按距 50% 最近补齐，逐折记录数量。K=60 时这些补齐使标准差可为零。[Efficient Benchmarking of AI Agents](https://arxiv.org/abs/2603.23749) · [各折记录](training.csv)
- **IRT。** 训练单维 2PL，联合 MAP 估计能力、正斜率和截距，按训练 Agent 的正确概率向量做 K-Medoids。p-IRT 保留已观测题真实标签，对未测题加总模型预测。gp-IRT 加入按簇大小加权的观测均值，权重为训练内留半预测误差平方除以该项加平均项目方差除以 K。训练内按行和题序奇偶留半，测试 Agent 全程隔离。实现按该论文的估计式适配单一基准。[tinyBenchmarks 第 5 页](https://arxiv.org/pdf/2402.14992#page=5)
- **Outcome-KRR。** 训练行的中心化结果矩阵上按条件方差贪心选锚，逐步做带 0.01 对角正则的协方差更新。用 K 维结果的 exp(−Hamming 比例) 核回归预测整卷分，岭系数 0.01。该对照只利用二值结果。DualViewEval 另用过程张量、可学习选择器与验证集，原论文值单独列示。[历史对照代码](../../../Read2Score/experiments/phase3/history.py)

**统计口径。** 同一轮随机方法对同一测试分组共享题集，以 1,000 轮分别计算 MAE、RMSE、τ-b 和平均秩 ρ，再报均值 ± 样本标准差。固定选题报实测值及按 Agent 配对重采样 1,000 次的 95% 百分位区间。区间条件于已拟合的预测器与这套题，未重新训练模型。相关性遇常向量时记缺失。公开榜单同框架配置相关，七档受控池样本很少，区间是描述性不确定性。所有预算均精确实做 K 个不同题号，模拟复用已有成败标签。[指标实现](../../../Read2Score/experiments/phase3/metrics.py) · [回放与冻结](../../../Read2Score/experiments/phase3/evaluate.py)""")


def public_results():
    add("""## 4　公开 500 题与独立题池

![公开榜单同题数对照](public.png)

左列为冷启动，右列为历史对照和同一条动态曲线。虚线表示随机方法均值，实线表示确定性方法。两列的同一指标使用相同纵轴。[矢量图](public.pdf)

### 4.1　Public500 主表

每个 K 独立选题。MAE、RMSE 单位为百分点，越低越好。τ-b、ρ 越高越好。方括号给确定性方法的 95% 区间，± 后为随机方法的跨轮标准差。""")
    add(table(data,'Public500'))
    add("""**外部参照。** DualViewEval v2 表 2 的 SWE-bench Verified 行如下。其表 7 采用 Agentless、OpenHands、SWE-agent 三个 Harness 交叉 12 个模型，共 36 个配置。按 60%/20%/20% 划分训练、验证、测试 Agent，报告十次划分的均值与标准差。本表用官方异构提交和五折折外整榜排名，输入信息、提交池和计算排名的分母都有差异。下面数字只作量级参照。[论文表 2](https://arxiv.org/pdf/2609.18909#page=9) · [原始配置表 7](https://arxiv.org/pdf/2609.18909#page=21)

| K | DualViewEval MAE / pp | DualViewEval τ | 此处的 Outcome-KRR MAE / pp | 此处的 Outcome-KRR τ-b |
|---:|---:|---:|---:|---:|
| 20 | 3.682 ± 0.865 | 0.845 ± 0.125 | 5.38 | 0.705 |
| 40 | 2.978 ± 0.717 | 0.827 ± 0.263 | 4.03 | 0.774 |
| 60 | 3.019 ± 0.861 | 0.836 ± 0.112 | 3.13 | 0.850 |

**排序与估分会分离。** K=20 时中难度原始均值的 τ-b 达 0.810，MAE 却有 13.95 pp。训练内线性校准将 MAE 降到 5.70 pp。K=60 时 gp-IRT 达到 2.92 pp 和 0.895，静态版为 2.99 pp 和 0.874。仅题面聚类在三档的 MAE 也都低于动态版，动态版三档的 τ-b 都更高。

### 4.2　Rest400 与 Clean150

下表为便于横向阅读保留点值和模拟标准差。全部确定性区间、零空生成子池和各组件结果见[统计附表](tables.md)。Clean150 的 K=60 已占题池 40%，对应 Public500 仅占 12%，两组的绝对误差不能简单横向解释为迁移提升。""")
    for pool,heading in [('Rest400','Rest400 未见题'),('Clean150','Clean150 封存题'),('Strict500','Strict500 覆盖敏感性')]:
        add('#### '+heading)
        add(table(data,pool,interval=False))
    add("""Rest400 的 K=60 动态排序达到 0.892，略高于 gp-IRT 的 0.886，MAE 高出 0.92 pp。Clean150 上动态版在三档都优于均匀随机的 MAE，相对静态版最大变化只有约 0.16 pp。Strict500 的 K=40 动态 MAE 降至 3.04 pp，静态为 4.77 pp。提交池选择会改变相对位置。""")


def ablate():
    add("""## 6　组件消融与论文结论的边界

每个组件消融沿用冻结预算和其余参数。去掉 Domain 同时去掉仓库配额和路由上限。去掉 Interaction 仅删除交互距离。去掉 Read-Difficulty 令 b 恒为零，同时移除难度距离，合规优先规则仍保留。此时 Fisher 信息在题间相同，余下路由来自多样性和固定决胜顺序。三项属于组件级干预，解释时需考虑路由和估计器的交互。

### 6.1　Public500 消融""")
    add(table(data,'Public500',ABLATE,interval=False))
    add("""### 6.2　受控七档消融""")
    add(table(data,'Controlled100',ABLATE,interval=False))
    add("""### 6.3　逐 Agent 配对差异

下表为动态版减相同斜率的全静态版。ΔMAE 负值、Δτ-b 正值有利于动态版。方括号为配对 Bootstrap 的 95% 区间。多预算、多题池比较未作多重校正。[完整差值及相对 Issue-Medoids 的比较](paired.csv)""")
    add(paired())
    add("""**最稳定的是题目排序信号。** 同一份难度图在全部 67 个提交上的 AUC 均高于 0.5。它足以支持跨模型的方向性迁移。口头概率整体偏高，直接移植其绝对值会丢失 Agent 间差异。按题池秩变换和少量真实标签拟合能力分别处理这两个问题。

**选对边界题不等于提高全卷精度。** K=20 时动态版相对静态版的 ΔMAE 为 +1.47 pp，区间下界高于 0。K=40 时 Δτ-b 约 −0.061，区间上界低于 0。Fisher 信息针对假设的一维能力曲线，实际 Agent 可能在不同仓库、实现路径和工具预算下有不同的条件成功率。估计器的错设会改变边界题对整卷的代表性。

**三维组件各自的价值随题池变化。** Public500 去掉 Interaction 后三档 MAE 均下降。去掉难度项在 K=60 的 MAE 为 2.69 pp，优于完整模型的 3.52 pp。同一消融在 Clean150 的 MAE 达 4.53 pp，高于完整模型的 2.57 pp。K=20 时 CAT 直接均值优于曲线估计，K=40 和 60 则相反。确定性代表题的近邻残差缺乏设计无偏性，GREG 在 Public500 的三档 MAE 均高于直接曲线估计。[各题池消融与区间](tables.md)

**可支持的论文命题。** 零实做读题可建立有迁移性的相对难度序。冻结的动态方案在公开 500 题与两块未见题的九个预算组合中，估分 MAE 都低于均匀随机。与题面聚类、静态锚点、历史 IRT 对照后，完整三维路由的优势取决于评价目标和题池。所有消融沿用同一份冻结记录，封存结果只承担验证用途。""")


def controlled():
    add("""## 5　跨 Harness 漂移

### 5.1　工具调用与实做标签

阶段二的两个 Qwen2.5-Coder 档位发生工具协议失配。阶段三在离线 A100 上串行运行两款模型。每次启动重新查询显存和利用率，TP=2、上下文 65,536、输出上限 4,096、OpenHands CLI 默认四工具、150 步、1,800 秒、6 路并行。容器网络关闭，经 Unix Socket 使用本地服务。模型完成后释放显存，再选择下一组空闲卡。

7B 首次只添加 Jinja，三题仍是 0 次工具、0 份补丁。后续保留 Jinja 与 Hermes 自动工具解析，在本地有工具请求上启用 XGrammar，限定一轮生成一个带 XML 标签的 JSON 调用。终端命令、文件编辑、任务跟踪、结束动作及其参数由模型决定，结束通过 finish 工具。这是额外的解码约束，两个修复档位代表该 Harness 配置。各模型通过真实工具、非空补丁门槛后才启动整批。冒烟成功只验证链路，正式通过率由公版 SWE-bench harness 评分。[Jinja 模板](../../../Read2Score/experiments/phase3/qwen_hermes.jinja) · [格式语法](../../../Read2Score/experiments/phase3/hermes.ebnf) · [运行门槛](../../../Read2Score/experiments/phase3/controlled.py)""")
    add("""14B 使用前述格式约束后，首次 3 题共 27 次被识别调用，未生成补丁。新模板明确工作区交付目标、源码编辑与核查要求，第二次冒烟共 23 次调用，2 份非空补丁。两档采用相同的 XML 语法和默认工具，最终提示词存在差异。二者之间的分差混合了模型、提示词和工具执行表现。[14B 模板](../../../Read2Score/experiments/phase3/qwen_hermes_edit.jinja) · [逐运行审计](hermes.csv)

**7B 首轮成绩核验。** 100 题共 21 份非空补丁。官方首次返回 96 个可用标签，另外 4 份 Astropy 补丁含不可直接写入 UTF-8 的字节。自动重试期间留存了独立目录。主分析另行重评这 4 份原始补丁，在独立运行目录适配官方评分器的补丁写入与两处诊断日志解码。写入字节与原始补丁 SHA-256 一致，应用、测试与判分逻辑沿用官方实现。4 题均在官方 completed_ids 和 unresolved_ids 中。附加的内存告警均只匹配到删除的源码注释，实际补丁每份删除 1,263–1,309 个文件，测试报错找不到 astropy 模块。按官方未解决计 0，结果与自动重试得到的 100 个标签全部一致。最终通过 1 题，唯一成功项为 django__django-11066。即使完全排除这 4 题，分数也只有 1/96。[原始重评](../../../Read2Score/outputs/p3-q25c7-hermes-baseline100-original/evaluation) · [补丁哈希](../../../Read2Score/outputs/p3-q25c7-hermes-baseline100-verified/summary.json) · [核验脚本](../../../Read2Score/experiments/phase3/regrade.py)

下表按运行目录逐项统计，重试和冒烟各自列出。原生工具调用计 API 返回的函数条目，OpenHands 实际执行次数以运行时动作为准。""")
    add(md(['新运行','题数','模型请求','原生工具调用','触发工具题数','非空补丁','非 200'],[
        [r[k] for k in ['run','tasks','requests','tools','tool_tasks','patches','bad_http']] for r in audit['hermes']]))
    y={r['agent']:r for r in data['transfer'] if r['pool']=='Controlled100'}
    sources=audit['controlled_sources']
    add(md(['Agent','通过 / 100','有动作题数','非空补丁','迁移 AUC(−b)','迁移 AUC(p)','仅合规 AUC(−b)'],
           [[r['agent'],r['passed'],r['tasks_with_actions'] or '—',r['patches'],
             *[fmt(y[r['agent']][k],3) for k in ('auc_b','auc_p','auc_valid')]] for r in sources]))
    add("""早期 H150 基线缺少逐题动作计数。7B 和 14B 分别有 94 与 99 题保留运行时动作计数，其余终止题的动作数未知。所有受控档位共享同一份 first100 读题图。原五档最低 0.766、最高 0.822，复现了约 0.77–0.82 的跨档迁移信号。7B 只解出一道题，该题在整个难度序的位置几乎决定全部 AUC。两个新档都能执行工具，但频繁停滞限制了从源代码难度推断执行成败的能力。[受控数据来源](controlled_sources.csv) · [冒烟和正式日志汇总](hermes.csv)

14B 首轮 95 题停滞、2 题完成、1 题超时，另 2 题缺标签。django__django-10097 因本地请求超时在首次补跑得到空补丁。django__django-11555 因检出目录或 Git 元数据缺失，至第四次补跑得到空补丁。两题官方均判失败。若把首次缺失直接记 0，14B 仍为 7/100，七档排名一致。7B 首轮有 76 题停滞、18 题完成、6 题超时。上述任务状态与补丁通过率分开统计。[14B 配对记录](../../../Read2Score/outputs/p3-q25c14-hermes-baseline100-paired/results.jsonl) · [受控池合并与字节校验](../../../Read2Score/experiments/phase3/assemble.py)""")
    add(f"""### 5.2　历史训练池与匹配限制

在 182 个官方目录的说明和元数据中无法确认一组统一限制为 150 步的公开训练 Agent。公开 OpenHands 的 GPT-5 示例写明 100 次迭代，Claude Opus 4.5 示例写明 500 次。逐题结果不含可用于还原 150 步截断分数的轨迹。该精确训练条件目前缺数据支持。[GPT-5 提交](https://github.com/SWE-bench/experiments/blob/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/20250807_openhands_gpt5/README.md) · [Claude 提交](https://github.com/SWE-bench/experiments/blob/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/20251127_openhands_claude-opus-4-5/README.md)

实际使用**公开混合预算迁移代理**。从 67 个提交中排除说明字段可识别的 Qwen、DeepSeek 家族，余 {len(data['drift_training'])} 个提交仅取前 100 列训练热启动模型，整批留出 7 个受控配置。训练和测试题号完全相同，测试 Agent 的全卷分与非入选标签均不用于拟合。未知底模和未知步数限制了对单一漂移机制的归因。中间难度池共有 27 题，K=30 时按冻结规则在区间外补 3 题。去掉 H150 后的六档单列。[历史训练清单](study.json) · [提交元数据](submissions.csv)""")
    add("""![七档受控对决](controlled.png)

[受控矢量图](controlled.pdf)""")
    add(table(data,'Controlled100'))
    add('### 5.3　去掉 H150 的六个变体')
    add(table(data,'Drift6',interval=False))
    add('### 5.4　每个 Agent 的有符号偏差')
    add('按真实通过率从高到低排列。偏差为估计减真实，单位为 pp。随机方法展示跨轮平均有符号偏差。完整预算、逐题数、绝对误差和标准差见[逐提交结果](predictions.csv)。')
    columns=['Uniform','Read-Static','Read-MoE-CAT','Mid-linear','p-IRT','gp-IRT','Outcome-KRR']
    records=[]
    for k in (10,15,20,30):
        for agent in sorted(y,key=lambda a:-y[a]['score']):
            sub={r['method']:r for r in data['predictions'] if r['pool']=='Controlled100'
                 and r['k']==k and r['agent']==agent}
            records.append([k,agent,f"{100*y[agent]['score']:.0f}%",*[f"{sub[m]['bias_pp']:+.1f}" for m in columns]])
    add(md(['K','Agent','真实',*columns],records))
    add("""**低预算下的漂移。** K=10 和 15 时，动态版 MAE 为 6.13 和 4.62 pp，低于 gp-IRT 的 12.07 和 7.89 pp，也低于 Outcome-KRR 的 10.10 和 5.64 pp。移除 H150 后，动态版 K=15 的 MAE 为 3.45 pp，gp-IRT 为 8.11 pp。K=30 时七档上动态版的 5.71 pp 已高于均匀随机的 4.72 pp 和 Outcome-KRR 的 4.29 pp。

**估分与排名的取舍。** 七档 K=20 时，Mid 线性校准分别高估 7B 和 14B 约 27.3 和 21.3 pp。动态版对两档的偏差分别为 +1.60 和 −2.08 pp，同时低估 H150 达 11.18 pp。它把 NoThink 和 H25 的位置颠倒，τ-b 为 0.905。gp-IRT 和 p-IRT 在该预算下的 τ-b 均为 1。均匀随机的平均 τ-b 在四档预算均高于动态版。七档中两个低分端点拉大了能力跨度，不能将较高的整榜相关性直接外推到相邻 Harness 的精细排序。""")


def reproducibility():
    add("""## 7　复核入口

1. [画像提取](../../../Read2Score/experiments/phase3/profiles.py) 选择每题第一次有可计分记录的自评。原始模型异常补跑留在独立目录。每个特征行带来源目录，五列公开输入与完整画像可按 instance_id 对齐。
2. [矩阵筛选](../../../Read2Score/experiments/phase3/pools.py) 使用[固定提交](../../../Read2Score/external/swebench-experiments/commit)下的结果文件和[下载脚本](../../../Read2Score/experiments/phase3/download.py)。公开测试、开发和受控 CSV 的第一列均为提交或配置，之后是按原题序排列的 0/1 标签。
3. [冻结与回放](../../../Read2Score/experiments/phase3/evaluate.py) 依次运行 freeze、public、controlled。公开评测结果以[冻结快照](../../../Read2Score/data/phase3/public_evaluation.json)传递给汇总步骤。复核现有结果直接使用 [study.json](study.json)、[操作审计](audit.json) 和 [tables.md](tables.md)。
4. [主图脚本](../../../Read2Score/experiments/phase3/plots.py)、[报表脚本](../../../Read2Score/experiments/phase3/report.py) 和[附表脚本](../../../Read2Score/experiments/phase3/tables.py)消费汇总。随机种子 20261211。逐预算抽样、权重和模型细节均保留在实现和冻结记录中。""")


if __name__ == '__main__':
    intro()
    design()
    public_results()
    controlled()
    ablate()
    reproducibility()
    (REPORT/'report.md').write_text('\n\n'.join(parts)+'\n')
