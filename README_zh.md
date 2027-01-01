<h1 align="center">Read2Score</h1>
<p align="center"><strong>Read2Score: Zero-History Efficient Evaluation for Interactive Agents</strong></p>

<p align="center">
  <a href="#引用"><img alt="arXiv 即将发布" src="https://img.shields.io/badge/arXiv-Coming_Soon-b31b1b?style=flat-square"></a>
  <a href="#引用"><img alt="Hugging Face 即将发布" src="https://img.shields.io/badge/Hugging_Face-Coming_Soon-ffca28?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/License-MIT-00796b?style=flat-square"></a>
  <a href="https://github.com/KununK/Read2Score"><img alt="GitHub 代码" src="https://img.shields.io/badge/GitHub-Code-24292f?style=flat-square"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong></p>
<p align="center">
  <a href="#概览">概览</a> · <a href="#实验结果">实验结果</a> ·
  <a href="#榜单还原">榜单还原</a> · <a href="#快速开始">快速开始</a> ·
  <a href="#integration">自定义接入</a> · <a href="#论文复现">论文复现</a> ·
  <a href="#引用">引用</a>
</p>

## 概览

Read2Score 根据 **K 道题的实测结果**，估计交互式 Agent 在整套基准上的通过率。每套基准只需建立一次难度画像，后续评测可直接复用。新基准无需历史评测数据。

<img src="docs/assets/fig03_framework.png" width="100%" alt="先读取公开任务信息建立难度画像，再抽题实测并估计整卷得分。">

1. **建立难度画像。** 模型读取公开题面和初始环境信息，按难度给题目排序。调度器衡量题目之间的相似性时，对难度和领域结构赋予相同权重。
2. **评测 Agent。** 每道入选题目都在独立环境中运行，由官方评测器判分。Read2Score 用实测结果拟合 Rasch 模型，再对整套基准中各题的预测通过概率取平均。

| 模式 | 如何执行 | 适合的场景 |
|---|---|---|
| **Read2Score-Static**（默认） | 每个 Agent 都测相同的 K 道题，可一次并行执行 | 需要统一题目，或可测题数较少 |
| **Read2Score-Adaptive** | 先完成 ⌈0.75K⌉ 道公共题，再按各自的表现选取余下题目 | 从大题库中抽取少量题目，或比较步数上限、执行框架不同的 Agent |

在 6 个基准的 23 个预算设置中，Static 和 Adaptive 的平均绝对误差（MAE）分别为 **6.61 和 6.63 个百分点**，均匀随机抽样为 8.48 个百分点。加入 SWE-bench 留出题集的 3 个预算设置和步数预算偏移测试的 4 个设置后，两个模式在全部 30 个设置中的平均误差分别为 **6.42 和 6.10 个百分点**。

## 实验结果

<p align="center"><img src="docs/assets/fig01_teaser.png" width="60%" alt="GAIA 在 K = 33 时的估分误差、耗时与费用"></p>

### 六基准结果 · 表 1

各单元格依次列出 MAE（百分点，越低越好）和排名相关系数 Kendall τ-b（越高越好）。**粗体数字**标出零历史方法中的最优值，*斜体方法*使用历史评测结果。

| 基准与预算 | 方法 | 历史运行次数 | 低预算 | 中预算 | 高预算 |
|---|---|---|---|---|---|
| SWE-bench Verified<br>K = 20, 40, 60 | *gp-IRT* | 27,000 | 5.05 / 0.770 | 3.59 / 0.853 | 2.92 / 0.895 |
|  | *EssenceBench* | 27,000 | 4.04 / 0.772 | 3.20 / 0.851 | 2.09 / 0.897 |
|  | Uniform Random | 0 | 7.93 / 0.780 | 5.50 / 0.837 | 4.35 / 0.867 |
|  | Text-Medoids | 0 | 5.56 / 0.746 | 3.99 / 0.789 | **3.24** / 0.806 |
|  | **Read2Score-Static** | 0 | **4.33** / **0.860** | 4.27 / **0.863** | 3.41 / **0.890** |
|  | **Read2Score-Adaptive** | 0 | 7.42 / 0.823 | **3.63** / 0.860 | 3.30 / 0.864 |
| Terminal-Bench 2.0<br>K = 4, 9, 18 | *gp-IRT* | 4,450 | 10.49 / 0.498 | 6.86 / 0.661 | 5.25 / 0.757 |
|  | *EssenceBench* | 4,450 | 9.54 / 0.476 | 7.92 / 0.561 | 4.84 / 0.746 |
|  | Uniform Random | 0 | 17.45 / 0.568 | 11.21 / 0.679 | 7.57 / **0.772** |
|  | Text-Medoids | 0 | 22.13 / **0.695** | 13.79 / 0.685 | 12.85 / 0.744 |
|  | **Read2Score-Static** | 0 | **10.05** / 0.503 | 10.68 / 0.717 | **5.20** / 0.769 |
|  | **Read2Score-Adaptive** | 0 | 10.69 / 0.499 | **5.59** / **0.762** | 6.33 / 0.767 |
| BFCL V4 Multi-Turn<br>K = 10, 40, 80 | *gp-IRT* | 69,600 | 9.36 / 0.677 | 4.90 / 0.868 | 2.81 / 0.908 |
|  | *EssenceBench* | 69,600 | 7.06 / 0.732 | 3.34 / 0.877 | 2.25 / 0.927 |
|  | Uniform Random | 0 | 8.46 / 0.760 | 4.12 / **0.874** | 2.86 / 0.913 |
|  | Text-Medoids | 0 | 9.01 / 0.696 | 6.14 / 0.835 | 6.03 / 0.861 |
|  | **Read2Score-Static** | 0 | 8.87 / 0.741 | **3.92** / 0.862 | **2.60** / **0.917** |
|  | **Read2Score-Adaptive** | 0 | **6.38** / **0.786** | 4.21 / 0.858 | 3.30 / 0.898 |
| GAIA Validation<br>K = 8, 20, 33 | *gp-IRT* | 4,620 | 6.90 / 0.597 | 5.93 / 0.689 | 5.00 / 0.729 |
|  | *EssenceBench* | 4,620 | 7.58 / 0.592 | 5.16 / 0.724 | 3.70 / 0.851 |
|  | Uniform Random | 0 | 13.22 / 0.609 | 7.80 / 0.730 | 5.80 / 0.791 |
|  | Text-Medoids | 0 | 17.92 / 0.488 | 8.48 / 0.657 | 7.50 / 0.719 |
|  | **Read2Score-Static** | 0 | 8.73 / 0.525 | **5.68** / **0.737** | 5.60 / 0.773 |
|  | **Read2Score-Adaptive** | 0 | **8.17** / **0.665** | 7.90 / 0.609 | **4.57** / **0.824** |
| τ-bench Airline<br>K = 5, 10, 20 | *gp-IRT* | 1,100 | 10.08 / 0.570 | 11.09 / 0.465 | 6.03 / 0.658 |
|  | *EssenceBench* | 1,100 | 9.43 / 0.340 | 8.40 / 0.530 | 5.45 / 0.672 |
|  | Uniform Random | 0 | 16.07 / 0.488 | 10.57 / 0.618 | 6.40 / 0.756 |
|  | Text-Medoids | 0 | 15.70 / 0.557 | 11.78 / 0.556 | 8.15 / 0.644 |
|  | **Read2Score-Static** | 0 | **12.94** / 0.628 | **8.31** / **0.667** | **4.83** / **0.798** |
|  | **Read2Score-Adaptive** | 0 | 13.87 / **0.666** | 9.43 / 0.621 | 6.85 / 0.725 |
| CORE-Bench Hard<br>K = 5, 9, 14 | *gp-IRT* | 2,070 | 8.84 / 0.536 | 7.59 / 0.618 | 5.97 / 0.721 |
|  | *EssenceBench* | 2,070 | 8.66 / 0.560 | 6.45 / 0.681 | 4.23 / 0.782 |
|  | Uniform Random | 0 | 14.23 / 0.579 | 9.74 / **0.678** | 7.37 / 0.752 |
|  | Text-Medoids | 0 | 20.23 / 0.464 | 8.89 / 0.629 | **5.22** / 0.753 |
|  | **Read2Score-Static** | 0 | 10.11 / 0.574 | **6.42** / 0.677 | 6.88 / **0.788** |
|  | **Read2Score-Adaptive** | 0 | **9.48** / **0.605** | 7.09 / 0.649 | 7.12 / 0.722 |

### 步数预算偏移与轨迹基线 · 表 2

步数预算偏移测试使用 SWE-bench Verified 的前 100 道题（SWE-100），比较模型和步数上限的 7 种组合。热启动方法使用另外 62 个系统的历史成绩。轨迹基线在独立的 70 个系统上做五折交叉验证，两种 PTA-IRT 每折各使用 28,000 条历史轨迹。

| 基准与预算 | 方法 | 历史运行次数 | 低预算 | 中预算 | 高预算 |
|---|---|---|---|---|---|
| Step-Budget Shift<br>K = 10, 15, 20 | *gp-IRT* | 6,200 | 11.50 / 0.905 | 9.97 / 0.905 | 8.59 / 1.000 |
|  | *EssenceBench* | 6,200 | 13.39 / 0.524 | 12.26 / 0.619 | 12.40 / 0.619 |
|  | Uniform Random | 0 | 9.07 / 0.884 | 7.00 / 0.919 | 5.91 / 0.936 |
|  | Text-Medoids | 0 | 11.14 / 0.781 | 11.86 / 0.781 | 10.43 / 0.683 |
|  | **Read2Score-Static** | 0 | 5.05 / 0.951 | 7.61 / 0.951 | 10.38 / **1.000** |
|  | **Read2Score-Adaptive** | 0 | **4.90** / **0.976** | **5.43** / **0.976** | **4.47** / 0.976 |
| Trajectory cohort<br>K = 20, 40, 60 | *gp-IRT* | 28,000 | 5.03 / 0.739 | 3.03 / 0.857 | 3.17 / 0.838 |
|  | *PTA-IRT* | 28,000 | 7.12 / 0.772 | 5.46 / 0.838 | 4.83 / 0.871 |
|  | *PTA-IRT (full readout)* | 28,000 | 4.05 / 0.774 | 2.59 / 0.851 | 2.21 / 0.875 |
|  | Uniform Random | 0 | 8.26 / 0.774 | 5.74 / 0.836 | 4.54 / 0.867 |
|  | Text-Medoids | 0 | 5.39 / 0.761 | 4.21 / 0.799 | 3.80 / 0.817 |
|  | **Read2Score-Static** | 0 | **4.76** / **0.846** | 4.76 / **0.872** | **3.33** / **0.904** |
|  | **Read2Score-Adaptive** | 0 | 7.75 / 0.785 | **4.10** / 0.844 | 3.41 / 0.860 |

### 耗时与费用审计

按 8 路并发回放执行日志，跑完 SWE-100 全部题目需 53.5 分钟。**K = 10** 时，Static 用时 **8.9 分钟（6.0×）**，Adaptive 用时 **12.7 分钟（4.2×）**。计入建立难度画像的 13.9 分钟后，两个模式评测首个 Agent 分别节省 **57.4%** 和 **50.4%** 的时间。

在全部 24 个设置中，Static 评测首个 Agent 的耗时减少了 **33.9%–82.3%**，Adaptive 减少了 **19.0%–78.7%**。在有 HAL 账单记录的 3 个基准上，评测首个 Agent 的 API 费用降低了 **57.0%–96.0%**。

<img src="docs/assets/fig04_runtime_lifecycle.png" width="100%" alt="8 并发耗时、API 账单与盈亏平衡点">

## 榜单还原

排名按完整榜单计算，† 表示并列。Δ 为估分减实测分，单位为百分点。箭头表示全量评测 → 抽样评测，横线表示记录不完整。耗时按 8 路并发回放，BFCL 取 128 种入队顺序的平均值，GAIA 使用固定顺序。

### BFCL V4 官方前 10 名

Read2Score-Static 从 800 题中选取 80 题，精确还原前 6 名。全榜 109 个配置的 MAE 为 2.60 个百分点，τ-b 为 0.917。

| 真实排名 | 预测排名 | 系统 | 实测 | 估分 | Δ (pp) | 百万 Token | 8 并发（分钟） |
|---|---|---|---|---|---|---|---|
| 1 | **1** | `Salesforce_Llama-xLAM-2-70b-fc-r` | 77.38% | 81.17% | +3.80 | 69.71 → 6.27 (−91.0%) | 225.9 → 23.2 (9.7×) |
| 2 | **2** | `Salesforce_Llama-xLAM-2-8b-fc-r` | 70.00% | 75.07% | +5.07 | 71.19 → 6.24 (−91.2%) | 374.6 → 39.6 (9.5×) |
| 3 | **3** | `Salesforce_xLAM-2-32b-fc-r` | 69.50% | 71.42% | +1.92 | — | — |
| 4 | **4** | `claude-opus-4-5-20251101-FC` | 68.38% | 65.36% | -3.01 | 1.44 → 0.13 (−91.0%) | 80.7 → 8.4 (9.6×) |
| 5 | **5** | `glm-4.6-FC` | 68.00% | 64.15% | -3.85 | — | — |
| 6 | **6** | `gemini-3-pro-preview-FC` | 63.12% | 62.95% | -0.18 | — | — |
| 7 | 11† | `BitAgent_BitAgent-Bounty-8B` | 62.38% | 56.91% | -5.47 | — | — |
| 8 | 7 | `o3-2025-04-16` | 62.25% | 61.74% | -0.51 | 85.66 → 7.97 (−90.7%) | 117.9 → 12.6 (9.4×) |
| 9 | 8† | `claude-sonnet-4-5-20250929-FC` | 61.38% | 59.32% | -2.05 | 1.31 → 0.11 (−91.6%) | 82.1 → 8.1 (10.1×) |
| 10 | 11† | `gemini-3-pro-preview` | 60.75% | 56.91% | -3.84 | — | — |

### GAIA Validation

Read2Score-Static 从 165 题中选取 20 题。全榜 35 个系统的 MAE 为 5.68 个百分点，τ-b 为 0.737。下表列出全部 11 个计费与计时完整的系统。

| 真实排名 | 预测排名 | 系统 | 实测 | 估分 | Δ (pp) | USD | 8 并发（分钟） |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `HAL Generalist / claude-sonnet-4.5 (high)` | 70.91% | 73.62% | +2.72 | \$179.61 → \$14.12 (−92.1%) | 78.5 → 7.0 (11.2×) |
| 3 | 7† | `HAL Generalist / claude-opus-4.1 (high)` | 68.48% | 54.81% | -13.68 | \$562.14 → \$62.54 (−88.9%) | 438.6 → 12.4 (35.4×) |
| 5† | 4† | `HAL Generalist / claude-3.7-sonnet (high)` | 64.24% | 59.52% | -4.72 | \$122.39 → \$18.54 (−84.9%) | 68.9 → 17.2 (4.0×) |
| 5† | 7† | `HAL Generalist / claude-opus-4.1` | 64.24% | 54.81% | -9.44 | \$641.73 → \$79.75 (−87.6%) | 103.3 → 18.4 (5.6×) |
| 9 | 4† | `HF Open Deep Research / claude-opus-4` | 57.58% | 59.52% | +1.95 | \$1,686.07 → \$176.68 (−89.5%) | 153.5 → 31.6 (4.9×) |
| 10† | 7† | `HAL Generalist / claude-3.7-sonnet` | 56.36% | 54.81% | -1.56 | \$130.52 → \$19.20 (−85.3%) | 52.3 → 13.5 (3.9×) |
| 20 | 14† | `HF Open Deep Research / claude-3.7-sonnet (high)` | 35.76% | 45.40% | +9.64 | \$113.65 → \$13.53 (−88.1%) | 132.3 → 21.0 (6.3×) |
| 24† | 34† | `HF Open Deep Research / claude-sonnet-4.5` | 30.91% | 17.73% | -13.18 | \$449.12 → \$67.00 (−85.1%) | 208.8 → 56.5 (3.7×) |
| 24† | 31† | `HF Open Deep Research / claude-sonnet-4.5 (high)` | 30.91% | 22.26% | -8.64 | \$532.13 → \$41.98 (−92.1%) | 310.8 → 31.3 (9.9×) |
| 28† | 24† | `HF Open Deep Research / claude-opus-4.1` | 28.48% | 26.83% | -1.65 | \$1,306.85 → \$117.60 (−91.0%) | 197.1 → 20.8 (9.5×) |
| 31 | 24† | `HF Open Deep Research / claude-opus-4.1 (high)` | 25.45% | 26.83% | +1.38 | \$1,473.64 → \$169.96 (−88.5%) | 220.4 → 59.0 (3.7×) |

这 11 个系统的 API 总费用由 **\$7,197.85 降至 \$780.90（−89.2%）**，累计耗时由 **32.7 小时降至 4.8 小时（加速 6.8 倍）**。建立难度画像另需 \$0.24 和 5.4 分钟，只需一次。

<details>
<summary>SWE-bench Verified · 67 个系统</summary>

K = 20 时，Static 和 Adaptive 的 MAE（百分点）/ τ-b 分别为 **4.33 / 0.860** 和 **7.42 / 0.823**。[查看 67 个系统的全部预算结果](docs/leaderboards.md#swe)。

</details>

<details>
<summary>Terminal-Bench 2.0 · 62 个系统</summary>

K = 9 时，Static 和 Adaptive 的 MAE（百分点）/ τ-b 分别为 **10.68 / 0.717** 和 **5.59 / 0.762**。[查看 62 个系统的全部预算结果](docs/leaderboards.md#terminal)。

</details>

<details>
<summary>CORE-Bench Hard · 57 个系统</summary>

K = 9 时，Static 和 Adaptive 的 MAE（百分点）/ τ-b 分别为 **6.42 / 0.677** 和 **7.09 / 0.649**。[查看 57 个系统的全部预算结果](docs/leaderboards.md#core)。

</details>

<details>
<summary>τ-bench Airline · 27 个系统</summary>

K = 10 时，Static 和 Adaptive 的 MAE（百分点）/ τ-b 分别为 **8.31 / 0.667** 和 **9.43 / 0.621**。[查看 27 个系统的全部预算结果](docs/leaderboards.md#airline)。

</details>

[完整榜单与计量说明](docs/leaderboards.md)

## 快速开始

在仓库根目录使用 Python 3.10 或更高版本运行以下命令。示例使用模拟成绩，可在 CPU 上离线运行。

```bash
python -m pip install .
read2score list-profiles
python examples/03_offline_quickstart_demo.py
```

### 在已有基准上评测 Agent

第二条命令回放一个 GAIA 系统的历史成绩。评测自己的 Agent 时，将这一步换成自己的执行程序。运行 `select` 返回的题目，用题号作键、官方评测器判定的 0 或 1 作值，将 JSON 对象写入 `gaia-results.json`。

```bash
read2score select --profile gaia_validation -k 20
python examples/01_evaluate_agent_on_benchmark.py --mode static --results gaia-results.json
read2score score --profile gaia_validation -k 20 --results gaia-results.json
```

使用自适应模式时，给 `select` 和 `score` 都加上 `--mode adaptive`。先向 `score` 提交第一批成绩，获取剩余题号。测完后合并两批成绩，再次调用 `score`。估计通过率及其近似 95% 区间均基于固定的难度画像，取值范围为 0 到 1。

<a id="integration"></a>

## 接入新 Agent 或基准

### 接入一个新 Agent

下面的示例用自适应模式回放同一个 GAIA 系统。接入自己的 Agent 时，将 `recorded.__getitem__` 替换为一个函数，按题号运行 Agent，返回官方评测器判定的 0 或 1。

```python
import csv
from read2score import Read2ScoreEvaluator, from_builtin

profile = from_builtin("gaia_validation")
with open("reproduction/data/gaia_validation.csv", encoding="utf-8") as f:
    recorded = dict(zip(profile.task_ids, map(int, next(csv.reader(f))), strict=True))

evaluator = Read2ScoreEvaluator(profile, k=20, mode="adaptive")
result = evaluator.evaluate(recorded.__getitem__)
print(f"Estimated pass rate {result.score:.1%}", result.interval)
```

### 接入一套新基准

参照 [JSONL 示例](examples/data/sample_new_benchmark.jsonl)，每行写入一道题的公开快照。用 `--mock` 离线检查输入格式和选题流程。

```bash
python examples/02_add_new_benchmark.py --mock
read2score profile --mock --input examples/data/sample_new_benchmark.jsonl --output demo.json
read2score select --profile demo.json -k 4 --mode adaptive
```

使用模型建立难度画像时，先设置环境变量 `READ2SCORE_BASE_URL`、`READ2SCORE_MODEL` 和 `READ2SCORE_API_KEY`。下一条命令会将公开快照发送到该服务，可能产生费用。

```bash
read2score profile --input examples/data/sample_new_benchmark.jsonl --output support.json
```

[适配器文档](docs/custom_adapters.md) 介绍模型服务参数、支持的 JSONL 字段、并发执行方式，以及用于 SWE-bench 的可选 OpenHands 运行器。

## 论文复现

| 论文位置 | 入口 | 内容 |
|---|---|---|
| §2 · 图 2、7，表 5 | [预执行自评的局限](reproduction/01_pre_execution_limits/run.py) | 自评偏差、等费用 PPI 和 PPI++、人类难度标注 |
| §4.1–4.3 · 表 1、2、6–10 | [六基准评测](reproduction/02_six_benchmarks/run.py) | 估分与排名、步数预算偏移、轨迹基线 |
| §4.4 · 图 1、4，表 11–13 | [耗时与成本审计](reproduction/03_runtime_cost_audit/run.py) | 8 路并发回放与盈亏平衡 |
| §5 · 图 5，表 3、14–17 | [消融](reproduction/04_ablations/run.py) | 阅卷模型、框架、信息可见性、选题与估分、超参敏感性 |

[复现指南](docs/reproduction.md) · [数据与计算范围](reproduction/README.md) · [MIT 许可证](LICENSE)

## 引用

```bibtex
@misc{read2score,
  author = {{Read2Score Authors}},
  title  = {{Read2Score: Zero-History Efficient Evaluation for Interactive Agents}},
  url    = {https://github.com/KununK/Read2Score}
}
```
