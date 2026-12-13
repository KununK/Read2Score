# Read2Score

Read2Score 研究能否先用模型只读题面和初始仓库，再用少量真实执行估计一个 Agent 的整卷通过率和排名。在 SWE-bench Verified 上，`baseline.py` 让 Agent 独立解题，把补丁送官方评分；`assessment.py` 在另一会话预测通过概率。官方测试补丁、Baseline 轨迹和标签只用于事后评分与配对。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| `prepare_data.py`、`prepare_heldout.py` | 校验固定版本的官方 Parquet，准备前 100 题及独立题单 |
| `baseline.py`、`assessment.py`、`src/` | Docker 任务、OpenHands 默认 CLI 工具、宿主机模型中继、提示词和官方评分 |
| `run_budget.py`、`analyze_budget.py` | 阶段一的 1 / 5 / 10 次调用 × 二分类 / 概率六组对照，含随机实做和锚点校准基线 |
| `experiments/phase2/`、`experiments/math500_control/` | 跨 Harness、跨模型的 SWE 实验与独立 MATH-500 静态对照 |
| `experiments/phase3/` | Verified 500 题画像、公开与受控 Agent 矩阵、Read-MoE-CAT 和冷热启动基线 |
| `experiments/phase4/`、`experiments/phase4_5/` | 双视图定型、开源阅卷人、BFCL / Terminal-Bench 接入，以及思考开关与环境可见性消融 |
| `experiments/phase5/` | 多模型阅卷、截断补齐、全预算评测与费用审计 |
| `experiments/phase5_1/` | OpenHands、Minimal-Bash、Tree-File-2Call 三种阅卷协议的配对比较和同框架偏置检验 |
| `external/swebench-experiments/` | 官方榜单的固定提交号、Verified 目录索引及逐文件 SHA-256 下载清单 |

本地题单和矩阵在 `data/`，每次运行的配置、逐题回执与汇总在 `outputs/`，历史报告在同级的 `../report/Read2Score/`。复现实验使用独立工作副本；部分阶段脚本有固定的报告与输出路径。

## 从三题开始

在仓库根目录运行。SWE 主运行器需要 Python 3.12、可用的 Docker、对应任务镜像和可挂入容器的独立 Python 3.12 运行时。`--python-runtime` 可指定该运行时目录。将官方 DeepSeek 凭据放在本地权限为 600 的 `.env` 中，变量名为 `DEEPSEEK_API_KEY`。

```bash
uv sync --frozen --python 3.12
set -a
. ./.env
set +a
.venv/bin/python -B prepare_data.py
.venv/bin/python -B baseline.py --limit 3 --output outputs/repro-baseline3
.venv/bin/python -B assessment.py --limit 3 --max-calls 5 --output-format prob \
  --baseline outputs/repro-baseline3 --output outputs/repro-b2-3
```

离线准备题单可用 `prepare_data.py --source /path/to/test.parquet`，脚本会校验 SHA-256。五次调用的 B2 协议预留最后一次作答；`--max-calls 1` 仅给题面。通过 `--output-format binary` 切换至二分类，通过 `--no-thinking` 关闭思考。查看 `run.json` 核对实际模型、预算与提示词，查看 `results.jsonl` 和 `summary.json` 核对覆盖率及配对误差。

## 阶段复现入口

在新的实验工作副本中，以下两条命令依次生成前 100 题官方标签，运行阶段一四组冒烟及六组全量对照。阶段二的模型矩阵与数学环境见 [阶段二说明](experiments/phase2/README.md)，跨 Benchmark 数据装配见 [阶段四说明](experiments/phase4/README.md)。

```bash
.venv/bin/python -B baseline.py --output outputs/baseline100
.venv/bin/python -B run_budget.py
```

阶段 5.1 复用阶段三至五冻结的题序、67 个公开提交的标签、封存的 Clean150 清单和历史 DS-ON 回执。先在独立工作副本中准备这些输入及对应历史报告表。统计解释器使用 `experiments/math500_control/requirements.txt` 中的科学计算依赖，并需要 PyArrow。以下命令先建保护清单，每个新 Harness 通过三题门槛后才启动正式读题。

```bash
.venv/bin/python -B experiments/phase5_1/integrity.py before
for reader in minibash treefile2call; do
  .venv/bin/python -B experiments/phase5_1/readers.py "$reader" smoke &&
    .venv/bin/python -B experiments/phase5_1/readers.py "$reader" formal || break
done
```

两组正式回执齐备后，用统计解释器依次运行 `experiments/phase5_1/analysis51.py` 与 `figures.py`，再用主解释器依次运行同目录的 `report51.py`、`integrity.py after` 和 `verify.py`。这些步骤生成同题同提交的统计表、PNG/PDF 主图、中文报告和历史文件校验结果。
