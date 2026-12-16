# Read2Score

**用 K 道实测题估计新 Agent 的整卷通过率。** 基准发布当天，阅卷模型只读公开题面和初始环境，生成可复用的难度图。建图无需历史 Agent 成绩。选题时领域距离和难度距离各占 50%，估分只读取已选题的官方判分。

| 模式 | 怎么选 K 题 | 适用场景 |
| --- | --- | --- |
| **Read2Score-Static**（默认） | 按领域配额一次选满 K 题，单波并行，无波间等待 | 发布固定迷你卷、多卡高并发评测 |
| **Read2Score-MoE-CAT (75/25)** | 先跑 ⌈0.75K⌉ 道公共题，再按初估能力选择剩余边界题 | 极低预算、解题步数或 Agent 框架发生变化 |

## 评测一个新 Agent

以 τ-bench Airline 为例，使用 Python 3.12 和[统计依赖](experiments/math500_control/requirements.txt)。在仓库根目录准备环境后，使用下列三步。

```bash
python -m pip install -r experiments/math500_control/requirements.txt pyarrow
```

将 `my_agent.run_and_grade` 换成你的评测适配器，输入一批题号，按原序返回官方判定的 0 或 1。将示例保存为本地 `score.py`。

```python
# 1. 加载无标签画像，固定题序和预算
import numpy as np
from scipy.special import expit
from panels import A, js, new_space
from methods import ability
from my_agent import run_and_grade

pool, K, adaptive = "TAU-Airline50", 10, False
ids = [t["id"] for t in js(A / f"{pool}.json")]
space = new_space(pool, pool, ids)

# 2. 执行所选题。改为 adaptive=True 即开启第二波
def grade(ix):
    y = np.asarray(run_and_grade([ids[i] for i in ix]))
    assert y.shape == (len(ix),) and np.isin(y, [0, 1]).all()
    return y

selected = space.core(int(np.ceil(.75 * K)) if adaptive else K)
y = grade(selected)
if len(selected) < K:
    theta = ability(y[None, :], .5 * space.b[selected])[0, 0]
    selected = space.route(selected, theta, K, .5, .5)
    y = np.r_[y, grade(selected[len(y):])]

# 3. 用 Rasch 1PL 拟合能力，输出整卷通过率和近似 95% 区间
theta = ability(y[None, :], .5 * space.b[selected])[0, 0]
p = expit(theta - .5 * space.b)
se = (.25 + (p[selected] * (1 - p[selected])).sum()) ** -.5
limits = expit(theta + np.array([[-1.96], [1.96]]) * se - .5 * space.b).mean(axis=1)
print(f"{p.mean():.1%}  [{limits[0]:.1%}, {limits[1]:.1%}]")
```

运行 `PYTHONPATH=experiments/phase6 python -B score.py`。95% 区间用固定题图下的 MAP 曲率近似，不包含建图误差。跨系统对比的置信区间另用配对 Bootstrap。

> 使用归档版 `panels` 前还需准备 `data/phase4/item-order.json` 和 `../report/Read2Score/12_12_phase4/flagships.csv`。导入旧实验模块会读取这两个索引，选题和估分只用当前题图及 K 个判分。

## 接入新 Benchmark · Day 0

以航空客服为例，先把官方题库放到 `external/tau-bench/`。新领域按 [tasks.py](experiments/phase6/tasks.py) 登记字段白名单、题数与解析器，三层 Domain 依次用主类别、工具或业务标签、文本规模与结构。答案、隐藏测试和历史轨迹不得进入探针。

```bash
# 1. 从规则、工具 Schema 和顾客诉求生成只读输入与字段校验表
mkdir -p data/phase6/profile outputs/p6-sources
python -B experiments/phase6/tasks.py airline

# 2. 一次性读题，先过三题冒烟再读全卷。该命令会调用付费 API，Airline 同时生成 L1 对照
python -B experiments/phase6/reader.py TAU-Airline50

# 3. 按通过概率降序、生成 Token 升序生成难度 b，冻结画像并按上例抽考
PYTHONPATH=experiments/phase6 python -B score.py
```

本例从权限为 600 的 `.env` 读取 `DEEPSEEK_API_KEY`。阶段 6.1 的 OpenAI 采集入口使用单独的 `.env.openai`。只需复用画像时，跳过读题步骤。无效读题的难度置为中位值 0，选题时排除。

## 复现实验

阶段一位于根目录，后续路径均相对 `experiments/`。六个基准合计 **364 个系统记录**，包括 357 个榜单提交和 7 个受控配置，Rest400 复用 Public500 的系统。

| 阶段 | 入口 | 用途 |
| --- | --- | --- |
| 1 | [baseline.py](baseline.py) · [assessment.py](assessment.py) · [run_budget.py](run_budget.py) | SWE-bench 官方实做、只读自评与六组预算对照 |
| 2 | [phase2/matrix.py](experiments/phase2/matrix.py) · [MATH-500](experiments/math500_control/run_math500.py) | 跨模型、跨框架能力梯度与静态对照 |
| 3 | [phase3/assemble.py](experiments/phase3/assemble.py) · [evaluate.py](experiments/phase3/evaluate.py) | SWE 500 题画像、榜单矩阵与参数冻结 |
| 4 | [phase4/universal_profile.py](experiments/phase4/universal_profile.py) · [analysis.py](experiments/phase4/analysis.py) | 双视图建图，接入 Terminal-Bench 和 BFCL |
| 4.5 | [phase4_5/study.py](experiments/phase4_5/study.py) | 思考开关和初始环境可见性消融 |
| 5 | [phase5/evaluate_phase5.py](experiments/phase5/evaluate_phase5.py) | 多家族阅卷、截断修复与全预算比较 |
| 5.1 | [phase5_1/readers.py](experiments/phase5_1/readers.py) · [analysis51.py](experiments/phase5_1/analysis51.py) | OpenHands、Minimal-Bash、Tree-File-2Call 正交对照 |
| 5.2 | [phase5_2_runtime/simulate.py](experiments/phase5_2_runtime/simulate.py) · [lifecycle.py](experiments/phase5_2_runtime/lifecycle.py) | 真实时间戳、并行墙钟与盈亏平衡审计 |
| 6 | [phase6/evaluate6.py](experiments/phase6/evaluate6.py) · [复算说明](experiments/phase6/README.md) | 新增 GAIA、τ-bench、CORE-Bench，六基准横评及成本审计 |
| 6.1 | [phase6_1/openai61.py](experiments/phase6_1/openai61.py) · [cat_factorial.py](experiments/phase6_1/cat_factorial.py) · [协议](experiments/phase6_1/cat_protocol.md) | GPT-6 阅卷探顶、选题 × 参数的两组 2×2 消融与多波并行 |

SWE 主运行器用 `uv sync --frozen --python 3.12` 安装，另需 Docker 和任务镜像。Git 保留代码与 [SWE 榜单索引](external/swebench-experiments/verified-index.json)。题库、画像、回执和第三方依赖需另备。部分脚本使用固定输出路径，请在独立副本中按 [阶段六](experiments/phase6/README.md) 和 [阶段 6.1](experiments/phase6_1/README.md) 说明复算。
