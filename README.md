<h1 align="center">Read2Score</h1>
<p align="center"><strong>Read2Score: Zero-History Efficient Evaluation for Interactive Agents</strong></p>

<p align="center">
  <a href="#citation"><img alt="arXiv coming soon" src="https://img.shields.io/badge/arXiv-Coming_Soon-b31b1b?style=flat-square"></a>
  <a href="#citation"><img alt="Hugging Face coming soon" src="https://img.shields.io/badge/Hugging_Face-Coming_Soon-ffca28?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-00796b?style=flat-square"></a>
  <a href="https://github.com/KununK/Read2Score"><img alt="GitHub code" src="https://img.shields.io/badge/GitHub-Code-24292f?style=flat-square"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a></p>
<p align="center">
  <a href="#overview">Overview</a> · <a href="#highlights">Highlights</a> ·
  <a href="#leaderboard-recovery">Leaderboards</a> · <a href="#quick-start">Quick Start</a> ·
  <a href="#integration">Integration</a> · <a href="#paper-reproduction">Reproduction</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

Read2Score estimates an interactive agent’s full-benchmark pass rate from **K graded tasks**. Build a difficulty profile once and reuse it for each new agent. You can start with a new benchmark and no prior runs.

<img src="docs/assets/fig03_framework.png" width="100%" alt="Public snapshots become a task map. A separate scheduler runs selected tasks and estimates the full pass rate.">

1. **Profile the benchmark.** A model reads public task descriptions and initial conditions to rank tasks by difficulty. The scheduler gives equal weight to difficulty and domain structure when measuring how similar two tasks are.
2. **Evaluate an agent.** Run each selected task in a fresh environment and grade it with the official verifier. Read2Score fits a Rasch model to the results and averages the predicted pass probabilities over all tasks.

| Mode | Execution schedule | When to use it |
|---|---|---|
| **Read2Score-Static** (default) | Run the same K tasks for every agent in one parallel batch. | Compare agents on a common subset or run a small number of tasks. |
| **Read2Score-Adaptive** | Run ⌈0.75K⌉ shared tasks, then choose the rest based on the agent’s results. | Sample a small fraction of a large benchmark or compare agents with different step limits and harnesses. |

Across 23 budget settings on six benchmarks, mean absolute error (MAE) was **6.61 percentage points for Static** and **6.63 for Adaptive**, compared with 8.48 for uniform random sampling. Including three budgets on held-out SWE-bench tasks and four under Step-Budget Shift brought the 30-setting averages to **6.42 and 6.10** points, respectively.

## Highlights

<p align="center"><img src="docs/assets/fig01_teaser.png" width="60%" alt="Accuracy, runtime and cost on GAIA at K = 33"></p>

### Six benchmarks · Table 1

Each cell shows MAE in percentage points (lower is better) and Kendall’s τ-b for ranking (higher is better). **Bold numbers** mark the best zero-history results. *Italicized methods* use historical outcomes.

| Benchmark & budgets | Method | Prior runs | Low K | Middle K | High K |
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

### Step-Budget Shift and trajectory baselines · Table 2

The shift test varies step limits and models across seven configurations on the first 100 SWE-bench Verified tasks (SWE-100). Warm-start methods use results from 62 other systems. The separate trajectory comparison uses five-fold cross-validation on 70 systems, with 28,000 historical trajectories per fold for both PTA-IRT variants.

| Benchmark & budgets | Method | Prior runs | Low K | Middle K | High K |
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

### Runtime and Cost Audit

In an eight-worker replay, evaluating all of SWE-100 took 53.5 minutes. At **K = 10**, Static took **8.9 minutes (6.0× speedup)** and Adaptive **12.7 minutes (4.2×)**. Including 13.9 minutes to build the profile, Static saved **57.4%** of the first agent’s evaluation time and Adaptive saved **50.4%**.

Across all 24 settings, Static cut first-agent evaluation time by **33.9%–82.3%** and Adaptive by **19.0%–78.7%**. On the three benchmarks with HAL billing data, first-agent API costs fell by **57.0%–96.0%**.

<img src="docs/assets/fig04_runtime_lifecycle.png" width="100%" alt="Eight-worker runtime, billed API cost and break-even points">

## Leaderboard Recovery

Ranks cover the full leaderboard, with † marking ties. Δ is the estimated score minus the full score in percentage points. Arrows show full → sampled evaluations. A dash marks incomplete logs. The eight-worker replay averages 128 queue orders for BFCL and uses one fixed order for GAIA.

### BFCL V4 Official Top-10

Read2Score-Static recovers the first six positions exactly at K = 80 out of 800 tasks. Across all 109 configurations, MAE is 2.60 pp and τ-b is 0.917.

| Full rank | Est. rank | System | Full | Est. | Δ (pp) | Tokens (M) | 8 workers (min) |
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

Read2Score-Static uses K = 20 out of 165 tasks. Across all 35 systems, MAE is 5.68 pp and τ-b is 0.737. All 11 systems with complete billing and timing appear below.

| Full rank | Est. rank | System | Full | Est. | Δ (pp) | USD | 8 workers (min) |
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

Across these 11 systems, the total API bill fell from **\$7,197.85 to \$780.90 (−89.2%)** and cumulative runtime from **32.7 h to 4.8 h (6.8×)**. Building the profile once cost \$0.24 and took 5.4 minutes.

<details>
<summary>SWE-bench Verified · 67 systems</summary>

At K = 20, MAE (pp) / τ-b is **4.33 / 0.860** for Static and **7.42 / 0.823** for Adaptive. [All 67 systems and budgets](docs/leaderboards.md#swe).

</details>

<details>
<summary>Terminal-Bench 2.0 · 62 systems</summary>

At K = 9, MAE (pp) / τ-b is **10.68 / 0.717** for Static and **5.59 / 0.762** for Adaptive. [All 62 systems and budgets](docs/leaderboards.md#terminal).

</details>

<details>
<summary>CORE-Bench Hard · 57 systems</summary>

At K = 9, MAE (pp) / τ-b is **6.42 / 0.677** for Static and **7.09 / 0.649** for Adaptive. [All 57 systems and budgets](docs/leaderboards.md#core).

</details>

<details>
<summary>τ-bench Airline · 27 systems</summary>

At K = 10, MAE (pp) / τ-b is **8.31 / 0.667** for Static and **9.43 / 0.621** for Adaptive. [All 27 systems and budgets](docs/leaderboards.md#airline).

</details>

[Complete leaderboards and measurement notes](docs/leaderboards.md)

## Quick Start

Run these commands from the repository root with Python 3.10 or newer. The demo runs offline on CPU using synthetic outcomes.

```bash
python -m pip install .
read2score list-profiles
python examples/03_offline_quickstart_demo.py
```

### Evaluate an agent on an existing benchmark

The middle command replays one archived GAIA system. To evaluate your own agent, replace it with your harness. Run the task IDs from `select` and save the official grades to `gaia-results.json` as a JSON object mapping each ID to 0 or 1.

```bash
read2score select --profile gaia_validation -k 20
python examples/01_evaluate_agent_on_benchmark.py --mode static --results gaia-results.json
read2score score --profile gaia_validation -k 20 --results gaia-results.json
```

For adaptive evaluation, add `--mode adaptive` to `select` and `score`. Pass the first batch of grades to `score` to get the remaining task IDs. Run those tasks and call `score` again with the combined grades. The estimated pass rate and approximate 95% interval use a 0–1 scale and assume a fixed profile.

<a id="integration"></a>

## Custom Agent / Benchmark Integration

### Connect a new agent

This example replays the same GAIA system in adaptive mode. For your agent, replace `recorded.__getitem__` with a function that accepts a task ID, runs the agent and returns the verifier’s 0 or 1.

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

### Add a benchmark

Write one [public task snapshot](examples/data/sample_new_benchmark.jsonl) per line in JSONL. Use `--mock` to test the input format and task selection offline.

```bash
python examples/02_add_new_benchmark.py --mock
read2score profile --mock --input examples/data/sample_new_benchmark.jsonl --output demo.json
read2score select --profile demo.json -k 4 --mode adaptive
```

For live profiling, set `READ2SCORE_BASE_URL`, `READ2SCORE_MODEL` and `READ2SCORE_API_KEY`. The next command sends the public snapshots to that service and may incur charges.

```bash
read2score profile --input examples/data/sample_new_benchmark.jsonl --output support.json
```

The [adapter guide](docs/custom_adapters.md) covers provider options, supported JSONL fields, parallel execution and the optional OpenHands runner for SWE-bench.

## Paper Reproduction

| Paper | Entry point | Outputs |
|---|---|---|
| §2 · Fig. 2, Fig. 7, Table 5 | [Pre-execution limits](reproduction/01_pre_execution_limits/run.py) | Self-assessment, equal-cost PPI and PPI++, human difficulty |
| §4.1–4.3 · Tables 1, 2, 6–10 | [Six benchmarks](reproduction/02_six_benchmarks/run.py) | Full score and rank replay, shift and trajectory comparisons |
| §4.4 · Fig. 1, Fig. 4, Tables 11–13 | [Runtime and costs](reproduction/03_runtime_cost_audit/run.py) | Eight-worker replay and break-even counts |
| §5 · Fig. 5, Table 3, Tables 14–17 | [Ablations](reproduction/04_ablations/run.py) | Readers, scaffolds, visibility, selection, readout and sensitivity |

[Reproduction guide](docs/reproduction.md) · [Data and computation scope](reproduction/README.md) · [MIT license](LICENSE)

## Citation

```bibtex
@misc{read2score,
  author = {{Read2Score Authors}},
  title  = {{Read2Score: Zero-History Efficient Evaluation for Interactive Agents}},
  url    = {https://github.com/KununK/Read2Score}
}
```
