# Reproducing the paper offline

Run these CPU scripts from the repository root after installing Read2Score. They use NumPy, SciPy and the [bundled data](data/).

| Paper | Command | Results |
| --- | --- | --- |
| §2, Figs. 2 and 7, Table 5 | `python reproduction/01_pre_execution_limits/run.py` | Self-assessment, difficulty transfer, equal-cost PPI and PPI++, MATH-500 reasoning overhead and GAIA expert alignment |
| §4.1–4.3, Tables 1–2 and 6–10 | `python reproduction/02_six_benchmarks/run.py` | Scores and ranks for six benchmarks, two SWE-bench splits and the trajectory cohort |
| §4.4, Figs. 1 and 4, Tables 11–13 | `python reproduction/03_runtime_cost_audit/run.py` | Eight-worker FIFO replay, billing, first-system savings, break-even counts and time ratios by tier |
| §5, Fig. 5, Tables 3 and 14–17 | `python reproduction/04_ablations/run.py --sweep` | Fixed-sample readouts, reader AUROC, harness and visibility comparisons, and parameter sensitivity |

Omit `--sweep` to skip the parameter sweep. Run `python -m pytest tests/` to check the published results. The [reproduction guide](../docs/reproduction.md) lists upstream sources and preprocessing steps.

## Scores and selections

- Each binary outcome matrix has one row per system and one column per task in profile order. The first 100 SWE-bench tasks capture Step-Budget Shift across seven configurations. The other 400 tasks use the corresponding columns of the 67-system matrix. The separate 70-system trajectory cohort uses all 500 tasks.
- [cohorts.csv](data/cohorts.csv) records the SHA-256 of ordered UTF-8 task IDs joined by line feeds without a trailing newline. [selections.csv](data/selections.csv) records the SHA-256 of row-major selected indices as little-endian unsigned 16-bit integers. Both modes use the same frozen profiles. Invalid readings have neutral difficulty `b = 0` and contribute to the full-score integral but are ineligible for selection.
- [references.csv](data/references.csv) stores unrounded metrics and frozen baselines. MAE is in percentage points. Kendall’s τ-b groups ties at 12 decimal places. The primary mean weights 23 budgets equally. The expanded mean adds three held-out budgets and four shift budgets.

## Diagnostics

- [self_assessment.csv](data/self_assessment.csv) stores probabilities in the seven-system shift order. Empty cells mark invalid readings. Table 5 reports both valid-only and zero-filled means. The transfer and visibility AUROCs in Tables 5 and 16 tie failed readings at the lowest predicted success.
- [probabilities.csv](data/probabilities.csv) and [ppi.csv](data/ppi.csv) supply integer probabilities and CNY costs. Equal-cost random MAE mixes exact hypergeometric expectations at adjacent budgets. Fixed-weight PPI integrates over all subsets by convolution. Plug-in weights use 10,000 shared draws with seed `20261225`.
- [math.csv](data/math.csv) follows the four solve/read combinations in Table 5. [gaia_annotations.csv](data/gaia_annotations.csv) supplies 165 expert levels and 164 numeric step counts for post-profiling analysis.
- [reader_ranks.csv](data/reader_ranks.csv) stores twice each difficulty midrank. The [150-task subset](data/reader_subset.csv) indexes the SWE-bench matrix. The reader comparison includes 25 systems scoring above 70% on all 500 tasks. The readout comparison uses the highest third by midrank within each pool.
- [sampling.csv](data/sampling.csv), [harnesses.csv](data/harnesses.csv), [interaction_tests.csv](data/interaction_tests.csv) and [visibility.csv](data/visibility.csv) contain the sampling, harness, matched-bias and visibility results.

## Timing and billing

The replay covers 43,331 task durations and 2,980 USD charges. In `*_seconds.csv` and `*_usd.csv`, the first column is the zero-based system index. The remaining columns follow profile order. [schedules.csv](data/schedules.csv) records routing times in milliseconds, reference totals and trained baselines’ task indices.

Eight workers consume tasks in benchmark order within each wave. Adaptive routing waits for the Shared Core to finish. First-system savings include the one-time [profiling cost](data/profiling.csv). Table 13 averages per-system time ratios within each score tier.
