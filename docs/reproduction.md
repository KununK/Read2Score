# Reproduce Read2Score

The source checkout includes the six profiles, anonymized outcomes and comparison tables. Run the following commands from the repository root.

```bash
python -m pip install '.[dev]'
python -m pytest -v tests/
python reproduction/01_pre_execution_limits/run.py
python reproduction/02_six_benchmarks/run.py
python reproduction/03_runtime_cost_audit/run.py
python reproduction/04_ablations/run.py --sweep
```

After installation, all four experiments run offline on CPU. The [data guide](../reproduction/README.md) describes the files and metrics. Install `.[repro]` for additional analysis and plotting tools.

## What to compare

1. Recompute the self-assessment diagnostics, the cost-matched prediction-powered estimators and the relationship between profile difficulty and human ratings. The human annotation table is joined only after the profile is fixed.

   ![Self-assessment and difficulty transfer](assets/fig02_signal_boundary.png)

2. Rebuild both Read2Score schedules and check selection order, MAE and Kendall’s τ-b against the [leaderboards](leaderboards.md). The replay covers 23 main budgets, three held-out budgets, four Step-Budget Shift budgets and three budgets for the 70-system trajectory cohort. Trained baselines use frozen results.
3. Replay measured durations with eight workers. The first evaluation includes profiling. A baseline requiring H prior runs breaks even after H times the cost of a full run divided by the saving per system, rounded up. This requires a positive saving.
4. Compare readouts on fixed task subsets, then compare readers and visibility levels. The optional sweep varies one parameter at a time.

   ![Selection, readout and routing ablations](assets/fig05_ablations.png)

## Pinned upstream sources

Use the linked snapshots to rebuild the matrices. Follow each dataset’s access and redistribution terms.

| Benchmark | Task material | Evaluation source |
|---|---|---|
| SWE-bench Verified | [Verified test split](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/78f471bf655a3137b2e8a75af1501690ec009ec3/data) | [Official submissions](https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified), [PTA-IRT archive](https://github.com/DeepSoftwareAnalytics/PTA-IRT/tree/b38263b72f3c4a52fcc8fe478e1eae385ba423a6) |
| Terminal-Bench 2.0 | [Task repository](https://github.com/harbor-framework/terminal-bench-2/tree/2fd12b88aafdd04a52c298e3940bcb189f9766d6) | [Harbor 2.0 submissions](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/tree/572b2614be2c0cb2527e14f5b1e4026f1072e6c1/submissions/terminal-bench/2.0) |
| BFCL V4 Multi-Turn | [Gorilla](https://github.com/ShishirPatil/gorilla/tree/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard/bfcl_eval/data) | [Score and result archives](https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16) |
| GAIA Validation | [2023 validation](https://huggingface.co/datasets/gaia-benchmark/GAIA/tree/682dd723ee1e1697e00360edccf2366dc8418dd9/2023/validation) | HAL |
| τ-bench Airline | [Airline domain](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline) | HAL |
| CORE-Bench Hard | [Capsule metadata](https://github.com/siegelz/core-bench/tree/e32a2980e72fe6eb04ee04eb749458f570625663) | HAL |
| MATH-500 diagnostic | [Test split](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) | Archived local runs |

HAL uses the [Princeton submission archive](https://huggingface.co/datasets/agent-evals/hal_traces/tree/e7dcedc82b4f4bc819a170fd6616bdb44841c71e) and [official harness](https://github.com/princeton-pli/hal-harness/tree/16bb03ebc11577fb5ea6dc8bb6c968387085e6aa).

## Rebuild inputs and observations

Begin with a fixed ordered list of public IDs. The [cohort manifest](../reproduction/data/cohorts.csv) contains order checksums. Assemble public snapshots separately from the label pipeline. For archival equivalence use the six shipped profiles. To create a new profile with a different reader, follow the [adapter guide](custom_adapters.md). The generic single-call reader accepts preassembled snapshots. The original SWE-bench repository probe used multiple calls.

### Reader inputs

| Profile | Allowed material | Structural features in the released arrays |
|---|---|---|
| `swebench_verified` | Issue and up to five read-only calls at the base commit. The last call has no tools. | Repository, primary module, length, traceback and code-block flags |
| `terminal_bench_2` | Instruction and a static environment snapshot including Dockerfile. Exclude solutions and grading scripts. | Category, tags, instruction length, single turn and code-block flag |
| `bfcl_v4` | Scripted user turns, initial state, schemas and tool release schedule. Exclude expected calls and outputs. | Subset, initial tools, first-request length, total turns, code-block flag and initial state bytes |
| `gaia_validation` | Question, file metadata and up to 4,000 characters of preview. Exclude the final answer and annotator metadata. | Modality, extension and prompt tags, length, attachment indicator and log file size |
| `tau_bench_airline` | Policy, 14 schemas and customer instruction. Omit actions and target state. | Seven lexical topics, action terms, instruction and policy lengths, identifier count |
| `core_bench_hard` | Task prompt, question names, field and language. Omit result values. | Field and language, requested output types, prompt length, question count and figure indicator |

Rank valid probabilities in descending order, breaking ties by increasing completion-token count. For average rank r among V valid tasks, take the logit of (r − 0.5) / V. Seven SWE-bench readings are invalid. They retain zero difficulty in the full-score average and cannot be selected. All five other profiles have complete valid readings. Anonymous lexical indices preserve the cosine fallback without distributing the source text.

### Outcome matrices

- **SWE-bench Verified.** The Parquet SHA-256 is `030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25`. Iterate submission directories in name order. Check resolved IDs against all 500 tasks and require consistent coverage metadata, no missing logs and at most five declared non-generations. Encode membership in the resolved set and discard duplicate sets. Recompute difficulty ranks separately for the first 100 and the remaining 400 tasks. The seven shift configurations use actual local patch grades. For the trajectory comparison align the PTA-IRT matrix by ID and retain complete binary rows with all 500 summaries.
- **Terminal-Bench 2.0.** Restrict the archive to version 2.0. Deduplicate trial IDs, normalize the Windows 3.11 alias, and require explicit binary rewards on 89 tasks. For each system and task choose the trial with the smallest SHA-256 of the fixed prefix bytes `70 68 61 73 65 34 7c` followed by the UTF-8 trial ID. Ignore exception-only trials. This procedure chooses one observation independently of its reward.
- **BFCL V4 Multi-Turn.** Use 200 tasks each from base, missing function, missing parameter and long context. Check total counts, correct counts, accuracy and the distinct IDs in each error list. Encode success by complement only after those checks. Preserve all 109 complete configurations, including constant rows. Use a single full-script reader across every budget.
- **HAL.** Check that successes and failures partition the exact task pool with no duplicate IDs and that mean success matches the official rate to within one millionth. Exclude flagged contamination, withdrawn few-shot airline runs and degenerate all-zero airline submissions. Retain the newest complete submission per normalized scaffold, base model and reasoning setting. Use recorded per-task charges when complete, otherwise price leaf requests once. Only retain metering with complete clocks, attributable usage and charges within 10% of the archived invoice.

Write one binary row per retained system in profile order. Use the frozen system order for the five folds with seed `20261211`. For Step-Budget Shift, the warm-start comparison instead trains on 62 external systems. Keep evaluation matrices inaccessible to the profiler and reveal only requested outcomes during routing.

## Reading the audit

The [eight-worker replay](../reproduction/README.md#timing-and-billing) covers **43,331 task durations** and **2,980 USD charges**. Each time or cost comparison uses systems with complete measurements for that benchmark. The [leaderboards](leaderboards.md#measurement-notes) describe what each clock measures.
