# Connect an agent or benchmark

A benchmark provides public snapshots for profiling and a separate verifier for execution. A candidate receives one task ID per call. Keep the profile, other agents’ outcomes, and private verifier inputs out of the candidate workspace.

## Prepare public inputs

Start with [six example snapshots](../examples/data/sample_new_benchmark.jsonl). Use UTF-8 JSON Lines with stable row order. All five permitted fields are listed here.

| Field | Type | How it is used |
|---|---|---|
| `task_id` | unique, nonempty string | Join key for scheduled tasks and verifier outputs |
| `text` | nonempty string | Entire public snapshot sent to the reader, including the allowed initial environment |
| `domain` | string | Primary category, repository or modality |
| `subdomains` | string array | Unordered set of module names or available tools |
| `stats` | finite number array | Same number of structure features on every row, such as length, turns and file count |

Only the first two fields are mandatory. Without categories, the package clusters word and bigram TF-IDF vectors using deterministic medoids. The number of clusters is the square root of the task count rounded to the nearest integer. A missing tag set triggers lexical cosine distance for the pair. Missing structure defaults to text length, a single turn and a fenced-code indicator.

Build snapshots from an allowlist of public instructions, policies, schemas and attachments. Review free text for answers, hidden state, human difficulty ratings, grading code and recorded agent actions before sending it to the reader.

## Build a profile

```bash
read2score profile --mock --input examples/data/sample_new_benchmark.jsonl --output sample.json
read2score select --profile sample.json --mode adaptive -k 4
```

The mock hashes each input for a deterministic offline run. For a live run, omit `--mock` and set these variables.

- `READ2SCORE_BASE_URL` points to a Chat Completions service such as `https://api.openai.com/v1` or `http://127.0.0.1:8000/v1`.
- `READ2SCORE_MODEL` selects a model served there.
- `READ2SCORE_API_KEY` supplies the credential for that host. Clear it for an unauthenticated loopback server.

The flags `--base-url`, `--model` and `--api-key` override environment settings. Use a secret manager to keep keys out of shell history. The client appends `/chat/completions` if needed, requires HTTPS for remote hosts and ignores redirects and proxy variables.

| `--provider` | Initial request | One recovery request |
|---|---|---|
| `compatible` (default) | Standard chat fields, temperature 0 | Integer instruction, no provider-specific thinking switch |
| `deepseek` | Thinking enabled, high effort | Thinking disabled |
| `openai` | High reasoning effort, completion-token limit, no temperature | Effort set to none |
| `qwen` | Thinking enabled | Thinking disabled |
| `vllm` | Thinking enabled via chat template options | Thinking disabled via the template |

The reader sends three tool-free checks, reuses the results and continues with up to eight workers by default. Each check must return an integer probability. Requests have a 360 s timeout and a 32,768-token limit. A length stop without a valid integer triggers one 2,048-token follow-up. The endpoint must return `usage.completion_tokens` including reasoning. Transport errors stop the run.

The scheduler ranks valid readings by decreasing probability, then increasing total generated tokens. A failed parse after the smoke batch gives neutral difficulty and makes that task ineligible for selection. The exported profile drops raw prompts, replies and absolute probabilities. Lexical features use anonymous word IDs. Treat profiles derived from sensitive text as private.

If you already have readings from a specialized probe, use fractions and total output token counts directly.

```python
from read2score import BenchmarkProfile, TaskSpec

items = [
    TaskSpec(task_id="a", text="Look up the booking", domain="travel"),
    TaskSpec(task_id="b", text="Amend a booking", domain="travel"),
    TaskSpec(task_id="c", text="Compare two cancellation policies", domain="travel"),
]
p = BenchmarkProfile.from_tasks(items, [0.92, 0.60, None], [32, 88, 2048])
assert not p.valid[2] and p.b[2] == 0
```

## Schedule and grade

For serial use, call `evaluator.evaluate(run_and_grade)`. A callback must accept a stable ID and return a binary result from the official verifier. Raise an exception on infrastructure failures so the caller can retry the task.

For two independent components use `AgentAdapter.run` to produce an artifact and `BenchmarkAdapter.grade` to verify it. The verifier and the public snapshot builder can live in separate processes. The wrapper below takes three functions supplied by the application.

```python
from read2score import CallbackAgent, CallbackBenchmark, Read2ScoreEvaluator

def assess(profile, run_in_sandbox, verify_artifact, public_snapshots):
    agent = CallbackAgent(run_in_sandbox)
    benchmark = CallbackBenchmark(public_snapshots, verify_artifact)
    evaluator = Read2ScoreEvaluator(profile, k=20, mode="adaptive")
    return evaluator.evaluate(agent, benchmark)
```

A benchmark adapter’s `snapshots()` yields only `TaskSpec` objects. Call `Profiler(...).profile(benchmark.snapshots())` once to generate a new profile. A frozen benchmark skips this step.

### Parallel workers

The scheduler can hand off an entire wave to an existing queue. Use fresh agent sessions and a separate sandbox per task. Return the full wave before requesting more IDs.

```python
from concurrent.futures import ThreadPoolExecutor
from read2score import Read2ScoreEvaluator

def parallel_score(profile, run_and_grade, k=20):
    plan = Read2ScoreEvaluator(profile, k, mode="adaptive")
    observed = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        while ids := plan.next_wave(observed):
            values = pool.map(run_and_grade, ids)
            observed.update(zip(ids, values, strict=True))
    return plan.score(observed)
```

The same workflow works from separate shell sessions. Use the same immutable profile, budget and mode throughout. For example, for the sample profile above the first wave contains three tasks. Put the returned IDs and their verified bits into a JSON object such as `{"catalog-02": 1, "catalog-01": 0, "travel-03": 1}`, using the actual IDs selected.

```bash
read2score score --profile sample.json -k 4 --mode adaptive --results first.json
# Grade the returned IDs and merge their outcomes with first.json.
read2score score --profile sample.json -k 4 --mode adaptive --results merged.json
```

The CLI rejects duplicate, missing and off-route IDs. The final JSON includes `score`, `interval`, `theta` and `task_ids`. The approximate 95% interval uses likelihood curvature at the fitted ability, conditional on the frozen profile and Rasch model.

## Optional SWE-bench runner

Use a local Linux Docker daemon with trusted SWE-bench images already loaded. Each image needs a Git checkout at `/testbed` and a `testbed` environment under `/opt/miniconda3`. Prepare a relocatable Linux CPython 3.12 distribution and a matching dedicated directory of Python packages. Mount only clean trees free of credentials and private task data.

```bash
python3.12 -m pip install --target ./sandbox-packages '.[swebench]'
```

Pass an iterable of records containing `instance_id`, `base_commit` (full lowercase SHA), `problem_statement` and `image`. The runner uses the same three model environment variables as the profiler. Calls to `run` execute code and can incur model charges.

```python
from read2score import CallbackBenchmark, Read2ScoreEvaluator, from_builtin
from read2score.runners.swebench_openhands import OpenHandsRunner

def evaluate_patches(rows, official_grade, runtime_dir, packages_dir):
    agent = OpenHandsRunner(rows, python_runtime=runtime_dir, site_packages=packages_dir)
    verifier = CallbackBenchmark(lambda: (), official_grade)
    return Read2ScoreEvaluator(from_builtin("swebench_verified"), k=20).evaluate(agent, verifier)
```

Each disposable container starts at the supplied base commit, without external networking. A per-run Unix socket forwards non-streaming model requests to the configured host endpoint. The container has no provider credential. The default OpenHands CLI agent has 150 steps and 1,800 seconds, with at most 150 requests capped at 8,192 output tokens each. The runner returns a patch. Implement `official_grade(instance_id, patch)` using the official SWE-bench verifier in a separate clean environment.
