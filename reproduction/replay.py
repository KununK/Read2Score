"""Recompute predictions offline. The selector receives only observed outcomes."""

from __future__ import annotations

import csv
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from read2score import Read2ScoreEvaluator, from_builtin

DATA = Path(__file__).resolve().parent / "data"


def records(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


COHORTS = {r["cohort"]: r for r in records("cohorts")}
BUDGETS = {name: tuple(map(int, row["budgets"].split())) for name, row in COHORTS.items()}
MAIN = tuple(COHORTS)[:6]
EXPANDED = tuple(COHORTS)[:8]
MODES = ("static", "adaptive")
REFERENCES = {
    (r["cohort"], int(r["k"]), r["method"]): (float(r["mae"]), float(r["tau"]))
    for r in records("references")
}
SELECTIONS = {
    (r["cohort"], int(r["k"]), r["method"]): r["index_sha256"]
    for r in records("selections")
}


@lru_cache(maxsize=None)
def profile(cohort):
    """Recompute percentiles within each SWE-bench task split."""
    if cohort in MAIN:
        result = from_builtin(cohort)
    else:
        full = profile("swebench_verified")
        if cohort == "trajectory_cohort":
            result = full
        else:
            ids = full.task_ids[:100] if cohort == "step_budget_shift" else full.task_ids[100:]
            result = full.subset(ids)
    digest = sha256("\n".join(result.task_ids).encode()).hexdigest()
    if digest != COHORTS[cohort]["id_sha256"]:
        raise ValueError(f"Unexpected item order for {cohort}")
    return result


@lru_cache(maxsize=None)
def outcomes(cohort):
    """Rows follow the source system order. Columns follow the frozen profile."""
    meta = COHORTS[cohort]
    if cohort == "held_out_tasks":
        y = outcomes("swebench_verified")[:, 100:]
    else:
        y = np.loadtxt(DATA / f"{cohort}.csv", delimiter=",", dtype=np.int8)
    if y.shape != (int(meta["systems"]), int(meta["tasks"])) or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Invalid outcome matrix for {cohort}")
    y.setflags(write=False)
    return y


def metrics(truth, predicted):
    """MAE in percentage points and Kendall's tau-b with 12-decimal ties."""
    x, y = np.round(truth, 12), np.round(predicted, 12)
    return np.abs(x - y).mean() * 100, kendalltau(x, y)[0]


@lru_cache(maxsize=None)
def replay(cohort, k, mode):
    """Run the public API against recorded binary results and check every selection."""
    tasks = profile(cohort)
    matrix = outcomes(cohort)
    lookup = {uid: i for i, uid in enumerate(tasks.task_ids)}
    evaluator = Read2ScoreEvaluator(tasks, k, mode=mode)
    selected = np.empty((len(matrix), k), dtype="<u2")
    scores = np.empty(len(matrix))
    for i, row in enumerate(matrix):
        calls = []

        def execute(uid):
            column = lookup[uid]
            calls.append(column)
            return int(row[column])

        result = evaluator.evaluate(execute)
        selected[i] = [lookup[uid] for uid in result.task_ids]
        if len(calls) != k or set(calls) != set(selected[i]) or len(set(calls)) != k:
            raise ValueError(f"Budget mismatch on {cohort}, row {i}")
        scores[i] = result.score
    key = (cohort, k, f"Read2Score-{mode.title()}")
    if sha256(selected.tobytes()).hexdigest() != SELECTIONS[key]:
        raise ValueError(f"Selected task order differs for {key}")
    actual = matrix.mean(axis=1)
    np.testing.assert_allclose(metrics(actual, scores), REFERENCES[key], atol=1e-7, rtol=0)
    return actual, scores, selected
