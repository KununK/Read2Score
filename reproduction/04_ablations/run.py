"""Ablate the readout on identical samples and compare independent readers."""

import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from read2score import Selector, ability
from reproduction.replay import (
    BUDGETS, DATA, EXPANDED, MAIN, MODES, metrics, outcomes, profile, records, replay,
)


def readout():
    blocks = defaultdict(list)
    for cohort in EXPANDED:
        for k in BUDGETS[cohort]:
            for mode in MODES:
                truth, scores, indices = replay(cohort, k, mode)
                top = (rankdata(-truth) - .5) / len(truth) < 1 / 3
                successes = np.take_along_axis(outcomes(cohort), indices, axis=1).sum(axis=1)
                shrink = [expit(ability(np.arange(k) < m, np.zeros(k), alpha=0))
                          for m in range(k + 1)]
                for label, predicted in (
                    ("Raw mean", successes / k),
                    ("Laplace", (successes + 1) / (k + 2)),
                    ("Jeffreys", (successes + 0.5) / (k + 1)),
                    ("Difficulty-free Rasch", np.array(shrink)[successes]),
                    ("Rasch Readout", scores),
                ):
                    bias = 100 * (predicted - truth)[top].mean()
                    unique = len(np.unique(predicted.round(12)))
                    blocks[mode, label].append((*metrics(truth, predicted), bias, unique))

    print("Fixed selections, 30 budgets | MAE (pp) | Kendall tau-b | top bias (pp) | distinct scores")
    for (mode, label), rows in blocks.items():
        mae, tau, bias, unique = np.mean(rows, axis=0)
        print(f"{mode:10} {label:23} {mae:6.3f} {tau:8.4f} {bias:+11.3f} {unique:12.2f}")
        if label == "Rasch Readout":
            assert abs(mae - {"static": 6.42, "adaptive": 6.10}[mode]) < .005

    print("\nSelection and estimation, 30 budgets (archived random draws)")
    cells = defaultdict(list)
    for row in records("sampling"):
        cells[row["selector"], row["estimator"]].append((float(row["mae"]), float(row["tau"])))
    for (method, label), values in cells.items():
        assert len(values) == 30
        mae, tau = np.mean(values, axis=0)
        print(f"{method:30} {label:12} {mae:6.3f} {tau:8.4f}")


def system_aurocs(y, difficulty):
    """Mann-Whitney AUROC for each system. Constant outcome rows are undefined."""
    scores = rankdata(-difficulty)
    n = y.sum(1)
    denom = n * (len(scores) - n)
    u = y @ scores - n * (n + 1) / 2
    return np.divide(u, denom, out=np.full(len(y), np.nan), where=denom > 0)


def visibility_difficulty(twice_rank, valid):
    """Recover the Table 16 ordering without changing the neutral profile."""
    n = len(twice_rank)
    if valid == n:
        return twice_rank
    # In the incomplete BFCL tiers, only failed reads have neutral difficulty.
    # Fail if a valid task shares that midrank and the mask cannot be recovered.
    missing = twice_rank == n + 1
    if missing.sum() != n - valid:
        raise ValueError("Cannot identify failed reads uniquely from the visibility ranks")
    # Both failures in each tier exhausted the token cap and tied at p = 0.
    return np.where(missing, np.inf, twice_rank)


def reader_aurocs():
    ids = np.loadtxt(DATA / "reader_subset.csv", dtype=int, skiprows=1)
    matrix = outcomes("swebench_verified")
    readers = {}
    visibility = {(r["cohort"], r["visibility"]): None for r in records("visibility")}
    for row in records("reader_ranks"):
        cohort = row["cohort"]
        key = cohort, row["reader"]
        y = matrix[:, ids] if cohort == "reader_subset" else outcomes(cohort)
        twice_rank = np.fromstring(row["twice_rank"], sep=" ")
        # The archived means use neutral ranks, including for visibility tiers.
        auc = system_aurocs(y, twice_rank)
        mean = np.nanmean(auc)
        np.testing.assert_allclose(mean, float(row["auroc"]), atol=1e-10, rtol=0)
        if key in visibility:
            difficulty = visibility_difficulty(twice_rank, int(row["valid"]))
            visibility[key] = np.nanmean(system_aurocs(y, difficulty))
            continue
        top = None
        if row["top_auroc"]:
            strong = auc[matrix.mean(1) > .70]
            assert len(strong) == 25
            top = strong.mean()
            np.testing.assert_allclose(top, float(row["top_auroc"]), atol=1e-10, rtol=0)
        readers[key] = mean, top
    # Airline L2 is the default reader. Table 16 reports no Airline L1 AUROC.
    visibility["tau_bench_airline", "L2"] = readers["tau_bench_airline", "DeepSeek-Flash"][0]
    return readers, visibility


def readers():
    scores, visibility = reader_aurocs()
    print("\nTask AUROC from midranks | all systems | SWE systems above 70%")
    for (cohort, reader), (mean, top) in scores.items():
        strong = f"{top:.3f}" if top is not None else ""
        print(f"{cohort:18} {reader:36} {mean:.3f}  {strong}")

    print("\nVisibility AUROC (Table 16, failed reads tied last)")
    for (cohort, tier), mean in visibility.items():
        score = f"{mean:.3f}" if mean is not None else "n/a"
        print(f"{cohort:18} {tier:36} {score}")

    print("\nMean MAE / Kendall tau-b by harness and by task visibility (archived estimates)")
    for table, key in [("harnesses", "reader"), ("visibility", "visibility")]:
        grouped = defaultdict(list)
        for row in records(table):
            group = row.get("cohort", "reader_subset"), row[key], row["mode"]
            grouped[group].append((float(row["mae"]), float(row["tau"])))
        for group, values in grouped.items():
            mae, tau = np.mean(values, axis=0)
            print(f"{' '.join(group):47} {mae:6.3f} {tau:8.4f}")


class SingleView:
    """Remove either the domain quotas and distances or the difficulty signal."""

    def __init__(self, source, view):
        self.valid = source.valid
        if view == "structure":
            self.b = np.zeros(len(source))
            self.domains = source.domains
            self.dist = source.domain_distance
        else:
            self.b = source.b
            self.domains = np.zeros(len(source))
            h = expit(self.b)
            self.dist = abs(h[:, None] - h)

    def __len__(self):
        return len(self.b)


def empty_core(tasks, k, alpha, lam):
    """Special case from Table 17. Initialize at zero ability with no neighbors."""
    _, group, counts = np.unique(tasks.domains, return_inverse=True, return_counts=True)
    remaining = np.ceil(k * counts / len(tasks))
    p = expit(-alpha * tasks.b)
    info = 4 * p * (1 - p)
    available = tasks.valid.copy()
    chosen = []
    for _ in range(k):
        allowed = available & (remaining[group] > 0)
        if not allowed.any():
            allowed = available
        score = info if not chosen else info + lam * tasks.dist[chosen].min(axis=0)
        idx = np.where(allowed, score, -np.inf).argmax()
        chosen.append(idx)
        available[idx] = False
        remaining[group[idx]] -= 1
    return np.array(chosen)


def sensitivity(alpha=.5, gamma=.25, lam=.5, rho=.75, view="both"):
    """Reuse a route for all systems sharing the same first-wave success count."""
    cells = []
    for cohort in EXPANDED:
        tasks, matrix = profile(cohort), outcomes(cohort)
        if view != "both":
            tasks = SingleView(tasks, view)
        selector = Selector(tasks, lam=lam)
        for k in BUDGETS[cohort]:
            size = ceil(k * rho)
            if size:
                shared = selector.core(size)
                m = matrix[:, shared].sum(axis=1)
            else:
                # The first choice uses ability zero and has no neighbors for diversity.
                m = np.zeros(len(matrix))
            scores = np.empty(len(matrix))
            for total in np.unique(m):
                if not size:
                    chosen = empty_core(tasks, k, alpha, lam)
                elif size == k:
                    chosen = shared
                else:
                    theta = ability(np.arange(size) < total, tasks.b[shared], alpha, gamma)
                    chosen = selector.route(shared, theta, k, alpha=alpha)
                subgroup = np.flatnonzero(m == total)
                successes = matrix[np.ix_(subgroup, chosen)].sum(axis=1)
                for s in np.unique(successes):
                    final = ability(np.arange(k) < s, tasks.b[chosen], alpha, gamma)
                    scores[subgroup[successes == s]] = expit(final - alpha * tasks.b).mean()
            cells.append(metrics(matrix.mean(1), scores))
    main_n = sum(len(BUDGETS[c]) for c in MAIN)
    return (*np.mean(cells[:main_n], axis=0), *np.mean(cells, axis=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true", help="Evaluate the complete sensitivity grid")
    args = parser.parse_args()
    readout()
    readers()
    print("\nSingle-view comparisons on 30 settings (MAE, tau)")
    for view in ("structure", "difficulty"):
        for mode, rho in (("Static", 1), ("Adaptive", .75)):
            mae, tau = sensitivity(view=view, rho=rho)[-2:]
            print(f"{view:12} {mode:10} {mae:.3f} {tau:.4f}")
    print("\nSensitivity | six benchmarks (MAE, tau) | expanded (MAE, tau)")
    settings = {"alpha": [.1, .25, .35, .5, .75, 1, 1.5], "lam": [0, .25, .5, .75, 1, 1.5],
                "gamma": [.01, .05, .1, .25, .5, 1, 2], "rho": [0, .25, .5, .6, .75, .85, 1]}
    if not args.sweep:
        settings = {"rho": [.5, .75, 1]}
    for parameter, grid in settings.items():
        for x in grid:
            result = sensitivity(**{parameter: x})
            print(f"{parameter:6} {x:5.2f}", *(f"{v:7.3f}" for v in result))
            if args.sweep and parameter in ("alpha", "gamma"):
                fixed = sensitivity(rho=1, **{parameter: x})
                print("  Static    ", *(f"{v:7.3f}" for v in fixed))


if __name__ == "__main__":
    main()
