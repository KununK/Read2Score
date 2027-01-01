"""Audit self-assessment, prediction-powered estimates and GAIA expert alignment."""

from math import comb, floor
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reproduction.replay import DATA, outcomes, profile, records


def auc(y, signal):
    positives = y.sum()
    denominator = positives * (len(y) - positives)
    if not denominator:
        return np.nan
    return (rankdata(signal) @ y - positives * (positives + 1) / 2) / denominator


def self_assessments():
    """Return the first-100 diagnostics in Table 5 order."""
    y = outcomes("step_budget_shift")
    prob = np.genfromtxt(DATA / "self_assessment.csv", delimiter=",")
    # Own scores use the reported probabilities, with parsing failures set to zero.
    filled = np.nan_to_num(prob)
    # Shared transfer uses the frozen ordering, including the token tie-break.
    # Both failed reads had p = 0 and identical outcomes for every system, so
    # tying them last preserves each AUROC. Sampling and scoring keep b = 0.
    tasks = profile("step_budget_shift")
    shared = np.where(tasks.valid, -tasks.b, -np.inf)
    systems = ("150 steps", "Thinking off", "25 steps", "15 steps", "Coder 30B", "Coder 7B", "Coder 14B")
    # The outcome and probability matrices list 7B before 14B.
    for i in (0, 1, 2, 3, 4, 6, 5):
        valid = np.isfinite(prob[i])
        mean = prob[i, valid].mean() if valid.any() else None
        own = auc(y[i], filled[i]) if valid.sum() > 2 else None
        yield systems[i], y[i].mean(), mean, filled[i].mean(), own, auc(y[i], shared)


def diagnostics():
    print("SWE-bench Verified first 100 | actual | valid-only | all | own AUROC | shared AUROC")
    for name, actual, mean, overall, own, shared in self_assessments():
        valid_mean = f"{mean:.2%}" if mean is not None else "n/a"
        own_auc = f"{own:.3f}" if own is not None else "n/a"
        print(f"{name:28} {actual:7.2%} {valid_mean:>10} {overall:8.2%}"
              f" {own_auc:>10} {shared:12.3f}")

    data = np.loadtxt(DATA / "math.csv", delimiter=",", skiprows=1)
    print("\nMATH-500 | actual | estimate | AUROC | reasoning tokens (read / solve) | levels 1 and 5"
          " | level 5 AUROC")
    for i, mode in enumerate(("ON/ON", "ON/OFF", "OFF/OFF", "7B")):
        _, level, label, p, read, solve = data[data[:, 0] == i].T
        assert len(label) == 500
        tiers = [f"{label[level == j].mean():.2%}/{p[level == j].mean():.2%}" for j in (1, 5)]
        print(f"{mode:8} {label.mean():7.2%} {p.mean():9.2%} {auc(label, p):8.3f}"
              f" {read.sum():10.0f}/{solve.sum():.0f}", *tiers,
              f"{auc(label[level == 5], p[level == 5]):.3f}")


def counts(values):
    """Number of subsets by sample size and sum of integer percentage points."""
    table = np.zeros((21, 2001))
    table[0, 0] = 1
    for x in values:
        for k in range(20, 0, -1):
            table[k, x:] += table[k - 1, :2001 - x]
    return table


def uniform_mae(n, m, k):
    """Hypergeometric expectation under single-stage sampling."""
    return 100 * sum(comb(m, s) * comb(n - m, k - s) * abs(s / k - m / n)
                     for s in range(k + 1)) / comb(n, k)


def compare_ppi():
    y = outcomes("step_budget_shift")[0].astype(int)
    n, successes = len(y), int(y.sum())
    predictors = np.loadtxt(DATA / "probabilities.csv", dtype=int, delimiter=",", skiprows=1)
    reference = list(records("ppi"))
    rng = np.random.default_rng(20261225)
    draws = np.array([rng.permutation(n)[:20] for _ in range(10_000)])
    print("\nEqual-cost MAE (pp) | uniform | PPI | oracle | plug-in (clipped / unconstrained)")
    for calls, q in zip((1, 5, 10), predictors.T):
        ok, fail = counts(q[y == 1]), counts(q[y == 0])
        weight = 100 * np.cov(q, y)[0, 1] / np.var(q, ddof=1)
        print(f"{calls} calls, oracle weight {weight:.5f},"
              f" residual variance ratio {1 - np.corrcoef(y, q)[0, 1] ** 2:.5f}")
        for r in reference:
            if int(r["calls"]) != calls:
                continue
            k = int(r["k"])
            equivalent = k + n * float(r["read_cny"]) / float(r["solve_cny"])
            low, frac = floor(equivalent), equivalent % 1
            random = ((1 - frac) * uniform_mae(n, successes, low)
                      + frac * uniform_mae(n, successes, low + 1))

            # Condition on sampled successes. Convolution combines the two
            # conditional histograms into the distribution of the total prediction.
            exact = np.zeros(2)
            for s in range(k + 1):
                mass = np.convolve(ok[s, :100*s+1], fail[k-s, :100*(k-s)+1]) / comb(n, k)
                delta = q.mean() - np.arange(len(mass)) / k
                raw = 100 * (s / k - y.mean())
                exact += np.abs(raw + np.array([[1], [weight]]) * delta) @ mass

            x, z = q[draws[:, :k]], y[draws[:, :k]]
            denom = k * (x * x).sum(1) - x.sum(1) ** 2
            numer = 100 * (k * (x * z).sum(1) - x.sum(1) * z.sum(1))
            plug = np.divide(numer, denom, out=np.zeros(len(draws)), where=denom > 0)
            mc = [np.abs(100 * (z.mean(1) - y.mean()) + w * (q.mean() - x.mean(1))).mean()
                  for w in (plug.clip(0, 1), plug)]
            values = [random, *exact, *mc]
            expected = [float(r[c]) for c in ("random", "exact", "oracle", "clipped", "unclipped")]
            np.testing.assert_allclose(values, expected, atol=1e-8, rtol=0)
            print(f"  K={k:2}", *(f"{v:8.3f}" for v in values))


def alignment():
    level, steps = np.genfromtxt(DATA / "gaia_annotations.csv", delimiter=",", skip_header=1).T
    b = profile("gaia_validation").b
    print("\nGAIA Validation")
    for name, x in (("Level", level), ("Steps", steps)):
        mask = np.isfinite(x)
        print(f"{name} (n={mask.sum()}) Spearman {spearmanr(x[mask], b[mask])[0]:.4f}")
    mask = level != 2
    print(f"Level 3 vs 1 AUROC {auc(level[mask] == 3, b[mask]):.4f}")


if __name__ == "__main__":
    diagnostics()
    compare_ppi()
    alignment()
