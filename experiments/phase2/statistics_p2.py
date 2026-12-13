"""Finite-population comparisons and metrics. No model requests, randomness or data access."""
import itertools
import math
from functools import lru_cache
from statistics import fmean

import numpy as np
from scipy.stats import kendalltau, rankdata


def mean(values):
    values = list(values)
    return fmean(values) if values else None


def divide(x, y):
    return x / y if y else None


def auroc(y, p):
    n = len(y)
    pos = int(sum(y))
    if pos == 0 or pos == n:
        return None
    ranks = rankdata(p)
    return float((sum(r for r, v in zip(ranks, y, strict=True) if v) - pos * (pos + 1) / 2)
                 / (pos * (n - pos)))


def scores(y, p, ok):
    assert len(y) == len(p) == len(ok) and set(y) <= {0, 1}
    assert all(0 <= v <= 1 for v in p)
    a = [x for x, good in zip(y, ok) if good]
    b = [x for x, good in zip(p, ok) if good]
    error = 100 * (mean(p) - mean(y))
    return dict(n=len(y), passed=sum(y), real=mean(y), estimate=mean(p), bias_pp=error, ae_pp=abs(error),
                auroc=auroc(y, p), brier=mean((x-z)**2 for x, z in zip(y, p)),
                accuracy=mean((x >= .5) == z for x, z in zip(p, y)), valid=sum(ok),
                fallback=len(y)-sum(ok), valid_real=mean(a), valid_estimate=mean(b),
                valid_bias_pp=100*(mean(b)-mean(a)) if a else None, valid_auroc=auroc(a, b),
                distinct=len(set(p)), share_100=mean(x == 1 for x in p))


def token_cost(prompt, cached, output):
    assert 0 <= cached <= prompt
    return ((prompt-cached) + cached * .02 + 4 * output) / 1_000_000


@lru_cache(None)
def random_k(passed, k, n=100):
    """Exact uniform sampling without replacement, in percentage points."""
    assert 0 <= passed <= n and 0 < k <= n
    total = math.comb(n, k)
    terms = [(math.comb(passed, i) * math.comb(n-passed, k-i), 100 * (i/k - passed/n))
             for i in range(max(0, k+passed-n), min(k, passed)+1)]
    assert sum(w for w, _ in terms) == total
    mae = math.fsum(w * abs(e) for w, e in terms) / total
    mse = math.fsum(w * e**2 for w, e in terms) / total
    check = 10000 * (passed/n) * (1-passed/n) * (n-k) / ((n-1)*k)
    assert abs(mse - check) < 1e-8
    return mae, mse


def matched(passed, ratio):
    """Mix adjacent feasible sample sizes at the identical expected price. Cap at census."""
    k = min(100., 100 * ratio)
    if k < 1:
        return dict(k=k, random_mae_pp=None, random_rmse_pp=None, floor_mae_pp=None)
    lo, hi = math.floor(k), math.ceil(k)
    a, b = random_k(passed, lo), random_k(passed, hi)
    m, v = (i + (k-lo)*(j-i) for i, j in zip(a, b))
    return dict(k=k, random_mae_pp=m, random_rmse_pp=math.sqrt(v), floor_mae_pp=a[0])


def ranks(real, estimates):
    """All n! two-sided permutations, preserving ties, for n <= 7."""
    y, z = (np.asarray(a, dtype=float).round(13) for a in (real, estimates))
    err = 100*(z-y)
    result = dict(n=len(y), mae_pp=float(np.mean(abs(err))), rmse_pp=float(np.sqrt(np.mean(err**2))),
                  mean_bias_pp=float(np.mean(err)), span_real_pp=float(np.ptp(y)*100),
                  span_pred_pp=float(np.ptp(z)*100))
    perms = np.array(list(itertools.permutations(range(len(y)))))
    i, j = np.triu_indices(len(y), 1)
    xsign, zsign = np.sign(y[i]-y[j]), np.sign(z[i]-z[j])
    result.update(pairs=int(len(i)), concordant=int(np.sum(xsign*zsign > 0)),
                  discordant=int(np.sum(xsign*zsign < 0)), ties_true=int(np.sum(xsign == 0)),
                  ties_pred=int(np.sum(zsign == 0)), permutations=len(perms))
    for metric in ("pearson", "spearman", "kendall_tau_b"):
        if not np.ptp(y) or not np.ptp(z):
            result.update({metric: None, metric+"_p": None})
            continue
        if metric == "kendall_tau_b":
            signs = np.sign(z[perms[:, i]] - z[perms[:, j]])
            values = (signs @ xsign) / np.sqrt((xsign @ xsign) * (zsign @ zsign))
            check = kendalltau(y, z).statistic
        else:
            a, b = (rankdata(y), rankdata(z)) if metric == "spearman" else (y, z)
            a, b = a-a.mean(), b-b.mean()
            values = (b[perms] @ a) / (np.linalg.norm(a)*np.linalg.norm(b))
            check = np.corrcoef(a, b)[0, 1]
        assert abs(values[0]-check) < 1e-10
        result[metric] = float(values[0])
        result[metric+"_p"] = float(np.mean(abs(values) >= abs(values[0])-1e-12))
    return result
