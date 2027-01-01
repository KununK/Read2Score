"""Replay eight-worker queues and compute time and USD break-even counts."""

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import heapq
from math import ceil
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reproduction.replay import BUDGETS, DATA, outcomes, records, replay

METHODS = ("Read2Score-Static", "Read2Score-Adaptive", "gp-IRT", "Fluid-IRT-CAT")


def fifo(times):
    """Submit in the given order to the first worker that becomes available."""
    workers = [0.0] * 8
    for t in times:
        heapq.heapreplace(workers, workers[0] + t)
    return max(workers)


def load_meter(cohort, field):
    rows = np.loadtxt(DATA / f"{cohort}_{field}.csv", delimiter=",")
    assert np.isfinite(rows).all() and np.min(rows[:, 1:]) >= 0
    return {int(row[0]): row[1:] for row in rows}


def schedule(row):
    """Canonical order inside each parallel wave, one barrier between waves."""
    k, i, method = int(row["k"]), int(row["index"]), row["method"]
    if method == "Fluid-IRT-CAT":
        return [[int(t)] for t in row["history_indices"].split()]
    if method == "gp-IRT":
        return [list(map(int, row["history_indices"].split()))]
    mode = method.split("-")[1].lower()
    selected = replay(row["cohort"], k, mode)[2][i]
    if mode == "static":
        return [sorted(selected)]
    split = ceil(0.75 * k)
    return [sorted(selected[:split]), sorted(selected[split:])]


def break_even(full, subset, history=20):
    """First integer M with history * full + M * subset <= M * full."""
    if subset >= full:
        return "never"
    return ceil(history * full / (full - subset))


def replay_budget(entries, k, times, costs):
    """Replay one budget and validate each system before averaging."""
    assert sorted(int(r["index"]) for r in entries) == sorted(times)
    span, price = [], []
    for row in entries:
        i, waves = int(row["index"]), schedule(row)
        ids = [t for wave in waves for t in wave]
        assert len(ids) == len(set(ids)) == k
        duration = sum(fifo(times[i][w]) for w in waves) + float(row["route_ms"]) / 1000
        span.append(duration / 60)
        np.testing.assert_allclose(span[-1], float(row["minutes"]), rtol=1e-8)
        if costs:
            price.append(costs[i][ids].sum())
            np.testing.assert_allclose(price[-1], float(row["usd"]), rtol=1e-8)
    minutes = np.mean(span)
    return minutes, np.mean(price) if price else None


def percent(fraction):
    """Format the paper's one-decimal percentages from hundredths of a point."""
    points = Decimal(f"{100 * fraction:.2f}")
    return f"{points.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def audit(config, plans):
    cohort = config["cohort"]
    times = load_meter(cohort, "seconds")
    costs = load_meter(cohort, "usd") if config["usd"] else {}
    full = np.mean([fifo(x) for x in times.values()]) / 60
    full_usd = np.mean([x.sum() for x in costs.values()]) if costs else None
    print(f"\n{cohort} ({len(times)} systems)  Full {full:.2f} min", end="")
    if costs:
        print(f" / USD {full_usd:.2f}", end="")
    print("\n  K Method                    min Speedup    USD    First system* or break-even**")
    for k in BUDGETS[cohort]:
        for method in METHODS:
            entries = plans[cohort, k, method]
            minutes, price = replay_budget(entries, k, times, costs)
            usd = f"{price:7.2f}" if price is not None else "      -"
            if method in METHODS[:2]:
                time_gain = 1 - (minutes + float(config["seconds"]) / 60) / full
                extra = f"{percent(time_gain):>7} time"
                if costs:
                    money_gain = 1 - (price + float(config["usd"])) / full_usd
                    extra += f" {percent(money_gain):>7} cost"
            else:
                extra = f"time {break_even(full, minutes)} / {break_even(full, minutes, 50)}"
                if costs:
                    extra += f" {break_even(full_usd, price)} (cost)"
            print(f"{k:3} {method:21} {minutes:7.2f} {full / minutes:6.2f}x {usd}  {extra}")


def tiers():
    """Table 13 averages per-system ratios within full-score terciles."""
    results = {}
    for cohort, k in [("step_budget_shift", 10), ("terminal_bench_2", 9), ("bfcl_v4", 80)]:
        y = outcomes(cohort).mean(1)
        tier = np.searchsorted(np.quantile(y, [1/3, 2/3]), y)
        timing = load_meter(cohort, "seconds")
        selection = replay(cohort, k, "adaptive")[2]
        ratios, speedups = defaultdict(list), []
        for i, t in timing.items():
            chosen = t[selection[i]]
            ratios[tier[i]].append((chosen[ceil(.75*k):].mean() / t.mean(), chosen.mean() / t.mean()))
            speedups.append(t.sum() / chosen.sum())
        values = np.array([np.mean(ratios[g], axis=0) for g in (2, 1, 0)]).T
        results[cohort] = (*values.flat, np.mean(speedups))
    return results


def main():
    plans = defaultdict(list)
    for row in records("schedules"):
        plans[row["cohort"], int(row["k"]), row["method"]].append(row)
    print("* Net savings include a single profile. ** Time charges 20 / 50 prior runs. Cost charges 20.")
    for config in records("profiling"):
        audit(config, plans)
    print("\nTable 13 | routed and all selected ratios (top, mid, entry) | compute speedup")
    for cohort, values in tiers().items():
        print(f"{cohort:20}", *(f"{v:.2f}" for v in values[:-1]), f"{values[-1]:.2f}x")


if __name__ == "__main__":
    main()
