"""Check every ordered sample and both published metrics on all benchmark budgets."""

from collections import defaultdict
from importlib import import_module

import numpy as np
import pytest

from reproduction.replay import BUDGETS, MODES, metrics, records, replay

# Tables 1, 2 and 8–10. Each mode reports MAE (pp) and Kendall tau-b.
SCORES = {
    "swebench_verified": {
        20: (4.33, .860, 7.42, .823),
        40: (4.27, .863, 3.63, .860),
        60: (3.41, .890, 3.30, .864),
    },
    "terminal_bench_2": {
        4: (10.05, .503, 10.69, .499),
        9: (10.68, .717, 5.59, .762),
        13: (6.16, .721, 6.74, .731),
        18: (5.20, .769, 6.33, .767),
    },
    "bfcl_v4": {
        10: (8.87, .741, 6.38, .786),
        20: (5.80, .807, 5.19, .780),
        40: (3.92, .862, 4.21, .858),
        80: (2.60, .917, 3.30, .898),
        120: (2.10, .934, 2.36, .924),
    },
    "gaia_validation": {
        8: (8.73, .525, 8.17, .665),
        16: (7.97, .616, 5.80, .700),
        20: (5.68, .737, 7.90, .609),
        33: (5.60, .773, 4.57, .824),
    },
    "tau_bench_airline": {
        5: (12.94, .628, 13.87, .666),
        10: (8.31, .667, 9.43, .621),
        15: (7.23, .728, 7.08, .717),
        20: (4.83, .798, 6.85, .725),
    },
    "core_bench_hard": {
        5: (10.11, .574, 9.48, .605),
        9: (6.42, .677, 7.09, .649),
        14: (6.88, .788, 7.12, .722),
    },
    "held_out_tasks": {
        20: (5.48, .845, 4.57, .831),
        40: (3.17, .856, 4.02, .840),
        60: (3.09, .911, 3.37, .882),
    },
    "step_budget_shift": {
        10: (5.05, .951, 4.90, .976),
        15: (7.61, .951, 5.43, .976),
        20: (10.38, 1.000, 4.47, .976),
        30: (5.65, .976, 3.76, 1.000),
    },
    "trajectory_cohort": {
        20: (4.76, .846, 7.75, .785),
        40: (4.76, .872, 4.10, .844),
        60: (3.33, .904, 3.41, .860),
    },
}


@pytest.mark.parametrize("cohort,k", [(c, k) for c in BUDGETS for k in BUDGETS[c]])
def test_paper(cohort, k):
    # replay also checks unrounded reference metrics on all appendix budgets.
    values = []
    for mode in MODES:
        truth, estimates, selected = replay(cohort, k, mode)
        assert selected.shape == (len(truth), k)
        assert np.isfinite(estimates).all()
        mae, tau = metrics(truth, estimates)
        values.extend((round(mae, 2), round(tau, 3)))
    assert tuple(values) == SCORES[cohort][k]


runtime = import_module("reproduction.03_runtime_cost_audit.run")


# Table 11, in ascending budget order. Each row gives Static and Adaptive
# minutes, speedups and first-system net savings in percent.
TIMING = {
    "step_budget_shift": [
        (8.9, 12.7, 6.0, 4.2, 57.4, 50.4),
        (10.9, 15.6, 4.9, 3.4, 53.7, 45.0),
        (13.8, 17.0, 3.9, 3.1, 48.2, 42.3),
        (21.5, 25.6, 2.5, 2.1, 33.9, 26.1),
    ],
    "terminal_bench_2": [
        (26.0, 35.8, 6.6, 4.8, 74.8, 69.1),
        (20.1, 47.1, 8.6, 3.7, 78.2, 62.5),
        (24.1, 44.4, 7.1, 3.9, 75.9, 64.1),
        (35.0, 51.0, 4.9, 3.4, 69.5, 60.2),
    ],
    "bfcl_v4": [
        (5.1, 7.6, 37.3, 25.1, 57.3, 56.0),
        (8.0, 9.7, 23.7, 19.5, 55.8, 54.9),
        (12.5, 15.0, 15.2, 12.6, 53.4, 52.1),
        (19.4, 23.6, 9.8, 8.0, 49.8, 47.6),
        (29.6, 31.7, 6.4, 6.0, 44.4, 43.3),
    ],
}

# Table 12. Each pair gives Static and Adaptive per-system USD charges,
# net time savings and net cost savings after one profiling pass.
BILLING = {
    "gaia_validation": [
        (25.85, 32.21, 79.8, 75.3, 96.0, 95.0),
        (61.37, 49.25, 81.1, 78.7, 90.6, 92.4),
        (70.99, 79.17, 82.3, 73.3, 89.1, 87.9),
        (156.16, 134.92, 71.0, 68.5, 76.1, 79.3),
    ],
    "tau_bench_airline": [
        (9.36, 9.37, 62.0, 47.2, 90.2, 90.2),
        (19.01, 17.03, 53.4, 44.4, 80.3, 82.3),
        (33.18, 30.56, 39.7, 29.1, 65.7, 68.4),
        (40.41, 41.63, 34.7, 19.0, 58.3, 57.0),
    ],
    "core_bench_hard": [
        (12.07, 13.27, 77.0, 69.4, 87.6, 86.4),
        (21.99, 23.28, 57.3, 44.9, 77.5, 76.2),
        (32.79, 32.57, 48.6, 28.8, 66.5, 66.7),
    ],
}


def test_complete_meter_coverage():
    def count(table, field):
        return sum(len(row) for c in table for row in runtime.load_meter(c, field).values())

    assert count(TIMING | BILLING, "seconds") == 43_331
    assert count(BILLING, "usd") == 2_980
    assert sum(map(len, (TIMING | BILLING).values())) == 24


@pytest.mark.parametrize("cohort", TIMING | BILLING)
def test_published_replay(cohort):
    plans = defaultdict(list)
    for row in records("schedules"):
        if row["cohort"] == cohort:
            plans[int(row["k"]), row["method"]].append(row)
    config = next(r for r in records("profiling") if r["cohort"] == cohort)
    times = runtime.load_meter(cohort, "seconds")
    full = np.mean([runtime.fifo(t) for t in times.values()]) / 60
    costs = runtime.load_meter(cohort, "usd") if cohort in BILLING else {}
    expected = (TIMING | BILLING)[cohort]
    for k, target in zip(BUDGETS[cohort], expected, strict=True):
        for i, mode in enumerate(MODES):
            rows = plans[k, f"Read2Score-{mode.title()}"]
            minutes, price = runtime.replay_budget(rows, k, times, costs)
            saving = runtime.percent(1 - (minutes + float(config["seconds"]) / 60) / full)
            if cohort in TIMING:
                # Each individual replay is also checked at full precision in replay_budget.
                assert minutes == pytest.approx(target[i], abs=.1)
                assert round(full / minutes, 1) == target[i + 2]
                assert saving == f"{target[i + 4]:.1f}%"
            else:
                full_usd = np.mean([bill.sum() for bill in costs.values()])
                assert round(price, 2) == target[i]
                assert saving == f"{target[i + 2]:.1f}%"
                net = runtime.percent(1 - (price + float(config["usd"])) / full_usd)
                assert net == f"{target[i + 4]:.1f}%"


def test_table_13_adaptive_tiers():
    # Routed and full subset ratios by score tier, then fleet compute speedup.
    expected = {
        "step_budget_shift": (1.46, 1.23, .65, 1.13, .91, .81, 11.21),
        "terminal_bench_2": (1.77, 1.47, .72, 1.00, .96, .89, 10.71),
        "bfcl_v4": (1.01, .81, .73, .96, .89, .90, 10.97),
    }
    actual = runtime.tiers()
    assert actual.keys() == expected.keys()
    for cohort, target in expected.items():
        assert tuple(round(x, 2) for x in actual[cohort]) == target
