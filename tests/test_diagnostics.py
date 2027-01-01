"""Check the AUROCs in Tables 5 and 16 against the archived observations."""

from importlib import import_module

import numpy as np
import pytest

from reproduction.replay import DATA, outcomes, profile, records

limits = import_module("reproduction.01_pre_execution_limits.run")
ablations = import_module("reproduction.04_ablations.run")


def pairwise_auc(y, signal):
    """Compute concordance directly, counting a tied pair as half a win."""
    positive = signal[y == 1, None]
    negative = signal[y == 0]
    return (positive > negative).mean() + .5 * (positive == negative).mean()


def test_swe_transfer():
    tasks = profile("step_budget_shift")
    y = outcomes("step_budget_shift")
    prob = np.genfromtxt(DATA / "self_assessment.csv", delimiter=",")
    np.testing.assert_array_equal(tasks.valid, np.isfinite(prob[0]))
    # Tying the two failed reads gives the same AUROCs as either token order.
    first, second = np.flatnonzero(~tasks.valid)
    np.testing.assert_array_equal(y[:, first], y[:, second])
    shared = np.where(tasks.valid, -tasks.b, -np.inf)
    rows = list(limits.self_assessments())
    # Table 5 places the two smallest models in descending size order.
    for row, i in zip(rows, [0, 1, 2, 3, 4, 6, 5], strict=True):
        _, actual, mean, overall, own, transfer = row
        assert actual == y[i].mean()
        assert overall == np.nan_to_num(prob[i]).mean()
        if np.isfinite(prob[i]).any():
            assert mean == pytest.approx(np.nanmean(prob[i]), abs=1e-14)
        else:
            assert mean is None
        if own is not None:
            assert own == pytest.approx(pairwise_auc(y[i], np.nan_to_num(prob[i])), abs=1e-14)
        assert transfer == pytest.approx(pairwise_auc(y[i], shared), abs=1e-14)
    assert [round(r[-2], 3) if r[-2] is not None else None for r in rows] == [
        .769, .638, .807, .769, .575, None, None,
    ]
    assert [round(r[-1], 3) for r in rows] == [.766, .772, .814, .781, .822, .684, .515]
    assert np.all(tasks.b[~tasks.valid] == 0)


def test_math_aurocs(capsys):
    limits.diagnostics()
    lines = capsys.readouterr().out.split("MATH-500")[1].splitlines()[1:]
    assert [line.split()[3] for line in lines] == ["0.690", "0.337", "0.490", "0.562"]
    assert lines[-1].split()[-1] == "0.489"


def test_visibility_aurocs():
    _, scores = ablations.reader_aurocs()
    assert {key: round(v, 3) if v is not None else None for key, v in scores.items()} == {
        ("terminal_bench_2", "L0"): .507,
        ("terminal_bench_2", "L1"): .675,
        ("terminal_bench_2", "L2"): .699,
        ("bfcl_v4", "L0"): .486,
        ("bfcl_v4", "L0-Think"): .549,
        ("bfcl_v4", "L1"): .534,
        ("bfcl_v4", "L2"): .644,
        ("tau_bench_airline", "L1"): None,
        ("tau_bench_airline", "L2"): .674,
    }
    # The original reader records identify these four truncated completions.
    failures = {
        "L0-Think": ["multi_turn_miss_param_176", "multi_turn_long_context_91"],
        "L1": ["multi_turn_miss_func_174", "multi_turn_miss_param_171"],
    }
    tasks = profile("bfcl_v4")
    y = outcomes("bfcl_v4")
    for row in records("reader_ranks"):
        tier = row["reader"]
        if row["cohort"] != "bfcl_v4" or tier not in failures:
            continue
        ranks = np.fromstring(row["twice_rank"], sep=" ")
        invalid = np.isin(tasks.task_ids, failures[tier])
        assert invalid.sum() == 2
        signal = np.where(invalid, -np.inf, -ranks)
        direct = [pairwise_auc(labels, signal) for labels in y if labels.min() != labels.max()]
        assert scores["bfcl_v4", tier] == pytest.approx(np.mean(direct), abs=1e-14)


def test_ambiguous_visibility_midrank():
    # One valid read and one failed read share the central rank.
    with pytest.raises(ValueError, match="uniquely"):
        ablations.visibility_difficulty(np.array([2, 5, 5, 8]), valid=3)


def test_reader_and_harness_comparisons():
    # Table 14, all 67 systems and the top 25.
    readers, _ = ablations.reader_aurocs()
    pairs = {
        "GPT-6.3-Astra": (.822, .845), "qwen4-max": (.790, .772),
        "DeepSeek-Flash (OpenHands)": (.784, .809), "qwen4-35b-a3b": (.756, .739),
        "qwen3.8-flash": (.743, .730), "GPT-6-Luna": (.740, .701),
        "glm-5.4": (.733, .726), "Qwen3.8-27B (thinking on)": (.729, .702),
        "Qwen3.8-27B (thinking off)": (.659, .644), "DeepSeek-Flash (thinking off)": (.653, .622),
        "deepseek-v4-pro": (.599, .579), "Qwen3-14B (thinking on)": (.540, .489),
        "Qwen3-Coder-30B": (.497, .496), "Ensemble": (.835, .835),
    }
    for reader, pair in pairs.items():
        assert tuple(round(x, 3) for x in readers["reader_subset", reader]) == pair

    # Table 15, three adaptive budgets followed by Static at K = 20.
    mae = {(r["reader"], r["mode"], int(r["k"])): float(r["mae"]) for r in records("harnesses")}
    for name, expected in {
        "OpenHands": (6.80, 3.57, 4.13, 5.00),
        "Minimal-Bash": (4.75, 3.46, 3.14, 5.55),
        "Tree-File-2Call": (8.38, 4.05, 3.26, 4.46),
    }.items():
        values = [mae[name, "Adaptive", k] for k in (15, 30, 45)] + [mae[name, "Static", 20]]
        assert tuple(round(x, 2) for x in values) == expected


def test_visibility_scores():
    # Table 16, low and higher budgets for Static, then Adaptive.
    budgets = {"terminal_bench_2": (9, 18), "bfcl_v4": (10, 80), "tau_bench_airline": (5, 20)}
    expected = {
        ("terminal_bench_2", "L0"): (11.93, .729, 5.06, .823, 10.55, .634, 4.45, .833),
        ("terminal_bench_2", "L1"): (7.40, .760, 5.94, .792, 7.59, .632, 5.53, .766),
        ("terminal_bench_2", "L2"): (10.68, .717, 5.20, .769, 5.59, .762, 6.33, .767),
        ("bfcl_v4", "L0"): (9.48, .773, 3.52, .882, 9.85, .762, 4.20, .883),
        ("bfcl_v4", "L0-Think"): (9.27, .792, 3.61, .910, 6.66, .758, 2.88, .904),
        ("bfcl_v4", "L1"): (8.28, .784, 2.40, .920, 10.85, .818, 3.54, .923),
        ("bfcl_v4", "L2"): (8.87, .741, 2.60, .917, 6.38, .786, 3.30, .898),
        ("tau_bench_airline", "L1"): (19.33, .495, 8.72, .684, 16.96, .491, 8.32, .672),
        ("tau_bench_airline", "L2"): (12.94, .628, 4.83, .798, 13.87, .666, 6.85, .725),
    }
    scores = {
        (r["cohort"], r["visibility"], r["mode"], int(r["k"])):
            (round(float(r["mae"]), 2), round(float(r["tau"]), 3))
        for r in records("visibility")
    }
    for (cohort, tier), target in expected.items():
        actual = tuple(value for mode in ("Static", "Adaptive") for k in budgets[cohort]
                       for value in scores[cohort, tier, mode, k])
        assert actual == target
