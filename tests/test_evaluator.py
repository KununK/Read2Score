"""Exercise both callback styles, the budget boundary and Rasch readout."""

import numpy as np
import pytest
from scipy.special import expit

from read2score import (
    BenchmarkProfile, CallbackAgent, CallbackBenchmark, Read2ScoreEvaluator,
    TaskSpec, ability, estimate, from_builtin,
)


@pytest.mark.parametrize("m", [0, 1, 6, 7])
def test_map(m):
    y = np.arange(7) < m
    b = np.linspace(-5, 5, 7)
    theta = ability(y, b)
    assert np.isfinite(theta)
    assert m - expit(theta - 0.5 * b).sum() == pytest.approx(0.25 * theta, abs=1e-11)


def test_unread_tasks_retained_in_integration():
    items = [TaskSpec(task_id=i, text="sample") for i in "abc"]
    p = BenchmarkProfile.from_tasks(items, [None, 0.7, 0.2], [10] * 3)
    s = estimate(p, {"b": 1})
    assert s.score == pytest.approx(expit(s.theta - p.b / 2).mean())
    assert s.interval[0] < s.score < s.interval[1]
    with pytest.raises(ValueError):
        estimate(p, {"a": 1})
    for bad in [0, -1, 3, True, 0.6]:
        with pytest.raises(ValueError):
            Read2ScoreEvaluator(p, bad)


def test_adaptive_validation_and_callback_barrier():
    e = Read2ScoreEvaluator(from_builtin("tau_bench_airline"), 10, "adaptive")
    first = dict.fromkeys(e.shared, 1)
    assert len(first) == 8
    second = e.next_wave(first)
    assert len(second) == 2
    complete = first | dict.fromkeys(second, 0)
    for bad in (first, {}, {second[0]: 1}, first | {"unknown": 0},
                {**complete, second[1]: 2}):
        with pytest.raises(ValueError):
            e.score(bad)
    agent = CallbackAgent(complete.__getitem__)
    benchmark = CallbackBenchmark(lambda: (), lambda _, value: value)
    assert e.evaluate(agent, benchmark) == e.evaluate(complete.__getitem__) == e.score(complete)
    assert e.score(dict(reversed(complete.items()))).score == pytest.approx(e.score(complete).score)
    assert Read2ScoreEvaluator(e.profile, 3, "adaptive").evaluate(lambda _: 0).score > 0
