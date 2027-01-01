"""Unit checks for empirical logits, dual-view distances and deterministic routing."""

import numpy as np
import pytest
from scipy.special import expit

from read2score.profile import BenchmarkProfile, TaskSpec, from_builtin, list_profiles, rank_difficulty
from read2score.selector import Selector, medoids


def make_profile(domains, probabilities):
    tasks = [
        TaskSpec(task_id=str(i), text="Read only", domain=domain, subdomains=("docs",))
        for i, domain in enumerate(domains)
    ]
    return BenchmarkProfile.from_tasks(tasks, probabilities, [1] * len(tasks))


def test_midrank_counts_only_valid_readings():
    b = rank_difficulty([0.2, 0.8, 0.8, None, 0.8], [2, 5, 3, 7, 3])
    assert b[3] == 0
    np.testing.assert_allclose(expit(b), [0.875, 0.625, 0.25, 0.5, 0.25])
    np.testing.assert_equal(rank_difficulty([None], [0]), [0])
    with pytest.raises(ValueError):
        rank_difficulty([1.1], [0])


def test_distances_and_round_trip(tmp_path):
    profile = BenchmarkProfile.from_tasks(
        [
            TaskSpec(task_id="a", text="Read", domain="a", subdomains=("x",), stats=(3, 1)),
            TaskSpec(task_id="b", text="Read more", domain="b", subdomains=("x", "y"), stats=(1, 1)),
        ],
        [1.0, 0.0],
        [10, 10],
    )
    expected = 0.6 + 0.2 * 0.5 + 0.2 * 0.25
    assert profile.domain_distance[0, 1] == pytest.approx(expected)
    assert profile.dist[0, 1] == pytest.approx((expected + 0.5) / 2)
    path = tmp_path / "custom.json"
    profile.save(path)
    assert "Read more" not in path.read_text(encoding="utf-8")
    restored = BenchmarkProfile.load(path)
    np.testing.assert_array_equal(restored.dist, profile.dist)
    with pytest.raises(ValueError):
        restored.dist[0, 1] = 0


def test_topic_and_lexical_fallback():
    tasks = [TaskSpec(task_id=str(i), text=t) for i, t in enumerate(["red", "red", "blue"])]
    p = BenchmarkProfile.from_tasks(tasks, [0.5] * 3, [1] * 3)
    assert p.domains[0] == p.domains[1] != p.domains[2]
    assert p.dist[0, 1] == pytest.approx(0.0)
    assert p.dist[0, 2] > 0.4
    with pytest.raises(ValueError):
        BenchmarkProfile.from_tasks(tasks * 2, [0.5] * 6, [1] * 6)


def test_determinism_and_quota_ties():
    sel = Selector(make_profile("bbaa", [0.5] * 4))
    assert sel.core(1).tolist() == [2]
    assert sel.core(3).tolist() == [2, 3, 0]
    ids = sel.core(2)
    ids[:] = 0
    assert sel.core(2).tolist() == [2, 0]
    chosen, labels = medoids(np.zeros((4, 4)), 2)
    assert chosen.tolist() == [0, 1]
    assert labels.tolist() == [0, 1, 0, 0]


def test_invalid_rows_and_routing_cap_relaxation():
    sel = Selector(make_profile("aaabbb", [None, None, None, 0.5, 0.5, 0.5]))
    assert sel.core(1).tolist() == [3]
    # Only one domain has valid tasks, so the second routed slot must relax the cap.
    assert sel.route([3], theta=0, k=3).tolist() == [3, 4, 5]
    with pytest.raises(ValueError):
        sel.core(4)
    for invalid in ([0], [3, 3], [-1], []):
        with pytest.raises(ValueError):
            sel.route(invalid, theta=0, k=3)


def test_routing_tracks_ability_and_preserves_core():
    sel = Selector(make_profile("aaaaa", [1, 0.75, 0.5, 0.25, 0]), lam=0)
    assert sel.route([2], theta=-1, k=2).tolist() == [2, 0]
    assert sel.route([2], theta=1, k=2).tolist() == [2, 4]


def test_builtin_profiles_are_portable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    names = list_profiles()
    assert len(names) == 6
    for name in names:
        p = from_builtin(name)
        assert name == p.name
        assert np.all(p.b[~p.valid] == 0)
        np.testing.assert_allclose(p.dist, p.dist.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(p.dist), 0, atol=1e-12)
        assert np.all((0 <= p.dist) & (p.dist <= 1))
    with pytest.raises(ValueError):
        from_builtin("../arbitrary")
