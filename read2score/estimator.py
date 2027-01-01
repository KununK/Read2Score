"""Rasch readout and a scheduler that only requests outcomes for selected IDs."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import ceil
from numbers import Integral

import numpy as np
from scipy.special import expit

from .adapters import AgentAdapter, BenchmarkAdapter
from .profile import BenchmarkProfile
from .selector import Selector


def ability(y, b_selected, alpha=0.5, gamma=0.25) -> float:
    """Solve the strictly decreasing MAP score equation by 48 bisections."""
    y, b = np.asarray(y), np.asarray(b_selected, dtype=float)
    if y.ndim != 1 or y.shape != b.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected aligned vectors of binary outcomes and difficulties")
    if not np.isfinite(b).all() or not np.isfinite([alpha, gamma]).all() or gamma <= 0:
        raise ValueError("Use finite values and a positive regularization coefficient")
    if not y.size:
        return 0.0
    offsets = alpha * b
    lo, hi = -30.0, 30.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if np.sum(y - expit(mid - offsets)) > gamma * mid:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass(frozen=True)
class Estimate:
    score: float
    interval: tuple[float, float]
    theta: float
    task_ids: tuple[str, ...]


def estimate(profile: BenchmarkProfile, outcomes: Mapping[str, int],
             alpha=0.5, gamma=0.25) -> Estimate:
    """Integrate over all tasks. The curvature interval conditions on the profile."""
    ids = tuple(outcomes)
    positions = {key: i for i, key in enumerate(profile.task_ids)}
    if not ids or not positions.keys() >= outcomes.keys():
        raise ValueError("Supply a nonempty mapping of known IDs to binary outcomes")
    idx = [positions[key] for key in ids]
    if not profile.valid[idx].all():
        raise ValueError("An invalid reading cannot serve as an anchor")
    theta = ability([outcomes[key] for key in ids], profile.b[idx], alpha, gamma)
    offsets = alpha * profile.b
    p = expit(theta - offsets)
    width = 1.96 / np.sqrt(gamma + np.sum(p[idx] * (1 - p[idx])))
    bounds = tuple(float(expit(t - offsets).mean()) for t in (theta - width, theta + width))
    return Estimate(float(p.mean()), bounds, theta, ids)


class Read2ScoreEvaluator:
    """One shared wave, with optional adaptive routing after the entire wave returns."""

    def __init__(self, profile: BenchmarkProfile, k: int, mode: str = "static", *,
                 alpha=0.5, gamma=0.25, rho_core=0.75, lam=0.5):
        if mode not in ("static", "adaptive"):
            raise ValueError("Choose static or adaptive")
        if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= profile.valid.sum():
            raise ValueError("Budget must be a positive integer within the valid task count")
        if not 0 < rho_core <= 1 or gamma <= 0 or not np.isfinite([alpha, gamma, lam]).all():
            raise ValueError("Invalid core fraction, regularization or routing parameters")
        self.profile, self.k, self.mode = profile, int(k), mode
        self.alpha, self.gamma = alpha, gamma
        self.selector = Selector(profile, lam=lam)
        self._core = self.selector.core(k if mode == "static" else ceil(rho_core * k))
        self.shared = tuple(profile.task_ids[i] for i in self._core)

    def next_wave(self, outcomes: Mapping[str, int]) -> tuple[str, ...]:
        """Require complete waves, rejecting missing or off-route results."""
        if not outcomes:
            return self.shared
        if not outcomes.keys() >= set(self.shared):
            raise ValueError("The Shared Core is incomplete")
        first = [outcomes[key] for key in self.shared]
        theta = ability(first, self.profile.b[self._core], self.alpha, self.gamma)
        if len(self.shared) == self.k:
            route = self.shared
        else:
            indices = self.selector.route(self._core, theta, self.k, alpha=self.alpha)
            route = tuple(self.profile.task_ids[i] for i in indices)
        if outcomes.keys() == set(route):
            if not np.isin(list(outcomes.values()), (0, 1)).all():
                raise ValueError("Outcomes must be binary")
            return ()
        if len(outcomes) != len(self.shared):
            raise ValueError("Return either the Shared Core or the complete selected set")
        return route[len(self.shared):]

    def score(self, outcomes: Mapping[str, int]) -> Estimate:
        if self.next_wave(outcomes):
            raise ValueError("More selected tasks must be graded before scoring")
        return estimate(self.profile, outcomes, self.alpha, self.gamma)

    def evaluate(self, run_and_grade: Callable[[str], int] | AgentAdapter,
                 benchmark: BenchmarkAdapter | None = None) -> Estimate:
        """Run serial callbacks. For concurrent workers dispatch next_wave() externally."""
        if benchmark is not None:
            if not isinstance(run_and_grade, AgentAdapter):
                raise TypeError("A benchmark requires an AgentAdapter")
            def observe(key):
                return benchmark.grade(key, run_and_grade.run(key))
        else:
            if not callable(run_and_grade):
                raise TypeError("Supply a grading callback or both adapters")
            observe = run_and_grade
        outcomes = {key: observe(key) for key in self.shared}
        for key in self.next_wave(outcomes):
            outcomes[key] = observe(key)
        return estimate(self.profile, outcomes, self.alpha, self.gamma)
