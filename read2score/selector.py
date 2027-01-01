"""Deterministic domain quotas, Shared Core selection and Adaptive Routing."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.special import expit

if TYPE_CHECKING:
    from .profile import BenchmarkProfile


def _check_budget(k, available):
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= available:
        raise ValueError(f"Expected an integer budget from 1 to {available}")


def medoids(distance: np.ndarray, k: int, valid: np.ndarray | None = None):
    """BUILD followed by at most 40 within-cluster updates, without global swaps.

    Invalid tasks contribute to cluster loss but cannot serve as medoids.
    Candidate ties go to the earliest row. Assignment ties follow medoid order.
    """
    n = len(distance)
    valid = np.ones(n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    _check_budget(k, valid.sum())
    chosen = np.empty(k, dtype=int)
    eligible = valid.copy()
    nearest = np.full(n, np.inf)
    for j in range(k):
        candidates = np.flatnonzero(eligible)
        loss = np.minimum(distance[candidates], nearest).sum(axis=1)
        index = candidates[loss.argmin()]
        chosen[j] = index
        eligible[index] = False
        nearest = np.minimum(nearest, distance[index])

    def assign():
        labels = distance[:, chosen].argmin(axis=1)
        labels[chosen] = np.arange(k)
        return labels

    for _ in range(40):
        labels = assign()
        updated = chosen.copy()
        for j in range(k):
            cell = np.flatnonzero(labels == j)
            candidates = cell[valid[cell]]
            loss = distance[np.ix_(candidates, cell)].sum(axis=1)
            updated[j] = candidates[loss.argmin()]
        if np.array_equal(updated, chosen):
            return chosen, labels
        chosen = updated
    return chosen, assign()


class Selector:
    """Select by canonical row index. Convert to public IDs via profile.task_ids."""

    def __init__(self, profile: BenchmarkProfile, lam: float = 0.5):
        if lam < 0 or not np.isfinite(lam):
            raise ValueError("Diversity weight must be finite and nonnegative")
        self.profile = profile
        self.lam = lam
        _, self._groups, self._sizes = np.unique(
            profile.domains, return_inverse=True, return_counts=True
        )
        self._cells = [np.flatnonzero(self._groups == g) for g in range(len(self._sizes))]
        self._capacity = np.array([profile.valid[cell].sum() for cell in self._cells])
        self._cores: dict[int, np.ndarray] = {}

    def _quota(self, k: int) -> np.ndarray:
        """Largest remainders with valid-capacity limits and lexicographic ties."""
        target = self._sizes * k / len(self.profile)
        counts = np.zeros_like(self._sizes)
        for _ in range(k):
            deficit = np.where(counts < self._capacity, target - counts, -np.inf)
            counts[deficit.argmax()] += 1
        return counts

    def core(self, k: int) -> np.ndarray:
        """Allocate k shared tasks across domains, then select local medoids."""
        _check_budget(k, self._capacity.sum())
        if k not in self._cores:
            selected = []
            for cell, count in zip(self._cells, self._quota(k)):
                if count:
                    indices, _ = medoids(
                        self.profile.dist[np.ix_(cell, cell)], count, self.profile.valid[cell]
                    )
                    selected.extend(cell[indices])
            self._cores[k] = np.array(selected)
        return self._cores[k].copy()

    def route(
        self, shared: Sequence[int], theta: float, k: int, alpha: float = 0.5
    ) -> np.ndarray:
        """Return all k indices, keeping the supplied core first and in order.

        Only the new tasks count toward each domain's second-wave cap. Relax
        the cap when no domain with a remaining candidate has quota left.
        """
        _check_budget(k, self._capacity.sum())
        if not np.isfinite(theta) or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected finite ability and a finite nonnegative slope")
        profile = self.profile
        core = np.asarray(shared)
        if core.ndim != 1 or not 1 <= core.size <= k or core.dtype.kind not in "iu":
            raise ValueError("Expected a nonempty core of integer indices within budget")
        if np.any(core < 0) or np.any(core >= len(profile)):
            raise ValueError("Core index out of range")
        if len(np.unique(core)) != len(core) or not profile.valid[core].all():
            raise ValueError("Only unique, valid tasks can appear in the core")
        selected = core.tolist()
        p = expit(theta - alpha * profile.b)
        information = 4 * p * (1 - p)
        available = profile.valid.copy()
        available[core] = False
        remaining = np.ceil((k - len(core)) * self._sizes / len(profile)).astype(int)
        nearest = profile.dist[core].min(axis=0)
        while len(selected) < k:
            eligible = available & (remaining[self._groups] > 0)
            if not eligible.any():
                eligible = available
            score = information + self.lam * nearest
            j = np.where(eligible, score, -np.inf).argmax()
            remaining[self._groups[j]] -= 1
            selected.append(j)
            available[j] = False
            nearest = np.minimum(nearest, profile.dist[j])
        return np.asarray(selected)
