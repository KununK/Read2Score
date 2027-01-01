"""Label-free task snapshots, frozen profiles and dual-view distances."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import cached_property
from pathlib import Path
from typing import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import rankdata

DOMAIN_WEIGHTS = (0.6, 0.2, 0.2)
VIEW_WEIGHT = 0.5


class TaskSpec(BaseModel):
    """Public input only. Put the full permitted reader snapshot in text."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    task_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    domain: str = ""
    subdomains: tuple[str, ...] = ()
    stats: tuple[float, ...] = ()


class ProfileItem(BaseModel):
    """The scheduler never needs task text, model replies or evaluation results."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    task_id: str = Field(min_length=1)
    b: float
    valid: bool
    domain: str = Field(min_length=1)
    subdomains: tuple[str, ...] = ()
    stats: tuple[float, ...] = Field(min_length=1)
    lexical: tuple[NonNegativeInt, ...] = ()

    @model_validator(mode="after")
    def check_prior(self) -> ProfileItem:
        if not self.valid and self.b != 0:
            raise ValueError("An invalid reading must have neutral difficulty")
        return self


def _logits(keys):
    """Convert sortable keys to empirical logits. Tied keys share the midrank."""
    n = len(keys)
    ordered = sorted(range(n), key=keys.__getitem__)
    b = np.zeros(n)
    start = 0
    while start < n:
        end = start + 1
        while end < n and keys[ordered[start]] == keys[ordered[end]]:
            end += 1
        h = (start + end) / (2 * n)
        b[ordered[start:end]] = math.log(h / (1 - h))
        start = end
    return b


def rank_difficulty(
    probabilities: Sequence[float | None], output_tokens: Sequence[int]
) -> np.ndarray:
    """Use a missing probability for invalid replies. Count all generated tokens."""
    b = np.zeros(len(probabilities))
    keys, valid = [], []
    for i, (p, tokens) in enumerate(zip(probabilities, output_tokens, strict=True)):
        if p is None:
            continue
        if not 0 <= p <= 1 or tokens < 0 or not math.isfinite(tokens):
            raise ValueError("Expected probabilities in [0, 1] and nonnegative token counts")
        keys.append((-p, tokens))
        valid.append(i)
    b[valid] = _logits(keys)
    return b


def _bags(texts):
    """Anonymous bags of unigrams and bigrams for lexical fallback."""
    vocabulary = {}
    bags = []
    for text in texts:
        words = re.findall(r"\w+", text.lower())
        terms = words + [a + " " + b for a, b in zip(words, words[1:])]
        ids = [vocabulary.setdefault(word, len(vocabulary)) for word in terms]
        bags.append(tuple(sorted(ids)))
    return bags


def _cosine(bags):
    """Cosine distance of sparse vectors with sublinear TF and smoothed IDF."""
    vocab, columns, weights, offsets = {}, [], [], [0]
    for row in bags:
        for term, count in Counter(row).items():
            columns.append(vocab.setdefault(term, len(vocab)))
            weights.append(1 + np.log(count))
        offsets.append(len(columns))
    x = csr_matrix((weights, columns, offsets), shape=(len(bags), len(vocab)))
    if columns:
        x = x.multiply(1 + np.log((1 + len(bags)) / (1 + np.bincount(columns))))
        norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        x = x.multiply(1 / np.maximum(norm[:, None], 1e-12))
    distance = np.maximum(0.0, 1 - (x @ x.T).toarray())
    np.fill_diagonal(distance, 0.0)
    return distance


def _subdomain_distance(items):
    sets = [frozenset(item.subdomains) for item in items]
    groups = list(dict.fromkeys(sets))
    lookup = {key: i for i, key in enumerate(groups)}
    ids = np.array([lookup[key] for key in sets])
    distances = np.zeros((len(groups), len(groups)))
    for i, left in enumerate(groups):
        for j in range(i):
            right = groups[j]
            distances[i, j] = distances[j, i] = 1 - len(left & right) / len(left | right)
    result = distances[np.ix_(ids, ids)]
    if not all(sets):
        absent = np.array([not tags for tags in sets])
        mask = absent[:, None] | absent
        lexical = _cosine([item.lexical for item in items])
        result[mask] = lexical[mask]
    return result


def _readonly(values):
    array = np.asarray(values)
    array.setflags(write=False)
    return array


class BenchmarkProfile(BaseModel):
    """A portable profile in canonical task order, with lazily computed distances."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    tasks: tuple[ProfileItem, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_tasks(self) -> BenchmarkProfile:
        if len(set(self.task_ids)) != len(self.tasks):
            raise ValueError("Task IDs must be unique")
        if len({len(item.stats) for item in self.tasks}) != 1:
            raise ValueError("All tasks must have the same number of structure features")
        return self

    @classmethod
    def from_builtin(cls, name: str) -> BenchmarkProfile:
        if name not in list_profiles():
            raise ValueError(f"Unknown profile {name!r}. Choose from {', '.join(list_profiles())}")
        return cls.model_validate_json(_profile_dir().joinpath(name + ".json").read_bytes())

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkProfile:
        return cls.model_validate_json(Path(path).read_bytes())

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(exclude_defaults=True) + "\n", encoding="utf-8")

    @classmethod
    def from_tasks(
        cls,
        tasks: Sequence[TaskSpec],
        probabilities: Sequence[float | None],
        output_tokens: Sequence[int],
        name: str = "custom",
    ) -> BenchmarkProfile:
        if not tasks or len(probabilities) != len(tasks):
            raise ValueError("Supply a probability or None for each task")
        b = rank_difficulty(probabilities, output_tokens)
        domains = [task.domain for task in tasks]
        lexical = not all(task.subdomains for task in tasks)
        bags = _bags(task.text for task in tasks) if lexical or not all(domains) else None
        if not all(domains):
            from .selector import medoids

            _, labels = medoids(_cosine(bags), round(math.sqrt(len(tasks))))
            domains = [d or f"topic-{i}" for d, i in zip(domains, labels)]
        items = [
            ProfileItem(
                task_id=task.task_id,
                b=b[i],
                valid=probabilities[i] is not None,
                domain=domains[i],
                subdomains=task.subdomains,
                stats=task.stats or (len(task.text), 1, int("```" in task.text)),
                lexical=bags[i] if lexical else (),
            )
            for i, task in enumerate(tasks)
        ]
        return cls(name=name, tasks=tuple(items))

    def subset(self, task_ids: Sequence[str]) -> BenchmarkProfile:
        """Recompute ranks for a subset, retaining the original domain assignments."""
        by_id = {item.task_id: item for item in self.tasks}
        chosen = [by_id[task_id] for task_id in task_ids]
        ranks = iter(_logits([item.b for item in chosen if item.valid]))
        return BenchmarkProfile(
            name=self.name,
            tasks=tuple(
                item.model_copy(update={"b": float(next(ranks))}) if item.valid else item
                for item in chosen
            ),
        )

    def __len__(self):
        return len(self.tasks)

    @cached_property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(item.task_id for item in self.tasks)

    @cached_property
    def b(self) -> np.ndarray:
        return _readonly([item.b for item in self.tasks])

    @cached_property
    def valid(self) -> np.ndarray:
        return _readonly([item.valid for item in self.tasks])

    @cached_property
    def domains(self) -> np.ndarray:
        return _readonly([item.domain for item in self.tasks])

    @cached_property
    def domain_distance(self) -> np.ndarray:
        category, tags, structure = DOMAIN_WEIGHTS
        stats = np.array([item.stats for item in self.tasks])
        q = (rankdata(stats, axis=0) - 0.5) / len(self)
        return _readonly(
            category * (self.domains[:, None] != self.domains)
            + tags * _subdomain_distance(self.tasks)
            + structure * cdist(q, q, "cityblock") / q.shape[1]
        )

    @cached_property
    def dist(self) -> np.ndarray:
        """Combine domain distance with the absolute difference in difficulty quantiles."""
        h = expit(self.b)
        return _readonly(
            VIEW_WEIGHT * self.domain_distance + (1 - VIEW_WEIGHT) * abs(h[:, None] - h)
        )


def _profile_dir() -> Path:
    root = Path(__file__).resolve().parent
    installed = root / "profiles"
    return installed if installed.is_dir() else root.parent / "profiles"


def list_profiles() -> tuple[str, ...]:
    return tuple(sorted(p.name[:-5] for p in _profile_dir().iterdir() if p.name.endswith(".json")))


def from_builtin(name: str) -> BenchmarkProfile:
    return BenchmarkProfile.from_builtin(name)
