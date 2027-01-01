"""Check that the public profiles, numerical replay and printed tables agree."""

from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pytest
from scipy.stats import rankdata

from reproduction.replay import BUDGETS, MODES, replay


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = {
    "swe": "swebench_verified",
    "terminal": "terminal_bench_2",
    "bfcl": "bfcl_v4",
    "gaia": "gaia_validation",
    "airline": "tau_bench_airline",
    "core": "core_bench_hard",
    "shift": "step_budget_shift",
}


def test_release_inputs():
    files = sorted((ROOT / "profiles").glob("*.json"))
    assert len(files) == 6 and sum(f.stat().st_size for f in files) < 1_000_000
    data = list((ROOT / "reproduction/data").iterdir())
    assert sum(f.stat().st_size for f in data) < 2_000_000
    assert all(f.suffix == ".csv" for f in data)
    for path in files:
        obj = json.loads(path.read_bytes())
        assert set(obj) == {"name", "tasks"}
        for item in obj["tasks"]:
            assert set(item) <= {"task_id", "b", "valid", "domain", "subdomains", "stats", "lexical"}


@pytest.mark.parametrize("anchor,cohort", SECTIONS.items())
def test_leaderboard(anchor, cohort):
    """Match every displayed score pair and both competition ranks, including ties."""
    text = (ROOT / "docs/leaderboards.md").read_text(encoding="utf-8")
    section = text.split(f'<a id="{anchor}"></a>')[1].split('<a id="')[0]
    tables = re.findall(
        r"<summary>Read2Score-(\w+) · K = (\d+) · (\d+) systems</summary>(.*?)</details>",
        section, flags=re.S,
    )
    assert {(int(k), m.lower()) for m, k, _, _ in tables} == {
        (k, mode) for k in BUDGETS[cohort] for mode in MODES
    }
    names = None
    for mode, k, n, body in tables:
        truth, score, _ = replay(cohort, int(k), mode.lower())
        rows = [[v.strip() for v in row.split("|")[1:]] for row in body.splitlines()
                if re.match(r"^\| \d", row)]
        assert len(rows) == len(truth) == int(n)
        ranks = sorted(zip(rankdata(-truth.round(12), method="min"),
                           rankdata(-score.round(12), method="min"), strict=True))
        printed = sorted(rows, key=lambda r: tuple(int(v.rstrip("†")) for v in r[:2]))
        assert len(set(r[2] for r in rows)) == len(rows)
        if names is None:
            names = {r[2] for r in rows}
        assert names == {r[2] for r in rows}
        for column in [0, 1]:
            counts = Counter(pair[column] for pair in ranks)
            for pair, row in zip(ranks, printed, strict=True):
                num = int(pair[column])
                assert row[column] == str(num) + ("†" if counts[num] > 1 else "")
        expected = sorted(zip(truth * 100, score * 100, strict=True), reverse=True)
        # When scores are numerically tied, displayed ordering within a tie may vary.
        actual = sorted([(float(r[3][:-1]), float(r[4][:-1])) for r in rows], reverse=True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=.005001)
        for row in rows:
            delta = float(row[4][:-1]) - float(row[3][:-1])
            assert abs(delta - float(row[5])) <= .010001
