"""Frozen SWE features with the Phase 5 neutral-invalid difficulty convention."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'phase3'))
from evaluate import features
from methods import Map
from profiles import rank_difficulty


def swe_space(ids, *, legacy=False):
    """Keep the original eligibility mask. Only valid rows define empirical ranks."""
    rows = features(ids)
    assert [row['instance_id'] for row in rows] == list(ids)
    if legacy:
        # Historical prediction_prob=0 fallbacks were part of the old rank population.
        assert all(row['p']==0 for row in rows if not row['valid'])
    else:
        rank_difficulty([row for row in rows if row['valid']])
        for row in rows:
            if not row['valid']:
                row.update(p=None, b=0., u=.5)
    result = Map(rows, 'interaction')
    if not legacy:
        assert np.all(result.b[~result.valid] == 0.)
    return result
