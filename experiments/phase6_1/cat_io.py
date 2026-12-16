"""Read-only interface for the CAT replays, indexed by the fixed phase-six panel."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/phase6_1'/'cat'
OUT=ROOT/'outputs/p61-cat'
STATIC='Read2Score-Static'
MOE='Read2Score-MoE-CAT'
BATCH='Read2Score-BatchCAT-4Wave'
FREE='Read2Score-CAT-2Wave-Unlocked'
ZERO='ZeroHist-Fluid-CAT'
GP='gp-IRT'
ONLINE='Fluid-IRT-CAT'
PRIMARY=(STATIC,MOE,FREE,BATCH,ZERO,GP,ONLINE)
UNLOCK75='Unlocked75'
UNLOCK25='Unlocked25'
STATIC_HIST='Hist-Static-2PL'
INTERCEPT='Hist-Online-Intercept'
MATCHED='Hist-Online-2PL-Matched'
EXTRA=(UNLOCK75,UNLOCK25,STATIC_HIST,INTERCEPT,MATCHED)
CLEAN='Clean150'

def panel(pool):
    design=json.loads((DATA/pool/'design.json').read_text())
    with np.load(DATA/pool/'panel.npz',allow_pickle=False) as a:
        return design['ids'],design['names'],a['y'],np.array(design['folds'])


def records(pool=None,reader=None,extra=False):
    """Iterate completed arms only. item_ids is the ordered roster corresponding to wave indices.
    observed is the alternative readout, always using exactly the same selected items as estimate.
    gp-IRT uses a cluster/observed blend, and has no separate readout in this field.
    """
    for folder in sorted(OUT.glob('*' if pool is None else pool)):
        if not folder.is_dir():
            continue
        ids,names,y,folds=panel(folder.name)
        actual=y.mean(axis=1)
        for path in sorted(folder.glob('*.jsonl' if reader is None else reader+'.jsonl')):
            with path.open() as stream:
                for line in stream:
                    row=json.loads(line)
                    if not extra and row['method'] not in PRIMARY:
                        continue
                    j=row['index']
                    yield dict(row,dataset=folder.name,reader=path.stem,agent=names[j],
                               actual=float(actual[j]),fold=int(folds[j]),item_ids=ids)


def factorial(pool=None):
    """Return the three controls that use either historical selections or parameters."""
    for path in sorted(DATA.glob(('*' if pool is None else pool)+'/factorial.jsonl')):
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)
