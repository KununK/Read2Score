"""Independent, fixed-item MAP readouts for the parameter x selection decomposition.

The full grid uses the same ridge=.25 in all cells. One row from the prespecified
DS static core, gp-IRT static core, or sequential selection. One column from the
fixed DS Rasch model or the train-fold 2PL. The sequential arm reselects online.
"""
import sys
import os
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from cat_io import panel,records,DATA,ROOT,STATIC,GP,ZERO,MATCHED
sys.path.insert(1,str(ROOT/'experiments/phase3'))
from history import fit_2pl
from methods import medoids
from scipy.spatial.distance import cdist

STATIC_H='Hist-DSCore-2PL-Matched'
GPCORE_ZERO='DS-GPCore-Matched'
GPCORE_H='Hist-GPCore-2PL-Matched'


def solve(test,chosen,slope,offset):
    """Brent score root, independent of both the repository and Fluid solvers."""
    a=slope[chosen];d=offset[chosen]
    def score(t):
        return a@(test[chosen]-expit(t*a-d))-.25*t
    root=brentq(score,-30.,30.,xtol=1e-13)
    assert abs(score(root))<1e-8
    p=expit(slope*root-offset)
    est=p.mean()
    p[chosen]=test[chosen]
    return float(est),float(p.mean())


def run(pool):
    ids,agents,y,folds=panel(pool)
    with np.load(DATA/pool/'DS.npz',allow_pickle=False) as src:
        fixed=(np.ones(len(ids)),.5*src['b'])
    input_rows={(r['index'],r['k'],r['method']):r
                for reader in ['DS','History']
                for r in records(pool,reader,extra=True) if r['method'] in (STATIC,GP,ZERO,MATCHED)}
    ks=sorted({k for i,k,m in input_rows})
    assert len(input_rows)==len(ks)*len(y)*4
    rows=[]
    error=0
    for fold in range(5):
        train=y[folds!=fold]
        theta,a,d=fit_2pl(train)
        curves=expit(theta*a-d)
        distances=cdist(curves.T,curves.T,'euclidean')
        hot=a,d
        for k in ks:
            gp_sel=medoids(distances,k)[0].tolist()
            for i in np.where(folds==fold)[0]:
                assert gp_sel==input_rows[i,k,GP]['waves'][0]
                # Independent cross-check of the observed cells, including both online traces.
                for ref,params in [(STATIC,fixed),(ZERO,fixed),(MATCHED,hot)]:
                    r=input_rows[i,k,ref]
                    v=solve(y[i],sum(r['waves'],[]),*params)
                    error=max(error,abs(v[0]-r['estimate']),abs(v[1]-r['observed']))
                # Complete the missing three cells with exactly the existing core, not a new sample.
                for ref,params,m in [(STATIC,hot,STATIC_H),(GP,fixed,GPCORE_ZERO),(GP,hot,GPCORE_H)]:
                    r=input_rows[i,k,ref]
                    chosen=r['waves'][0]
                    assert len(chosen)==k
                    est,obs=solve(y[i],chosen,*params)
                    alt=1-y[i]
                    alt[chosen]=y[i,chosen]
                    assert (est,obs)==solve(alt,chosen,*params)
                    rows.append(dict(r,reader='History',method=m,estimate=est,observed=obs))
    assert error<2e-10,error
    assert len(rows)==len(ks)*len(y)*3
    rows.sort(key=lambda r:(r['k'],r['method'],r['index']))
    target=DATA/pool/'factorial.jsonl'
    tmp=target.with_suffix('.part')
    with tmp.open('w') as stream:
        for r in rows:
            stream.write(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
    manifest=dict(records=len(rows),matched_recomputed=len(rows),max_abs_difference=error,
                  flipped_unchanged=len(rows),sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
    (DATA/pool/'factorial-checks.json').write_text(json.dumps(manifest,indent=2))
    tmp.replace(target)
    print(pool,len(rows),error,flush=True)


if __name__=='__main__':
    pools=sys.argv[1:] or [f.name for f in DATA.iterdir() if f.is_dir()]
    with ProcessPoolExecutor(max_workers=6) as ex:
        list(ex.map(run,pools))
