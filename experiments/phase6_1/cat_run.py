"""Phase 6.1. Replay frozen panels through the official Fluid MFI engine and batch controls.

Examples (single-threaded BLAS):
  python -B experiments/phase6_1/cat_run.py DS History
  python -B experiments/phase6_1/cat_run.py Astra Ensemble Luna --pool Clean150
The optional family file is indexed by (pool, reader, item_id) and contains no outcomes.
No files outside the phase 6.1 data/output roots are created or updated.
"""
import os
import sys
for env in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from time import perf_counter_ns
from collections import Counter
from cat_io import (ROOT,OUT,DATA,STATIC,MOE,FREE,BATCH,ZERO,GP,ONLINE,
                    UNLOCK75,UNLOCK25,STATIC_HIST,INTERCEPT,MATCHED,CLEAN)
sys.path.insert(1,str(ROOT/'experiments/phase6'))
sys.path.insert(1,str(ROOT/'external/fluid-benchmarking'))
from base import save,sha,js,readcsv,encode,rev
from panels import p5,get,f,CACHE,NEW,OLD,SEED,A
import numpy as np
from scipy.special import expit
from history import Historical
from methods import ability
from fluid_benchmarking.engine import run_fluid_benchmarking
from fluid_benchmarking.estimators import ability_estimate

BUDGETS=OLD|NEW|{CLEAN:(10,15,20,30,45)}
REPORT51=ROOT.parent/'report/Read2Score/12_13_phase5_1'
FAMILY=DATA.parent/'family_profiles.csv'
TARGETS={'DS':list(BUDGETS),'History':list(BUDGETS),'Astra':[CLEAN,'Terminal89',*NEW],
         'Luna':[CLEAN,'GAIA165'],'Ensemble':[CLEAN,'Terminal89',*NEW]}
COLD=(STATIC,MOE,FREE,BATCH,ZERO,UNLOCK75,UNLOCK25)
WARM=(GP,STATIC_HIST,INTERCEPT,MATCHED,ONLINE)
# Same MAP as the historical code: maximize log likelihood - .25*theta^2/2.
MATCH=dict(sigma0=2.,theta_range=(-30.,30.),tol=1e-11)
# Historical Fluid uses its default sigma0=1, ±4 and 1e-6; preserve Phase 6 exactly.
REPEATS=5


def exact(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-10)


def bool_value(x):
    assert str(x).lower() in ('true','false','1','0','1.0','0.0'),x
    return str(x).lower() in ('true','1','1.0')


def source(pool):
    if pool==CLEAN:
        ids=p5.ORDER['CleanReader']
        names,y=f.ev.matrix('public',ids)
        base=f.ev.features(ids)
        scores={r['id']:r for r in readcsv(REPORT51/'items.csv') if r['reader']=='Tree-File-2Call'}
        assert set(scores)==set(ids)
        space=f.Map([dict(a,b=float(scores[t]['b']),valid=bool_value(scores[t]['valid']))
                     for a,t in zip(base,ids)],'interaction')
    else:
        if pool in NEW: # panels.new_space writes only if the frozen file is missing.
            assert (A/(pool+'-frozen.csv')).is_file()
        ids,names,y,space,_=get(pool)
        ref=js(CACHE/pool/'design.json')
        assert ref['ids']==ids and ref['names']==names and ref['seed']==SEED
        assert ref['y_sha']==sha(y.tobytes()) and ref['map_sha']==sha(space.dist.tobytes())
        assert ref['folds']==f.ev.oof(len(names)).tolist()
    return ids,names,y,space


def replace_difficulty(pool,reader,ids,space):
    records={r['item_id']:r for r in readcsv(FAMILY)
             if r['reader']==reader and r['pool']==pool}
    assert len(records)==len(ids)==len(set(records)&set(ids)),(pool,reader,len(records))
    rows=[dict(b=float(records[i]['b']),valid=bool_value(records[i]['valid'])) for i in ids]
    if pool==CLEAN:
        shared=f.ev.features(ids)
        out=f.Map([dict(q,**s) for q,s in zip(shared,rows)],'interaction')
    else:
        out=p5.cooked_space(space,rows,False)
    def domain(s):
        h=expit(s.b)
        return 2*s.dist-abs(h[:,None]-h)
    exact(domain(out),domain(space))
    assert np.isfinite(out.b).all() and np.all(out.b[~out.valid]==0)
    return out


def schedule(method,k):
    if method==STATIC:return [k]
    if method in (MOE,UNLOCK75):n=ceil(.75*k)
    elif method==FREE:n=ceil(.5*k)
    elif method in (UNLOCK25,BATCH):n=max(1,round(.25*k))
    else:raise ValueError(method)
    if method==BATCH:
        if k<4:return [1]*k
        q,r=divmod(k-n,3)
        return [n]+[q+int(j<r) for j in range(3)]
    return [n,k-n]


def greedy(space,already,theta,count):
    """Hold theta fixed within a batch. Refresh distance with every selected item."""
    p=expit(theta-.5*space.b)
    fisher=4*p*(1-p)
    free=space.valid.copy()
    free[already]=False
    d=space.dist[already].min(axis=0)
    add=[]
    for _ in range(count):
        assert free.any()
        i=int(np.where(free,fisher+.5*d,-np.inf).argmax())
        free[i]=False
        add.append(i)
        d=np.minimum(d,space.dist[i])
    return np.r_[already,add].astype(int)


def batch_select(y,space,method,k):
    # Static core BUILD + within-cell medoids are constructed once, offline.
    sizes=schedule(method,k)
    chosen=space.core(sizes[0])
    start=perf_counter_ns()
    for count in sizes[1:]:
        theta=ability(y[None,chosen],.5*space.b[chosen])[0,0]
        if method==MOE:
            chosen=space.route(chosen,theta,k,.5,.5)
        else:
            chosen=greedy(space,chosen,theta,count)
    elapsed=(perf_counter_ns()-start)*1e-9 if len(sizes)>1 else 0.
    assert len(chosen)==k and space.valid[chosen].all()
    return chosen,elapsed


def readout(y,ids,p):
    # p refers to the full pool, with no observed responses filled in.
    x=p.mean()
    p=p.copy()
    p[ids]=y[ids]
    return float(x),float(p.mean())


def row(j,k,method,waves,sec,est,obs):
    ids=sum(waves,[])
    assert len(set(ids))==len(ids)==k and min(ids)>=0 and all(waves)
    assert 0<=est<=1 and (obs is None or 0<=obs<=1) and sec>=0
    return dict(index=int(j),k=k,method=method,waves=waves,cpu_s=float(sec),
                estimate=float(est),observed=obs)


def batch(y,space,method,k,j,checks):
    sizes=schedule(method,k)
    chosen,first=batch_select(y,space,method,k)
    # Intervene on every outcome outside the selected set.
    alt=1-y
    alt[chosen]=y[chosen]
    assert np.array_equal(chosen,batch_select(alt,space,method,k)[0])
    checks['flipped_unchanged']+=1
    sec=0.
    if method!=STATIC:
        times=[first]
        for _ in range(REPEATS-1):
            again,dt=batch_select(y,space,method,k)
            assert np.array_equal(again,chosen)
            times.append(dt)
        sec=np.median(times)
    theta=ability(y[None,chosen],.5*space.b[chosen])[0,0]
    pred,obs=readout(y,chosen,expit(theta-.5*space.b))
    pieces=[v.tolist() for v in np.split(chosen,np.cumsum(sizes)[:-1])]
    return row(j,k,method,pieces,sec,pred,obs)


def online(y,params,k,default):
    start=perf_counter_ns()
    z=run_fluid_benchmarking(lm_responses=y,irt_model=params,method='map',
                             start_ability=0.,n_max=k,**({} if default else MATCH))
    dt=(perf_counter_ns()-start)*1e-9
    return z['items_fb'],z['abilities_fb'][-1],dt


def fluid(y,a,d,method,k,j,checks):
    params=np.column_stack([a,d/a])
    default=method==ONLINE
    ids,theta,dt=online(y,params,k,default)
    times=[dt]
    if method in (ONLINE,ZERO):
        for _ in range(REPEATS-1):
            extra,t,dt=online(y,params,k,default)
            assert extra==ids and theta==t
            times.append(dt)
    alt=1-y;alt[ids]=y[ids]
    extra,t,_=online(alt,params,k,default)
    assert extra==ids and t==theta
    checks['flipped_unchanged']+=1
    p=expit(a*theta-d)
    if not default:
        independent=ability(y[None,ids],d[ids],a[ids],ridge=.25)[0,0]
        exact(p,expit(a*independent-d))
        checks['map_verified']+=1
    pred,obs=readout(y,ids,p)
    return row(j,k,method,[[i] for i in ids],np.median(times),pred,obs)


def cold(pool,reader,y,space,checks):
    out=[]
    expected={}
    if pool==CLEAN and reader=='DS':
        names=f.ev.matrix('public',p5.ORDER['CleanReader'])[0]
        expected={(r['agent'],int(r['k']),r['method']):float(r['prediction'])
                  for r in readcsv(REPORT51/'score_predictions.csv')
                  if r['reader']=='Tree-File-2Call' and r['domain']=='shared'}
    for k in BUDGETS[pool]:
        for method in COLD:
            if method==ZERO:
                out += [fluid(r,np.ones(space.n),.5*space.b,method,k,j,checks)
                        for j,r in enumerate(y)]
                continue
            block=[batch(r,space,method,k,j,checks) for j,r in enumerate(y)]
            if method in (STATIC,MOE):
                sel=np.array([sum(r['waves'],[]) for r in block])
                est=np.array([r['estimate'] for r in block])
                fit=space.estimate(y,k,alpha=.5,diversity=.5,shared=.75 if method==MOE else 1.)
                assert np.array_equal(sel,fit['selected'])
                exact(est,fit['rasch'])
                if reader=='DS':
                    if pool!=CLEAN:
                        with np.load(CACHE/pool/f'cold-k{k}.npz') as old:
                            exact(est,old[method])
                            assert np.array_equal(sel,old[method+'_ids'])
                    else:exact(est,[expected[a,k,'CAT' if method==MOE else 'Static'] for a in names])
                    checks['legacy_verified']+=len(y)
            out+=block
    return out


def history(pool,y,folds,checks):
    out=[]
    for fold in range(5):
        train=y[folds!=fold]
        test=np.flatnonzero(folds==fold)
        hist=Historical(train,max(BUDGETS[pool]))
        a,d=hist.a,hist.d
        for k in BUDGETS[pool]:
            raw,ids,_,_=hist.deterministic(y[test],k)
            updated=ability(y[test][:,ids],d[ids],a[ids],ridge=1.)
            proba=expit(a*updated-d)
            alt=1-y[test];alt[:,ids]=y[test][:,ids]
            shifted,sel,_,_=hist.deterministic(alt,k)
            exact(shifted[GP],raw[GP])
            exact(shifted['p-IRT'],raw['p-IRT'])
            assert np.array_equal(sel,ids)
            checks['flipped_unchanged']+=2*len(test)
            block=[]
            for r,j in enumerate(test):
                out.append(row(j,k,GP,[ids.tolist()],0,raw[GP][r],None))
                est,obs=readout(y[j],ids,proba[r])
                exact(obs,raw['p-IRT'][r])
                out.append(row(j,k,STATIC_HIST,[ids.tolist()],0,est,obs))
                for m,slope in [(INTERCEPT,np.ones_like(a)),(MATCHED,a),(ONLINE,a)]:
                    record=fluid(y[j],slope,d,m,k,j,checks)
                    out.append(record)
                    if m==ONLINE:block.append(record)
            if pool!=CLEAN:
                with np.load(CACHE/pool/f'fold{fold}-k{k}.npz') as old:
                    assert np.array_equal(test,old['ii']) and np.array_equal(np.flatnonzero(folds!=fold),old['train'])
                    exact(old[GP],raw[GP])
                    exact(old[ONLINE],[r['estimate'] for r in block])
                    exact(old['Fluid-pIRT'],[r['observed'] for r in block])
                    assert np.array_equal(old[ONLINE+'_ids'],[sum(r['waves'],[]) for r in block])
                    assert np.array_equal(old[GP+'_ids'],np.tile(ids,(len(test),1)))
                    checks['legacy_verified']+=2*len(test)
    return out


def dataset(pool,arms):
    ids,names,y,space=source(pool)
    folds=f.ev.oof(len(names))
    data=DATA/pool;folder=OUT/pool
    data.mkdir(parents=True,exist_ok=True);folder.mkdir(parents=True,exist_ok=True)
    lock=dict(ids=ids,names=names,y_sha=sha(y.tobytes()),seed=SEED,folds=folds.tolist(),
              k=BUDGETS[pool],fluid_commit=rev('fluid-benchmarking'))
    if (data/'design.json').exists():
        assert encode(lock)==encode(js(data/'design.json'))
    else:
        np.savez_compressed(data/'panel.npz',y=y)
        save(data/'design.json',lock)
    for arm in arms:
        if pool not in TARGETS[arm]:continue
        t=perf_counter_ns()
        checks=Counter()
        if arm=='History':rows=history(pool,y,folds,checks)
        else:
            s=space if arm=='DS' else replace_difficulty(pool,arm,ids,space)
            np.savez_compressed(data/(arm+'.npz'),b=s.b,valid=s.valid,dist=s.dist)
            rows=cold(pool,arm,y,s,checks)
        assert len(rows)==len(set((r['method'],r['index'],r['k']) for r in rows))==len(y)*len(BUDGETS[pool])*len(WARM if arm=='History' else COLD)
        assert len(rows)==checks['flipped_unchanged']
        rows.sort(key=lambda r:(r['k'],r['method'],r['index']))
        content=''.join(encode(r)+'\n' for r in rows)
        out=folder/(arm+'.jsonl')
        tmp=out.with_suffix('.part')
        tmp.write_text(content)
        save(data/(arm+'-checks.json'),dict(checks,sha256=sha(content),n=len(rows)))
        tmp.replace(out)
        print(pool,arm,len(rows),dict(checks),round((perf_counter_ns()-t)*1e-9,2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arms',choices=list(TARGETS),nargs='+')
    ap.add_argument('--pool',choices=list(BUDGETS),nargs='+')
    ap.add_argument('--workers',type=int,default=7)
    cfg=ap.parse_args()
    pending=[p for p in cfg.pool or BUDGETS if any(p in TARGETS[r] for r in cfg.arms)]
    if cfg.workers==1:
        for p in pending:dataset(p,cfg.arms)
    else:
        with ProcessPoolExecutor(max_workers=cfg.workers) as executor:
            jobs=[executor.submit(dataset,p,cfg.arms) for p in pending]
            for fut in jobs:fut.result()
