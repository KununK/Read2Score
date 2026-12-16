"""Replay additional Phase 6 baselines on the same eligible systems as runtime6.

Run without arguments after all the new-domain folds have finished. For a read-only
check of a slice use python -B experiments/phase6/runtime_extra.py --check TAU-Airline50.
Only the full run writes extra_systems.csv. No task choices or timings are resampled.
"""
import argparse
from math import ceil

import numpy as np

import runtime6 as rt
from base import R, js, sha, writecsv
from panels import CACHE, CAT, FLUID, NEW, SEED, STATIC

DRAWS = 1000
RANDOM = ('Uniform Random', 'Stratified Random')
MID = ('Mid-linear', 'Mid-raw')
COLD = (*RANDOM, 'Text-Medoids')
L1 = (STATIC+' L1', CAT+' L1')
WARM = ('Anchor Points', 'gp-IRT', *MID, 'SparseEval', 'EssenceBench', 'Outcome-KRR',
        'Fluid-pIRT', 'TailoredBench')
COLUMNS = ('pool', 'k', 'method', 'agent', 'off_cost', 'our_cost', 'off_8w_min',
           'our_8w_min', 'basis', 'estimate', 'workers', 'waves', 'designs', 'route_ms')


def read_choices(z, method, k, count, n):
    """Check shape, exact K and sufficient timing evidence before indexing the meter."""
    mc = method in RANDOM or method in MID
    item_key = 'mid_sel' if method in MID else method+'_ids'
    selected = z[item_key]
    estimates = z[method]
    assert selected.shape == (DRAWS if mc else count, k)
    assert estimates.shape == ((DRAWS, count) if mc else (count,))
    assert np.issubdtype(selected.dtype, np.integer)
    assert selected.min() >= 0 and selected.max() < n and np.isfinite(estimates).all()
    assert np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
    cpu = None
    if method == 'Fluid-pIRT':
        assert np.array_equal(selected,z[FLUID+'_ids'])
        cpu = z['fluid_s']
    if method == CAT+' L1':
        core = selected[:,:ceil(.75*k)]
        assert np.all(core == core[0])
        cpu = z[method+'_s']
    if method == 'TailoredBench':
        probes = selected[:,:(k+1)//2]
        assert np.all(probes == probes[0])
    if cpu is not None:
        assert cpu.shape==(count,) and np.isfinite(cpu).all() and cpu.min()>0
    return (estimates.mean(0) if mc else estimates),selected,cpu,mc


def replay_extra(money, times, selected, method, cpu):
    """One fixed task order inside each wave. Charge all probes, including TailoredBench."""
    if selected.ndim==2:
        assert selected.shape[0]==DRAWS and cpu is None
        # Average actual makespans, not the makespan of an average workload.
        cost = money[selected].sum(axis=1).mean()
        seconds = rt.sched(times[np.sort(selected,axis=1)],rt.WORKERS).mean()
        return cost,seconds,1,'1-wave FIFO, 1000 equal-weight designs, CPU excluded'
    cost = money[selected].sum()
    if method == 'TailoredBench':
        waves = np.split(selected,[(len(selected)+1)//2])
        seconds = sum(rt.replay(times,part,STATIC).sum() for part in waves)
        return cost,seconds,2,'2-wave FIFO, ceil(K/2) probes, CPU excluded'
    if method == 'Fluid-pIRT':
        seconds = rt.replay(times,selected,FLUID).sum()+cpu
        return cost,seconds,len(selected),'K serial waves, shared measured Fluid selection and MAP CPU included'
    if method == CAT+' L1':
        seconds = rt.replay(times,selected,CAT).sum()+cpu
        return cost,seconds,2,'2-wave FIFO, measured L1 routing CPU included'
    assert cpu is None
    return cost,rt.replay(times,selected,STATIC).sum(),1,'1-wave FIFO, CPU excluded'


def evaluate(pool):
    folder = CACHE/pool
    design = js(folder/'design.json')
    ids,names = design['ids'],design['names']
    folds = np.asarray(design['folds'])
    source = pool.removesuffix('-strict').removesuffix('-listed')
    assert design['pool']==pool and design['seed']==SEED and tuple(design['k'])==tuple(NEW[source])
    assert js(rt.HAL/source/'item_ids.json')==ids
    with np.load(folder/'labels.npz') as z:
        y = z['y']
    assert y.shape==(len(names),len(ids)) and sha(y.tobytes())==design['y_sha']
    assert len(set(names))==len(names) and folds.shape==(len(names),) and set(folds)==set(range(5))
    eligible = rt.metering(pool,ids,names,y)
    full = {j:(money.sum(),rt.sched(clock[None,:],rt.WORKERS)[0])
            for j,(money,clock,*_) in eligible.items()}
    cold = COLD+L1 if source=='TAU-Airline50' else COLD
    rows = []
    for k in design['k']:
        for fold in (None,0,1,2,3,4):
            filename = f'cold-k{k}.npz' if fold is None else f'fold{fold}-k{k}.npz'
            with np.load(folder/filename) as z:
                idx = np.arange(len(names)) if fold is None else z['ii']
                if fold is not None:
                    assert np.array_equal(idx,np.flatnonzero(folds==fold))
                    assert np.array_equal(z['train'],np.flatnonzero(folds!=fold))
                for method in (cold if fold is None else WARM):
                    est,sel,cpu,mc = read_choices(z,method,k,len(idx),len(ids))
                    for loc,j in enumerate(idx):
                        if j not in eligible:
                            continue
                        money,clock = eligible[j][:2]
                        selections = sel if mc else sel[loc]
                        latency = None if cpu is None else cpu[loc]
                        cost,seconds,waves,basis = replay_extra(money,clock,selections,method,latency)
                        full_cost,full_s = full[j]
                        assert 0<=cost<=full_cost+1e-9 and 0<seconds<np.inf
                        rows.append(dict(pool=pool,k=k,method=method,agent=names[j],
                                         off_cost=full_cost,our_cost=cost,
                                         off_8w_min=full_s/60,our_8w_min=seconds/60,
                                         basis='HAL leaf USD and leaf_span_s, '+basis,
                                         estimate=est[loc],workers=rt.WORKERS,waves=waves,
                                         designs=DRAWS if mc else 1,
                                         route_ms=None if latency is None else 1000*latency))
    assert len(rows)==len(eligible)*len(design['k'])*(len(cold)+len(WARM))
    assert len(rows)==len({(r['agent'],r['method'],r['k']) for r in rows})
    print(pool,len(eligible),'eligible of',len(names),'systems,',len(rows),'additional records')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',nargs='+',metavar='POOL',help='read-only validation, no CSV writes')
    args = parser.parse_args()
    pools = args.check or [*NEW,*(p for p in ('TAU-Airline50-strict','TAU-Airline50-listed')
                                  if (CACHE/p/'design.json').exists())]
    rows = []
    for pool in pools:
        rows.extend(evaluate(pool))
    if not args.check:
        writecsv(R/'extra_systems.csv',rows,COLUMNS)
        print('Wrote',len(rows),'rows to',R/'extra_systems.csv')


if __name__=='__main__':
    main()
