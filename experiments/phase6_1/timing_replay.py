"""Replay archived FIFO-8 timings on the frozen OOF choices for Phase 6.1.

Run with -B from the repo root. This module never contacts a provider or re-fits a model.
"""
import argparse
import collections
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
import sys

import numpy as np

from timing_compare import protocol, timed_contrasts
from timing_harbor import pull as harbor_pull
from timing_cost import ROOT, REPORTS, REPORT, OUT, costs, profiles, readcsv, writecsv, js, self_test as price_test
import cat_io as cat

sys.path.insert(0,str(ROOT/'experiments/phase5_2_runtime'))
from simulate import sched
from metrics import measure

RT=REPORTS/'12_14_runtime_audit'
P6=REPORTS/'12_15_phase6'
HAL=ROOT/'data/phase6/hal'
SEED=20261211
WORKERS=8
SOURCES={'Controlled100':('controlled_items.csv','total_s',7),
         'Terminal89':('terminal_items.csv','total_s',59),
         'BFCL800':('bfcl_items.csv','model_latency_s',43),
         'GAIA165':('items.csv','leaf_span_s',11),
         'TAU-Airline50':('items.csv','leaf_span_s',8),
         'CORE45':('items.csv','leaf_span_s',17)}
HAL_POOLS=set(p for p,(_,k,_) in SOURCES.items() if k=='leaf_span_s')


def encode(o):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':'))


@dataclass
class Meter:
    seconds: np.ndarray
    dollars: np.ndarray | None
    full_sec: float


def frozen(pool):
    folder=OUT/'p6-final'/pool
    design=js(folder/'design.json')
    with np.load(folder/'labels.npz',allow_pickle=False) as pack:
        y=pack['y']
    assert design['pool']==pool and design['seed']==SEED
    assert hashlib.sha256(y.tobytes()).hexdigest()==design['y_sha']
    return design,y


def cohort(pool):
    design,y=frozen(pool)
    ids,names=design['ids'],design['names']
    path,field,expected=SOURCES[pool]
    source=HAL/pool/path if pool in HAL_POOLS else RT/path
    if pool in HAL_POOLS:
        meta={r['agent']:r for r in readcsv(HAL/pool/'agents.csv')}
        assert set(meta)==set(names)
    else:
        prev=js(RT/'selections'/(pool+'.json'))
        assert prev['items']==ids and prev['agents']==names
    cells=readcsv(source)
    lookup={(r['agent'],r['item']):r for r in cells}
    assert len(cells)==len(lookup)==len(names)*len(ids)
    complete={}
    for j,agent in enumerate(names):
        rows=[lookup[agent,uid] for uid in ids]
        if 'label' in rows[0]:
            assert np.array_equal(y[j],[float(r['label']) for r in rows])
        clock=np.array([float(r[field]) if r[field] else np.nan for r in rows])
        cost=None
        if pool in HAL_POOLS:
            upload=meta[agent]
            assert upload['keep']=='1'
            assert all(r['source']==upload['source'] and r['runtime_eligible']==upload['runtime_eligible'] for r in rows)
            if upload['runtime_eligible']!='1':
                continue
            cost=np.array([float(r['usd']) for r in rows])
            assert np.isfinite(cost).all() and cost.min()>=0 and cost.sum()>0
            assert math.isclose(cost.sum(),float(upload['metered_sum_usd'] or upload['leaf_sum_usd']))
            assert abs(cost.sum()/float(upload['official_usd'])-1)<=.10+1e-12
        if np.isfinite(clock).all() and clock.min()>0:
            if pool=='Terminal89':
                status,bills=harbor_pull((agent,rows),False)
                if status['status']=='complete':
                    assert [x['item'] for x in bills]==ids and len(bills)==89
                    cost=np.array([x['cost_usd'] for x in bills])
                    assert np.isfinite(cost).all() and cost.min()>0
            complete[j]=Meter(clock,cost,float(sched(clock[None,:],WORKERS)[0]))
    assert len(complete)==expected
    return design,y,complete


def reference_full(pool,group):
    """Individual durations and item order have to reproduce the earlier full-run reference."""
    if pool in HAL_POOLS:
        ref=[r for r in readcsv(P6/'hal_runtime_cost_audit.csv') if r['pool']==pool and r['method']=='Full']
        mins=float(ref[0]['off_8w_min'])
        total=np.mean([m.dollars.sum() for m in group.values()])
        assert math.isclose(total,float(ref[0]['off_cost']))
    else:
        ref=[r for r in readcsv(RT/'parallel_wallclock_sim.csv') if r['pool']==pool and r['method']=='Full'
             and r['tier']=='all' and r['workers']=='8' and r['queue']=='fifo' and r['basis']==SOURCES[pool][1]]
        mins=float(ref[0]['full_wall_h'])*60
    actual=np.mean([m.full_sec for m in group.values()])/60
    assert abs(actual-mins)<1e-7,(pool,actual,mins)
    return actual


def fifo(times,parts):
    """The first entry in each wave starts only when all items in the previous wave have ended."""
    return [float(sched(times[wave][None,:],WORKERS)[0]) if len(wave)>1 else float(times[wave[0]]) for wave in parts]


def wave_count(method,k):
    return {cat.STATIC:1,cat.GP:1,cat.MOE:2,cat.FREE:2,cat.BATCH:min(4,k),cat.ZERO:k,cat.ONLINE:k,'Full':1}[method]


def system(r,m):
    method,k=r['method'],r['k']
    parts=[sorted(w) for w in r['waves']]
    sel=[i for w in parts for i in w]
    n=len(m.seconds)
    assert len(parts)==wave_count(method,k) and all(parts)
    assert len(sel)==len(set(sel))==(n if method=='Full' else k) and min(sel)>=0 and max(sel)<n
    if method==cat.MOE:assert len(parts[0])==math.ceil(.75*k)
    if method==cat.FREE:assert len(parts[0])==math.ceil(.5*k)
    if method==cat.BATCH:
        assert len(parts[0])==max(1,round(.25*k)) and np.ptp([len(w) for w in parts[1:]])<=1
    cpu=float(r['cpu_s'])
    assert np.isfinite(cpu) and cpu>=0 and (len(parts)==1 or cpu>0)
    seconds=fifo(m.seconds,parts)
    # Independent earliest-available-worker heap, including short and serial waves.
    for part,expected in zip(parts,seconds):
        workers=[0.] * WORKERS
        for idx in part:
            heapq.heapreplace(workers,workers[0]+m.seconds[idx])
        assert math.isclose(max(workers),expected,abs_tol=1e-9)
    total=math.fsum(seconds)+cpu
    # Counterfactual that presumes the dynamic choices were available in advance.
    # Do not sort across waves: independently isolate the cost of each barrier.
    unblocked=float(sched(m.seconds[sel][None,:],WORKERS)[0])
    barrier=math.fsum(seconds)-unblocked
    assert barrier>=-1e-7
    if len(parts)==1:assert abs(barrier)<=1e-7
    if method in (cat.ONLINE,cat.ZERO):
        assert math.isclose(total,m.seconds[sel].sum()+cpu)
    money=m.dollars
    return dict(pool=r['dataset'],reader=r['reader'],k=k,method=method,index=r['index'],
                agent=r['agent'],fold=r['fold'],actual=r['actual'],estimate=r['estimate'],observed=r.get('observed'),
                workers=WORKERS,waves=len(parts),n=n,selected=len(sel),off_8w_min=m.full_sec/60,our_8w_min=total/60,
                route_ms=1000*cpu,speedup=m.full_sec/total,unblocked_8w_min=unblocked/60,
                barrier_min=max(0.,barrier)/60,off_cost=None if money is None else money.sum(),
                our_cost=None if money is None else money[sel].sum(),fifo_indices=encode(parts),
                wave_seconds=encode(seconds),item_ids_sha256=hashlib.sha256(encode(r['item_ids']).encode()).hexdigest())


def scores(actual,pred):
    m=measure(actual,pred)[0]
    return {name:float(a) if np.isfinite(a) else None for name,a in zip(('mae_pp','rmse_pp','tau_b','rho'),m)}


def ci(row,name,draws):
    lo,hi=np.quantile(draws,[.025,.975])
    row[name+'_lo']=float(lo);row[name+'_hi']=float(hi)


def summarize(rows,group,readout,profiles,draw):
    r=rows[0]
    pool,reader,k,method=r['pool'],r['reader'],r['k'],r['method']
    key='estimate' if readout=='integral' else 'observed'
    pred,actual=[np.array([s[f] for s in rows]) for f in (key,'actual')]
    all_pred,all_truth=[np.array([s[f] for s in group]) for f in (key,'actual')]
    assert np.isfinite(all_pred).all() and np.isfinite(pred).all()
    head=dict(pool=pool,reader=reader,k=k,method=method,readout=readout,agents=len(rows),total_agents=len(group),
              n=r['n'],workers=WORKERS,waves=r['waves'],basis=SOURCES[pool][1],**scores(actual,pred),
              mae_all_pp=scores(all_truth,all_pred)['mae_pp'])
    ci(head,'mae_pp',100*abs(actual-pred)[draw].mean(1))
    head['metric_readout']='mean' if readout=='integral' else 'observed'
    billed=[s for s in rows if s['off_cost'] is not None]
    head['cost_agents']=len(billed)
    head['cost_source']='HAL' if pool in HAL_POOLS else 'Harbor agent_result.cost_usd' if billed else None
    for field in ('off_cost','our_cost'):
        head[field]=np.mean([s[field] for s in billed]) if billed else None
    for field in ('off_8w_min','our_8w_min','route_ms','unblocked_8w_min','barrier_min'):
        head[field]=np.mean([s[field] for s in rows]) if r[field] is not None else None
    head['speedup']=head['off_8w_min']/head['our_8w_min']
    assert abs(head['unblocked_8w_min']+head['barrier_min']+head['route_ms']/60000-head['our_8w_min'])<1e-8
    head['barrier_share_pct']=100*head['barrier_min']/head['our_8w_min']
    head['slower_than_full_n']=sum(x['our_8w_min']>x['off_8w_min'] for x in rows)
    ci(head,'barrier_min',np.array([x['barrier_min'] for x in rows])[draw].mean(1))
    head['time_saved_pct']=100*(1-1/head['speedup'])
    head['profile_min']=head['profile_usd']=None
    if method=='Full':
        upfront=(0,0,None,None)
    elif reader=='History':
        upfront=(None,None,None,None)
    else:
        upfront=profiles[pool,reader]
    head['profile_min'],head['profile_usd']=upfront[:2]
    for name,before,after,fixed,smoke in [
            ('time','off_8w_min','our_8w_min',upfront[0],upfront[2]),
            ('cost','off_cost','our_cost',upfront[1],upfront[3])]:
        if head[before] is None:
            continue
        a,b=head[before],head[after]
        subset=rows if name=='time' else billed
        idx=draw if len(subset)==len(rows) else np.random.default_rng(SEED).integers(len(billed),size=(1000,len(billed)))
        full,sub=[np.array([s[f] for s in subset])[idx].mean(1) for f in (before,after)]
        head[f'{name}_saved_pct']=100*(1-b/a)
        ci(head,f'{name}_saved_pct',100*(1-sub/full))
        if name=='time':
            ci(head,'our_8w_min',sub)
            ci(head,'speedup',full/sub)
        if fixed is not None:
            head[f'm1_net_{name}_saved_pct']=100*(1-(fixed+b)/a)
            ci(head,f'm1_net_{name}_saved_pct',100*(1-(fixed+sub)/full))
            if smoke is not None:
                head[f'm1_incl_smoke_{name}_saved_pct']=100*(1-(fixed+smoke+b)/a)
            head[f'break_even_{name}']=max(1,math.ceil(fixed/(a-b))) if a>b else (1 if fixed+b<=a else None)
    return head


def panel(pool,profiles,cost_only=False):
    design,y,good=cohort(pool)
    reference_full(pool,good)
    if cost_only:
        good={j:m for j,m in good.items() if m.dollars is not None}
        if not good:return [],[]
    ids,names,target,folds=cat.panel(pool)
    assert ids==design['ids'] and names==design['names'] and np.array_equal(folds,design['folds'])
    assert np.array_equal(target,y)
    groups=collections.defaultdict(list)
    for row in cat.records(pool):
        assert row['k'] in design['k'] and ids==row['item_ids']
        groups[row['reader'],row['k'],row['method']].append(row)
    for k in design['k']:
        for j,agent in enumerate(names):
            groups['Full',k,'Full'].append(dict(dataset=pool,reader='Full',agent=agent,index=j,actual=y[j].mean(),
                estimate=y[j].mean(),fold=int(folds[j]),item_ids=ids,method='Full',k=k,waves=[list(range(len(ids)))],cpu_s=0.))
    draw=np.random.default_rng(SEED).integers(len(good),size=(1000,len(good)))
    summaries=[];systems=[]
    for (reader,k,method),group in sorted(groups.items()):
        group.sort(key=lambda s:s['index'])
        assert [s['agent'] for s in group]==names and [s['index'] for s in group]==list(range(len(names)))
        rows=[system(group[j],good[j]) for j in good]
        systems.extend(rows)
        summaries.append(summarize(rows,group,'integral',profiles,draw))
        if all(r.get('observed') is not None for r in group) and method not in ('Full',cat.GP):
            summaries.append(summarize(rows,group,'observed',profiles,draw))
    return summaries,systems


def dominates(a,b):
    return ((a['our_8w_min']<=b['our_8w_min'] and a['mae_pp']<=b['mae_pp']) and
            (a['our_8w_min']<b['our_8w_min'] or a['mae_pp']<b['mae_pp']))


def pareto(rows):
    """Keep Full for comparisons, even if an expensive serial CAT design is dominated by it."""
    for row in rows:
        allowed=(row['reader'],'History','Full')
        if row['reader'] in ('History','Full'):
            allowed=('DS','History','Full')
        peers=[x for x in rows if x['reader'] in allowed and
               (x['readout']==row['readout'] or x['method'] in ('Full',cat.GP))]
        row['pareto']=int(not any(dominates(x,row) for x in peers))
        row['pareto_same_k']=int(not any(dominates(x,row) for x in peers if x['k']==row['k']))
        row['pareto_cold']=int(not any(dominates(x,row) for x in peers if x['reader']==row['reader'])) if row['reader'] not in ('History','Full') else None
        row['pareto_all_readers']=int(not any(dominates(x,row) for x in rows if
            x['readout']==row['readout'] or x['method'] in ('Full',cat.GP)))


def self_test():
    price_test()
    times=np.arange(1,11,dtype=float)
    assert fifo(times,[list(range(10))])==[12.]
    assert fifo(times,[list(range(8)),[8,9]])==[8.,10.]
    assert fifo(times,[[i] for i in range(10)])==times.tolist()
    public=readcsv(RT/'swe_public_archive.csv')
    assert len(public)==67 and all(x['complete']=='0' and x['trajectory_log_files']=='0' for x in public)
    names=js(OUT/'p6-final/Public500/design.json')['names']
    assert set(names)=={x['agent'] for x in public}
    for pool in SOURCES:
        d,_,good=cohort(pool)
        print(pool,len(good),len(d['names']),round(reference_full(pool,good),4))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--self-test',action='store_true')
    cli.add_argument('--partial',action='store_true')
    args=cli.parse_args()
    if args.self_test:
        self_test()
        return
    self_test()
    fees=costs()
    if not args.partial:
        assert len(fees)==16
        assert sum(r['n'] for r in fees if r['stage']=='read')==814
    link=profiles(fees)
    summaries=[];systems=[]
    for pool in SOURCES:
        summary,detail=panel(pool,link)
        if not args.partial:
            expected={'DS','History','Full'}
            if pool not in ('Controlled100','BFCL800'):
                expected.update(['Astra','Ensemble'])
            if pool=='GAIA165':
                expected.add('Luna')
            for k in frozen(pool)[0]['k']:
                arm=[x for x in summary if x['k']==k and x['readout']=='integral']
                assert {r['reader'] for r in arm}==expected
                assert len(arm)==(len(expected)-2)*5+3
        pareto(summary)
        summaries.extend(summary);systems.extend(detail)
        print(pool,len(summary),len(detail))
    joint,_=panel('Terminal89',link,cost_only=True)
    if joint:
        pareto(joint)
        writecsv(REPORT/'timing_terminal_usd.csv',joint)
    if not args.partial:
        statuses=readcsv(REPORT/'timing_harbor_coverage.csv')
        assert len(statuses)==59
        assert sum(r['status']=='complete' for r in statuses)==(joint[0]['agents'] if joint else 0)
    pairs=timed_contrasts(systems)
    (REPORT/'timing_protocol.md').write_text(protocol(fees,summaries,pairs))
    writecsv(REPORT/'timing_comparisons.csv',pairs)
    writecsv(REPORT/'openai_costs.csv',fees)
    writecsv(REPORT/'cat_waves_wallclock_pareto.csv',summaries)
    writecsv(REPORT/'timing_systems.csv',systems)


if __name__=='__main__':
    main()
