"""Independent arithmetic cross-checks for the Phase 6.1 receipts and timing CSV files."""
from collections import Counter, defaultdict
from decimal import Decimal as Q
import hashlib
import json
import math

from timing_cost import REPORT, ROOT, REPORTS, OUT, readcsv, js
from timing_harbor import D, RT


def check_costs(rows):
    verified=Counter()
    dollars=defaultdict(Q)
    for row in rows:
        pool,reader,stage=row['pool'],row['reader'],row['stage']
        rate=(8000,400,10000,20000,40000) if reader=='Astra' else (100,10,125,250,500)
        inputs=int(row['input_tokens']); reads=int(row['cached_tokens']); w30=int(row['write_30m_tokens'])
        w12=int(row['write_12h_tokens']); gross=int(row['output_tokens'])
        assert int(row['long_context'])==0
        assert int(row['cache_write_tokens'])==w30+w12 and int(row['regular_tokens'])==inputs-reads-w30-w12
        billed=sum(a*b for a,b in zip(rate,(inputs-reads-w30-w12,reads,w30,w12,gross)))
        assert abs(Q(billed)/Q(10**9)-Q(row['usd']))<Q('1e-10')
        dollars[reader,stage]+=Q(billed)/Q(10**9)
        if stage!='probe':
            assert (ROOT/row['source']/'complete.json').exists()
            assert int(row['receipts'])+int(row['unmetered'])==int(row['attempts'])
        verified[stage]+=int(row['receipts'])
    return dict(receipts=dict(verified),usd={r+'_'+s:str(v) for (r,s),v in dollars.items()},total_usd=str(sum(dollars.values())))


def check_harbor():
    source={r['sha256']:r for r in readcsv(RT/'terminal_items.csv') if r['sha256']}
    valid=Counter()
    for path in D.glob('*.json'):
        r=js(path)
        assert path.stem==r['sha256']
        assert all(r[k]==source[path.stem][k] for k in ('item','trial','agent','revision'))
        if r['cost_usd'] and r['cost_usd']>0:
            valid[r['agent']]+=1
    eligible={r['agent'] for r in readcsv(REPORT/'timing_harbor_coverage.csv') if r['status']=='complete'}
    assert eligible=={name for name,n in valid.items() if n==89}
    return dict(sha256_matched=len(list(D.glob('*.json'))),complete_cost_agents=sorted(eligible))


def check_schedules(totals,details):
    by_arm=defaultdict(list)
    keys=('pool','reader','k','method')
    def key(row):return tuple(row[k] for k in keys)
    for row in details:
        by_arm[key(row)].append(row)
        waves=json.loads(row['fifo_indices'])
        clocks=json.loads(row['wave_seconds'])
        assert len(clocks)==len(waves)==int(row['waves'])
        flat=[i for part in waves for i in part]
        assert all(part==sorted(part) for part in waves)
        assert len(set(flat))==len(flat)==int(row['selected'])
        assert min(flat)>=0 and max(flat)<int(row['n'])
        elapsed=math.fsum(clocks)/60+float(row['route_ms'])/60000
        assert abs(elapsed-float(row['our_8w_min']))<1e-8
        assert abs(elapsed-float(row['unblocked_8w_min'])-float(row['barrier_min'])-float(row['route_ms'])/60000)<1e-8
    for row in totals:
        arm=by_arm[key(row)]
        assert len(arm)==int(row['agents'])==len({r['agent'] for r in arm})
        assert int(row['cost_agents'])==sum(bool(r['off_cost']) for r in arm)
        for col,unit in [('off_8w_min','time'),('off_cost','cost')]:
            if not row[col]:continue
            billed=[r for r in arm if r[col]]
            check=sum(float(r[col]) for r in billed)/len(billed)
            assert abs(check-float(row[col]))<1e-8
            candidate=col.replace('off','our')
            price=sum(float(r[candidate]) for r in billed)/len(billed)
            assert abs(price-float(row[candidate]))<1e-8
            net=row[f'm1_net_{unit}_saved_pct']
            if net:
                overhead=float(row['profile_usd' if unit=='cost' else 'profile_min'])
                assert abs(float(net)-100*(check-price-overhead)/check)<1e-7
        output='estimate' if row['readout']=='integral' else 'observed'
        err=100*sum(abs(float(r[output])-float(r['actual'])) for r in arm)/len(arm)
        assert abs(err-float(row['mae_pp']))<1e-8
    counts={r['pool']:(int(r['agents']),int(r['total_agents'])) for r in totals}
    sha={f:hashlib.sha256((REPORT/f).read_bytes()).hexdigest() for f in
         ('openai_costs.csv','cat_waves_wallclock_pareto.csv','timing_systems.csv','timing_harbor_coverage.csv')}
    return dict(verified_individual_replays=len(details),verified_summary_rows=len(totals),
                complete_systems=counts,sha256=sha)


def main():
    results=dict(openai=check_costs(readcsv(REPORT/'openai_costs.csv')),
                 harbor=check_harbor(),
                 fifo=check_schedules(readcsv(REPORT/'cat_waves_wallclock_pareto.csv'),readcsv(REPORT/'timing_systems.csv')))
    (REPORT/'timing_checks.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(results['openai'])
    print(results['harbor'])


if __name__=='__main__':
    main()
