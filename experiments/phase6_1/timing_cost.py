"""Offline OpenAI token reconciliation and profile wall-time audit. No network or credentials."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REPORTS=ROOT.parent/'report/Read2Score'
REPORT=REPORTS/'12_16_phase6_1'
OUT=ROOT/'outputs'
USD_PER_MILLION={
    # Ordinary input, cached reads, cache writes 30m, cache writes 12h, output.
    'gpt-6.3-astra':(8., .40, 10.,20.,40.),
    'gpt-6-luna':(.10,.01,.125,.25,.50),
}
PRICING='https://developers.openai.com/api/docs/pricing'
CACHE='https://developers.openai.com/api/docs/guides/prompt-caching'
MODELS={'Astra':'gpt-6.3-astra','Luna':'gpt-6-luna'}
POOLS={'Clean150':150,'Terminal89':89,'GAIA165':165,'TAU-Airline50':50,'CORE45':45}
PROBES={'Astra':(20,5,0),'Luna':(20,19,12)}


def js(path):
    return json.loads(path.read_text())


def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def writecsv(path,rows):
    assert rows
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def price(model,u):
    """Price each receipt separately. Cache writes replace the base input rate."""
    ordinary,hit,short,long,out=USD_PER_MILLION[model]
    detail=u['input_tokens_details']
    nt=u['input_tokens']; cached=detail['cached_tokens']
    write=detail.get('cache_write_tokens',0)
    ttl=detail.get('cache_write_tokens_details') or {}
    long_n=ttl.get('ttl_12h_tokens',0)
    short_n=ttl.get('ttl_30m_tokens',write-long_n)
    raw=nt-cached-write
    generated=u['output_tokens']
    reason=u['output_tokens_details']['reasoning_tokens']
    assert write==short_n+long_n and min(raw,cached,short_n,long_n,generated,reason)>=0
    assert reason<=generated and u.get('total_tokens',nt+generated)==nt+generated
    ratio=2 if nt>272_000 else 1
    in_fee=ratio*(raw*ordinary+cached*hit+short_n*short+long_n*long)/1e6
    out_fee=generated*out*(1.5 if ratio==2 else 1.)/1e6
    return dict(input_tokens=nt,regular_tokens=raw,cached_tokens=cached,cache_write_tokens=write,
                write_30m_tokens=short_n,write_12h_tokens=long_n,output_tokens=generated,reasoning_tokens=reason,
                long_context=int(nt>272_000),input_usd=in_fee,output_usd=out_fee,usd=in_fee+out_fee)


def probe(reader):
    nt,generated,reason=PROBES[reader]
    model=MODELS[reader]
    u=dict(input_tokens=nt,input_tokens_details=dict(cached_tokens=0,cache_write_tokens=0),
           output_tokens=generated,output_tokens_details={'reasoning_tokens':reason})
    return dict(pool='Arithmetic',reader=reader,model=model,stage='probe',n=1,attempts=1,receipts=1,
                unmetered=0,**price(model,u),source='live preflight usage',price_source=PRICING)


def ledger(folder,pool,reader,stage,seen):
    model=MODELS[reader]
    complete=js(folder/'complete.json')
    elapsed=complete['elapsed_s']
    assert elapsed>0
    items=folder/'items'
    n=3 if stage=='smoke' else POOLS[pool]
    cfg=js(folder/'run.json')
    assert cfg['model']==model and cfg['pool']==pool
    paths=[items/(uid+'.json') for uid in sorted(cfg['inputs'])]
    assert len(paths)==n
    digest=hashlib.sha256()
    records=[]
    windows=[]
    errors=collections.Counter()
    valid=thinking=positive_total=positive_locator=recovered=paid=attempts=rescues=lengths=rejected=0
    earliest=latest=None
    for path in paths:
        r=js(path)
        assert r['model']==model and str(r['id'])==path.stem
        assert r['input_sha256']==cfg['inputs'][r['id']]
        assert r['end']>=r['start']
        earliest=min(r['start'],earliest) if earliest else r['start']
        latest=max(r['end'],latest) if latest else r['end']
        valid+=int(r['valid'])
        positive_total+=int(r['reasoning_tokens']>0)
        positive_locator+=int(any(c['stage']=='locator' and c['reasoning_tokens']>0 for c in r['calls']))
        thinking+=int(any(c['stage']=='final' and c['reasoning_tokens']>0 for c in r['calls']))
        events=path.with_suffix('.requests.jsonl')
        raw=events.read_bytes()
        digest.update(raw)
        calls=[json.loads(s) for s in raw.splitlines() if s]
        windows.extend((e['start'],e['end']) for e in calls)
        errors.update(str(e.get('error') or e.get('status')) for e in calls if not e.get('usage'))
        attempts+=len(calls)
        paid_events=[e for e in calls if e.get('usage')]
        paid+=len(paid_events)
        blocked=r.get('rejected',[])
        assert all(e.get('status')==400 and e.get('code')=='invalid_prompt' and e in calls for e in blocked)
        if blocked:assert not r['valid']
        rejected+=len(blocked)
        assert len(paid_events)>=len(r['calls']) and (r['calls'] or blocked)
        assert all(c in paid_events for c in r['calls'])
        for e in paid_events:
            assert e['response_id'] not in seen and e['model'].startswith(model)
            assert e.get('service_tier') in (None,'default','auto')
            seen.add(e['response_id'])
            rescues+=int(e['rescue'])
            lengths+=int(e['finish']=='max_output_tokens')
        assert all(e['end']>=e['start'] and e['status']==200 for e in paid_events)
        assert sum(c['usage']['output_tokens'] for c in r['calls'])==r['output_tokens']
        assert sum(c['usage']['output_tokens_details']['reasoning_tokens'] for c in r['calls'])==r['reasoning_tokens']
        recovered+=int(len(r['calls'])>(2 if pool=='Clean150' else 1))
        records.extend(price(model,e['usage']) for e in paid_events)
    assert len(list(items.glob('*.requests.jsonl')))==n
    assert elapsed==latest-earliest
    assert valid==complete['valid'] and thinking==complete['thinking']
    if stage=='smoke':assert n==3
    merged=[]
    for a,b in sorted(windows):
        assert b>=a
        if not merged or a>merged[-1][1]:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)
    gaps=[y[0]-x[1] for x,y in zip(merged,merged[1:])]
    union=sum(b-a for a,b in merged)
    all_span=max(latest,merged[-1][1])-min(earliest,merged[0][0])
    assert all_span>=union-1e-7
    summed={key:sum(r[key] for r in records) for key in records[0]}
    return dict(pool=pool,reader=reader,model=model,stage=stage,n=n,valid=valid,thinking=complete['thinking'],gate=complete['gates'],
                attempts=attempts,receipts=paid,unmetered=attempts-paid,extra_call_items=recovered,
                any_reasoning_positive=positive_total,final_reasoning_positive=thinking,
                locator_reasoning_positive=positive_locator if pool=='Clean150' else None,
                every_call_positive=complete.get('every_call_positive'),rescues=rescues,lengths=lengths,
                **summed,wall_seconds=elapsed,wall_min=elapsed/60,source=str(folder.relative_to(ROOT)),
                all_attempts_span_s=all_span,api_window_union_s=union,max_gap_between_api_windows_s=max(gaps,default=0.),
                nonusage_errors=json.dumps(errors,sort_keys=True),rejected_requests=rejected,
                ledger_sha256=digest.hexdigest(),price_source=PRICING,cache_source=CACHE)


def costs():
    seen=set()
    rows=[probe(reader) for reader in MODELS]
    for reader in MODELS:
        for pool in POOLS:
            if reader=='Luna' and pool not in ('GAIA165','Clean150'):
                continue
            for prefix,stage in [('smoke3','smoke'),('read','read')]:
                folder=OUT/f'p61-{prefix}-{reader.lower()}-{pool}'
                if (folder/'complete.json').exists():
                    rows.append(ledger(folder,pool,reader,stage,seen))
    return rows


def profiles(cost_rows):
    """Construction overhead for cold starts. Existing historical profiles are reused on disk."""
    profile={}
    def add(pool,reader,minutes,usd=None,smoke_min=None,smoke_usd=None):
        profile[pool,reader]=(minutes,usd,smoke_min,smoke_usd)
    for pool,seconds in js(REPORTS/'12_14_runtime_audit/profile_totals.json').items():
        if pool in ('Controlled100','Terminal89','BFCL800'):
            add(pool,'DS',seconds/60)
    short=readcsv(REPORTS/'12_12_phase4_5/costs.csv')+readcsv(REPORTS/'12_12_phase5/costs.csv')
    for pool,names in [('Terminal89',('p45-read-terminal-l2-env-think','p5-recover-terminal-l2')),
                       ('BFCL800',('p5-read-bfcl-l2-cleanprompt',))]:
        old=[r for r in short if r['run'] in names]
        assert len(old)==len(names)
        usd=sum((float(r['cached_tokens'])*.003+(float(r['input_tokens'])-float(r['cached_tokens']))*.15+
                 float(r['output_tokens'])*.60)/1e6 for r in old)
        add(pool,'DS',profile[pool,'DS'][0],usd)
    for pool in ('GAIA165','TAU-Airline50','CORE45'):
        rows={r['stage']:r for r in readcsv(REPORTS/'12_15_phase6/costs.csv') if r['arm']==pool}
        add(pool,'DS',float(rows['read']['wall_min']),float(rows['read']['usd']),
            float(rows['smoke']['wall_min']),float(rows['smoke']['usd']))
    for r in cost_rows:
        if r['stage']!='read':
            continue
        pool,reader=r['pool'],r['reader']
        s,=[x for x in cost_rows if x['pool']==pool and x['reader']==reader and x['stage']=='smoke']
        add(pool,reader,r['wall_min'],r['usd'],s['wall_min'],s['usd'])
        if reader=='Astra' and (pool,'DS') in profile:
            terms=zip(profile[pool,'DS'],profile[pool,reader])
            add(pool,'Ensemble',*(a+b if a is not None and b is not None else None for a,b in terms))
    return profile


def self_test():
    u=dict(input_tokens=1_000,input_tokens_details={'cached_tokens':300,'cache_write_tokens':200,
            'cache_write_tokens_details':{'ttl_30m_tokens':150,'ttl_12h_tokens':50}},
            output_tokens=100,output_tokens_details={'reasoning_tokens':60})
    cost=price('gpt-6.3-astra',u)
    assert cost['regular_tokens']==500 and abs(cost['usd']-.01062)<1e-12
    assert abs(price('gpt-6-luna',u)['usd']-.00013425)<1e-12
    u['input_tokens']=300_500
    assert abs(price('gpt-6.3-astra',u)['usd']-4.81124)<1e-12


if __name__=='__main__':
    self_test()
    rows=costs()
    writecsv(REPORT/'openai_costs.csv',rows)
    for row in rows:
        print(row['pool'],row['reader'],row['stage'],row['receipts'],round(row['usd'],6))
