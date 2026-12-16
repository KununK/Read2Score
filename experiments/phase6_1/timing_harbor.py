"""Verify cost telemetry against the exact public Harbor files used for Phase 5.2.

Only the scalar cost and SHA are kept. Stop fetching a system at its first missing bill.
"""
import collections
import concurrent.futures
import hashlib
import json
import math
import argparse
import threading
import time
from urllib.parse import quote

import httpx
from timing_cost import ROOT, REPORTS, REPORT, readcsv, writecsv, js

REV='572b2614be2c0cb2527e14f5b1e4026f1072e6c1'
BASE='https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/resolve/'+REV+'/'
RT=REPORTS/'12_14_runtime_audit'
D=ROOT/'data/phase6_1/timing_harbor'
THREAD=threading.local()


def requests():
    rows=collections.defaultdict(list)
    for r in readcsv(RT/'terminal_items.csv'):
        rows[r['agent']].append(r)
    assert len(rows)==62 and all(len(v)==89 for v in rows.values())
    eligible={a:lst for a,lst in rows.items() if all(r['total_s'] and float(r['total_s'])>0 for r in lst)}
    assert len(eligible)==59
    return eligible


def receipt(r,network):
    path=r['path']
    assert r['revision']==REV and path.startswith('submissions/terminal-bench/2.0/') and path.endswith('/result.json')
    assert '..' not in path.split('/') and len(r['sha256'])==64
    cache=D/(r['sha256']+'.json')
    if cache.exists():
        row=js(cache)
        assert row['sha256']==r['sha256'] and row['trial']==r['trial']
        return row
    if not network:
        return None
    if not hasattr(THREAD,'http'):
        THREAD.http=httpx.Client(trust_env=False,proxy='http://127.0.0.1:9527',follow_redirects=True,timeout=45)
    for attempt in range(4):
        try:
            response=THREAD.http.get(BASE+quote(path))
            response.raise_for_status()
            content=response.content
            break
        except httpx.HTTPError:
            if attempt==3:return None
            time.sleep(2**attempt)
    digest=hashlib.sha256(content).hexdigest()
    assert digest==r['sha256']
    d=json.loads(content)
    assert d['trial_name']==r['trial'] and d['started_at']==r['total_start'] and d['finished_at']==r['total_end']
    agent=d.get('agent_result') or {}
    cost=agent.get('cost_usd')
    if cost is not None:assert type(cost) in (float,int) and math.isfinite(cost) and cost>=0
    keys=[key for key in agent if 'cost' in key.lower() or 'usd' in key.lower()]
    rec=dict(agent=r['agent'],item=r['item'],trial=r['trial'],revision=REV,sha256=digest,
             cost_usd=cost,cost_fields=keys,input_tokens=agent.get('n_input_tokens'),output_tokens=agent.get('n_output_tokens'))
    tmp=cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec,ensure_ascii=False))
    tmp.replace(cache)
    return rec


def pull(source,network):
    a,rows=source
    bills=[]
    missing=''
    for r in rows:
        rec=receipt(r,network)
        if not rec:missing='unavailable';break
        if rec['cost_usd'] is None:missing='missing_cost_usd';break
        if rec['cost_usd']==0:missing='zero_cost_usd';break
        bills.append(rec)
    status=dict(agent=a,trial_checks=len(bills)+int(missing!='' and missing!='unavailable'),confirmed_positive_usd=len(bills),
                status=missing or 'complete',item_first_missing=r['item'] if missing else None,
                source_path=r['path'] if missing else None,source_sha256=r['sha256'] if missing else None)
    return status,bills


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--first-only',action='store_true')
    mode=cli.parse_args()
    D.mkdir(parents=True,exist_ok=True)
    todo=requests()
    with concurrent.futures.ThreadPoolExecutor(8) as workers:
      for cursor in range(1 if mode.first_only else 89):
        pending=[rows[cursor] for rows in todo.values()]
        if not pending:break
        results=list(workers.map(lambda x:receipt(x,True),pending))
        todo={r['agent']:todo[r['agent']] for r,s in zip(pending,results) if s and (s['cost_usd'] or 0)>0}
        print('items per submission',cursor+1,'still eligible',len(todo),flush=True)
    records=[pull(x,False)[0] for x in requests().items()]
    print(collections.Counter(x['status'] for x in records))
    writecsv(REPORT/'timing_harbor_coverage.csv',records)


if __name__=='__main__':
    main()
