"""Only metered HTTP attempts contribute tokens. Subscription credits and GPU time stay separate."""
import json
from pathlib import Path
from collections import Counter
from protocol import DATA,OUT,DS,DASH,LOCAL,PLAN,ROOT,REPORT,ROUTES,parse
from receipts5 import accepted,final_value,missing
from evaluate_phase5 import csvout,records,HISTORY
DS_PRICE='https://api-docs.deepseek.com/zh-cn/quick_start/pricing/'
DASH_PRICE='https://help.aliyun.com/zh/model-studio/qwen4-35b-a3b'
def summarize():
    costs=[];gates=[]
    grounded=DATA/'grounding.json'
    verified={(r['run'],r['id']):r['verified'] for r in json.loads(grounded.read_bytes())} if grounded.is_file() else {}
    for d in sorted(OUT.glob('p5-*')):
        if (d/'service.json').exists():
            cfg=json.loads((d/'service.json').read_text());stop=d/'released.json'
            if stop.exists():
                end=json.loads(stop.read_text())
                costs.append(dict(run=d.name,model=LOCAL,basis='GPU allocation, includes startup',gpu_hours=(end['stopped']-cfg['started'])*len(cfg['uuids'])/3600,released=end['released']))
            continue
        cfg=json.loads((d/'run.json').read_text()) if (d/'run.json').exists() else None
        if not cfg:continue
        model=cfg['model'];ledger=[];files=[];rows=[]
        if (d/'items').is_dir():
            files=list(d.glob('items/*.json'))
            for file in d.glob('items/*.requests.jsonl'):
                ledger.extend(json.loads(x) for x in file.read_text().splitlines())
            rows=[json.loads(f.read_text()) for f in files]
        else:
            files=list(d.glob('tasks/*/result.json'));rows=[json.loads(f.read_text()) for f in files]
            for r in rows:
                number,strict=final_value(r,d/'tasks'/r['instance_id'])
                r.update(valid=number is not None,strict=strict)
                ledger.extend(e for c in r['model_requests'] for e in c.get('attempts',[]))
            gatepath=d/'gates.json'
            gates.append(dict(run=d.name,model=model,scope='smoke' if d.name.startswith('p5-smoke3-') else 'transport repair' if d.name.startswith('p5-repair-') else 'Clean150',
                   expected=len(cfg['ids']),n=len(rows),valid=sum(r['valid'] for r in rows),strict=sum(r['strict'] for r in rows),strict_rate=sum(r['strict'] for r in rows)/len(rows) if rows else '',
                   no_successful_observation=sum(not r['repo_views'] for r in rows),unverified_repo_actions=sum(not verified.get((d.name,r['instance_id']),bool(r['repo_views'])) for r in rows),single_call=sum(r['model_calls']==1 for r in rows),
                   think_positive=sum((r['reasoning_tokens'] or 0)>0 for r in rows),forced_final=sum(r['forced_final_call'] for r in rows),
                   missing_reasoning_fields=sum(r.get('reasoning_counts_missing',0) for r in rows),
                   items_with_timeout=sum(any('Timeout' in str(e.get('error','')) for c in r['model_requests'] for e in c.get('attempts',[])) for r in rows),
                   clean=sum(r.get('workspace_status')==[] for r in rows),upstream_fail=sum(not r['upstream_success'] for r in rows),transport_missing=sum(missing(r,d/'tasks'/r['instance_id']) for r in rows),
                   gates=json.dumps(json.loads(gatepath.read_text())) if gatepath.is_file() else ''))
            if d.name.startswith('p5-reader-') and len(files)==len(cfg['ids']):
                selected=[(p,r) for p,r in map(accepted,files) if not missing(r,p.parent)]
                values=[final_value(r,p.parent) for p,r in selected]
                n=len(selected)
                unsolicited=[c for p,r in selected for c in r['model_requests']
                             if c.get('index')==5 and not c['tools'] and c.get('tool_calls')]
                gates.append(dict(run=d.name,model=model,scope='Clean150 effective',expected=len(cfg['ids']),n=n,
                         valid=sum(v is not None for v,s in values),strict=sum(s for v,s in values),
                         strict_rate=sum(s for v,s in values)/n if n else '',
                         no_successful_observation=sum(not r['repo_views'] for p,r in selected),
                         unverified_repo_actions=sum(not verified.get((p.parents[2].name,r['instance_id']),bool(r['repo_views'])) for p,r in selected),
                         single_call=sum(r['model_calls']==1 for p,r in selected),forced_final=sum(r['forced_final_call'] for p,r in selected),
                         clean=sum(r.get('workspace_status')==[] for p,r in selected),transport_missing=len(files)-n,
                         accepted_repairs=sum(p.parents[2]!=d for p,r in selected),
                         reserved_final_deadlines=sum(bool(r.get('residual_final_deadline')) for p,r in selected),
                         no_tools_final_returned_tool_calls=len(unsolicited),
                         unsolicited_final_tools=json.dumps(Counter(t for c in unsolicited for t in c['tool_calls']),sort_keys=True)))
        us=[e['usage'] for e in ledger if 'usage'in e]
        cached=sum(u.get('prompt_cache_hit_tokens') or (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0 for u in us)
        inc=sum(u['prompt_tokens'] for u in us);out=sum(u['completion_tokens'] for u in us)
        fee,basis,source='','Token Plan subscription; invoice credit allocation unavailable',''
        if model==LOCAL:basis='local inference; physical GPU-hours in service row'
        if model in (DS,DASH):
            miss,hit,output=(1,.02,4) if model==DS else (.4,.02,2.4)
            fee=((inc-cached)*miss+cached*hit+out*output)/1e6
            source=DS_PRICE if model==DS else DASH_PRICE
            basis='official weekend/off-peak list price' if model==DS else 'Beijing list price before discounts'
        endpoint=ROUTES[model][0] if model!=LOCAL else cfg.get('api_base')
        returned=sorted({c['returned_model'] for r in rows for c in r.get('model_requests',[]) if c.get('returned_model')})
        costs.append(dict(run=d.name,model=model,returned_model=' | '.join(returned),endpoint=endpoint,workers=cfg.get('workers'),basis=basis,price_source=source,n=len(rows),valid=sum(r['valid'] for r in rows),
                 http_attempts=len(ledger),receipts=len(us),unmetered_http_attempts=len(ledger)-len(us),rescues=sum(e.get('rescue',False) and 'usage'in e for e in ledger),
                 primary_length=sum(not e.get('rescue') and e.get('finish_reason')=='length' for e in ledger),
                 input_tokens=inc,cached_tokens=cached,output_tokens=out,reported_reasoning_tokens=sum(e.get('reasoning_tokens') or 0 for e in ledger),
                 fee_estimate_yuan=fee,wall_seconds=max(0,max((f.stat().st_mtime for f in files),default=0)-(d/'run.json').stat().st_mtime),
                 item_seconds=sum(r.get('elapsed_seconds',0) for r in rows)))
    items=records(REPORT/'items.csv')
    for arm in HISTORY:
        items_a=[r for r in items if r['pool']=='Clean150' and r['reader']==arm]
        if not items_a:continue
        rows=[json.loads((ROOT/r['source']).read_bytes()) for r in items_a]
        inc=sum(r['input_tokens'] for r in rows);out=sum(r['output_tokens'] for r in rows)
        hit=sum(r['prompt_cache_hit_tokens'] for r in rows)
        costs.append(dict(run=arm,model=arm,scope='reused historic receipts, no new requests',n=len(rows),valid=sum(r['valid']=='True' for r in items_a),
            basis='historical comparable Flash rate' if arm.startswith('DS') else 'historical local vLLM',
            input_tokens=inc,output_tokens=out,cached_tokens=hit,http_attempts=sum(len(r['model_requests']) for r in rows),
            fee_estimate_yuan=(inc-hit+.02*hit+4*out)/1e6 if arm.startswith('DS') else '',
            item_seconds=sum(r.get('elapsed_seconds',0) for r in rows)))
    csvout(REPORT/'costs.csv',costs);csvout(REPORT/'gates.csv',gates)
    return costs,gates
