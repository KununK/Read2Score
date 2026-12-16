"""Flatten verified HAL submission archives, retaining only labels, task clocks and leaf token counters."""
from hal_unpack import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback,ast
OUTPUT=SRC/'observations';OUTPUT.mkdir(exist_ok=True)
def load_price_source():
    p=ROOT/'external/hal-harness/hal/utils/weave_utils.py'
    nodes=ast.parse(p.read_text()).body
    fn=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='_normalize_usage')
    import typing
    values=vars(typing).copy()
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),values)
    return values['_normalize_usage']
normalize=load_price_source()
def timestamp(x):
    if not isinstance(x,str):return None
    try:return dt.datetime.fromisoformat(x.replace('Z','+00:00'))
    except ValueError:return None
def getmeta(p):
    with p.open('rb') as h:sha=hashlib.file_digest(h,'sha256').hexdigest()
    meta=next(e for e in json.loads((SRC/'tree.json').read_text()) if e['path']==p.name);assert sha==meta['lfs']['oid']
    x=unpack(p);conf=x.get('config') or {};arg=conf.get('agent_args') or {};r=x.get('results') or {}
    agent=conf.get('agent_name') or '';model=arg.get('model_name') or arg.get('model') or r.get('model_name') or ''
    uploads=re.findall(r'_(\d{10})[^_]*_UPLOAD',p.name)
    if not uploads:uploads=re.findall(r'(\d{10})',p.name)
    good=list(map(str,r.get('successful_tasks') or []));bad=list(map(str,r.get('failed_tasks') or []))
    if not good and not bad:
        for uid,record in (x.get('raw_eval_results') or {}).items():
            if not isinstance(record,dict):continue
            sc=record.get('score',record.get('reward'))
            if sc in (0,1): (good if sc else bad).append(str(uid))
    ids=set(good+bad);lat=r.get('latencies') or {};official={}
    for uid in ids:
        times=lat.get(uid) or {};start=timestamp(times.get('first_call_timestamp'));end=timestamp(times.get('last_call_timestamp'))
        value=times.get('total_time');valid=bool(start and end and isinstance(value,(int,float)) and value>=0 and abs((end-start).total_seconds()-value)<1e-4)
        official[uid]=dict(first=times.get('first_call_timestamp'),last=times.get('last_call_timestamp'),seconds=value if valid else None)
    log=x.get('raw_logging_results') or []
    if isinstance(log,dict):
        packed=[]
        for key,vals in log.items():
            if isinstance(vals,list):packed.extend(v for v in vals if isinstance(v,dict))
        log=packed
    children={z.get('parent_id') for z in log if isinstance(z,dict) and z.get('parent_id')}
    seen=set();counters=collections.defaultdict(lambda:collections.defaultdict(lambda:[0]*5));clock=collections.defaultdict(list);unknown=collections.Counter();num=0;badclock=0
    for row in log:
        if not isinstance(row,dict):continue
        rid=row.get('id')
        if rid and (rid in seen or rid in children):continue
        if rid:seen.add(rid)
        task=str(row.get('weave_task_id') or (row.get('attributes') or {}).get('weave_task_id'))
        usage=(row.get('summary') or {}).get('usage')
        if not usage:continue
        if isinstance(usage,list):usages=[(m,v) for blob in usage if isinstance(blob,dict) for m,v in blob.items()]
        elif isinstance(usage,dict):usages=list(usage.items())
        else:continue
        if task not in ids:unknown['unmapped_leaf']+=1;continue
        num+=1;start=timestamp(row.get('started_at'));end=timestamp(row.get('ended_at'))
        if start and end and end>=start:clock[task].append((start.isoformat(),end.isoformat()))
        else:badclock+=1
        for m,v in usages:
            if not isinstance(v,dict):continue
            v=dict(v)
            if 'prompt_tokens_details' in v and not v['prompt_tokens_details']:v['prompt_tokens_details']={}
            vals=normalize(v)
            if all(x is None or isinstance(x,(int,float)) for x in vals):
                totals=counters[task][m]
                for i,z in enumerate(vals):totals[i]+=z or 0
                totals[4]+=1
            else:unknown['invalid_usage']+=1
    for task,stamps in clock.items():
        a=min(timestamp(z[0]) for z in stamps);b=max(timestamp(z[1]) for z in stamps)
        official[task].update(leaf_first=a.isoformat(),leaf_last=b.isoformat(),leaf_window=(b-a).total_seconds())
    flags={}
    for rec in (conf,x.get('metadata') or {},r):
        for k,v in rec.items():
            if re.search(r'leak|missing_stop|no_stop|contaminat|invalid_run|stop_fail|early_stop',k,re.I) and isinstance(v,(str,bool,int)) and v:flags[k]=str(v)[:80]
    meta=dict(source=p.name,sha256=sha,benchmark=conf.get('benchmark_name',''),date=conf.get('date',''),upload=int(uploads[-1]) if uploads else 0,
                scaffold=agent,model=model,effort=arg.get('reasoning_effort',''),reasoning_keys=[k for k in arg if re.search(r'effort|think|reason|budget',k)],git=(x.get('git_info') or {}).get('commit',''),flags=flags,
                accuracy=r.get('accuracy'),successful=good,failed=bad,usage=counters,columns=sorted(r),raw_logs=len(log),leaf_calls=num,
                unavailable=dict(unknown),official_usd=x.get('total_cost',r.get('total_cost')),raw_labels=len(x.get('raw_eval_results') or {}),badclock=badclock,clocks=official)
    # Extract secondary evidence from the same decrypted in-memory object.
    import hal_task_metrics,hal_meter,hal_gaia_metadata
    hal_task_metrics.one(p,x,meta)
    if hal_meter.fallback_needed(meta):hal_meter.attach(OUTPUT/(p.stem+'.json'),x,meta)
    if p.name.startswith('gaia_'):
        (SRC/'gaia_schema').mkdir(exist_ok=True)
        (SRC/'gaia_schema'/(p.stem+'.json')).write_text(json.dumps(hal_gaia_metadata.check(p,x)))
    return meta
def one(p):
    dst=OUTPUT/(p.stem+'.json')
    if dst.exists():return
    info=getmeta(p);tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(info,ensure_ascii=False));tmp.replace(dst)
def collect():
    todo=[p for p in sorted(SRC.glob('*.zip'),key=lambda x:x.stat().st_size) if not (OUTPUT/(p.stem+'.json')).exists()]
    if not todo:return
    with ProcessPoolExecutor(max_workers=3) as ex:
        jobs={ex.submit(one,p):p for p in todo}
        for f in as_completed(jobs):
            try:f.result();print('decrypted',jobs[f].name,flush=True)
            except Exception as e:print('error',jobs[f].name,type(e).__name__,traceback.extract_tb(e.__traceback__)[-1].lineno,flush=True)
if __name__=='__main__':
    while True:
        collect()
        if '--watch' not in sys.argv or len(list(OUTPUT.glob('*.json')))==150:break
        time.sleep(12)
