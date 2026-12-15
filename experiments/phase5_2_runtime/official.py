"""Fetch only fixed-revision official receipts; retain scalar telemetry and content digests."""
from common import *
import collections, concurrent.futures as cf, math, threading, time, requests
from urllib.parse import quote
H='https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/resolve/'
BF='https://raw.githubusercontent.com/HuanzhiMao/BFCL-Result/'
P=D/'phase4';S=P/'sources';tls=threading.local()
def fetch(url):
    if not hasattr(tls,'s'):tls.s=requests.Session()
    for i in range(8):
        try:
            r=tls.s.get(url,timeout=(12,100))
            if r.status_code==404:return None
            r.raise_for_status();return r.content
        except requests.RequestException:
            if i==7:raise
            time.sleep(min(100,max(int(r.headers.get('retry-after','0')) if 'r' in locals() and r.headers.get('retry-after','0').isdigit() else 0,2**i)))
def fingerprint(b):return hashlib.sha256(b).hexdigest()
def atomic(p,o):
    t=p.with_suffix('.tmp');dump(t,o);t.replace(p)
def parallel(jobs,fn,n):
    failures=[]
    with cf.ThreadPoolExecutor(n) as ex:
        futs={ex.submit(fn,j):i for i,j in enumerate(jobs)}
        for i,f in enumerate(cf.as_completed(futs),1):
            try:f.result()
            except Exception as e:failures.append((futs[f],type(e).__name__,str(e)[:190]))
            if i%100==0:print(i,len(jobs),'errors',len(failures),flush=True)
    if failures:raise RuntimeError(failures[:10])
def harbor():
    rev=(P/'hf.rev').read_text().strip();base=S/'terminal-results';sub=base/'submissions/terminal-bench/2.0'
    candidates=collections.defaultdict(list);locked=rows(P/'terminal-trials.csv');agents={r['agent'] for r in locked};jobs=[]
    for f in sorted(sub.glob('*/*/result.json')):
        agent=f.parent.parent.name
        if agent not in agents:continue
        v=js(f);cfg=f.with_name('config.json');config=js(cfg) if cfg.exists() else {}
        job=str(f.parent.relative_to(base))
        jobs.append(dict(agent=agent,job=job,start=v.get('started_at'),end=v.get('finished_at'),wall_s=duration(v.get('started_at'),v.get('finished_at')),workers=(config.get('orchestrator') or {}).get('n_concurrent_trials',config.get('n_concurrent_trials')),result_sha256=digest(f),config_sha256=digest(cfg) if cfg.exists() else None))
        for e in v.get('stats',{}).get('evals',{}).values():
            for label,uids in e.get('reward_stats',{}).get('reward',{}).items():
                for uid in uids:candidates[agent,uid,float(label)].append(job)
    cache=ARCH/'terminal';cache.mkdir(parents=True,exist_ok=True);write(R/'terminal_jobs.csv',jobs)
    def one(r):
        key=r['agent']+'/'+r['trial'];p=cache/(fingerprint(key.encode())+'.json')
        if p.exists() and js(p).get('reason')!='official trial file absent':return
        opts=sorted(set(candidates[r['agent'],r['trial'],float(r['label'])]));assert opts
        records=[];rejected=[];tried=set()
        def read_trial(job,rel):
            if rel in tried:return
            tried.add(rel);url=H+rev+'/'+quote(rel);b=fetch(url)
            if b is None:return
            j=json.loads(b)
            reward=(j.get('verifier_result') or {}).get('rewards',{}).get('reward')
            if j.get('trial_name')!=r['trial'] or reward is not None and float(reward)!=float(r['label']):
                rejected.append(dict(path=rel,reported_trial=j.get('trial_name'),reported_reward=reward,sha256=fingerprint(b)));return
            x=dict(**r,job=job,revision=rev,path=rel,sha256=fingerprint(b),reason='')
            for tag,stage in [('total',j),('agent',j.get('agent_execution') or {}),('verifier',j.get('verifier') or {})]:
                a=stage.get('started_at');z=stage.get('finished_at');x[tag+'_start']=a;x[tag+'_end']=z;x[tag+'_s']=duration(a,z)
                if a and z and x[tag+'_s'] is None:x['reason']+='negative '+tag+';'
            x['cross_date']=bool(x['total_start'] and x['total_end'] and x['total_start'][:10]!=x['total_end'][:10])
            x['over_24h']=bool((x['total_s'] or 0)>86400)
            records.append(x)
        for job in opts:read_trial(job,job+'/'+r['trial']+'/result.json')
        if not records:
            # Several submissions re-used another trial's result.json inside the named
            # directory. Accept an alternate path only for the identical internal trial ID.
            index=ARCH/'terminal-index';index.mkdir(exist_ok=True)
            for job in sorted(j['job'] for j in jobs if j['agent']==r['agent']):
                dest=index/(fingerprint(job.encode())+'.json')
                if not dest.exists():
                    url='https://huggingface.co/api/datasets/harborframework/terminal-bench-2-leaderboard/tree/'+rev+'/'+quote(job)
                    b=fetch(url)
                    if b:
                        tmp=dest.with_suffix('.'+str(threading.get_ident())+'.tmp');tmp.write_bytes(b);tmp.replace(dest)
                if not dest.exists():continue
                for e in js(dest):
                    if e['type']=='directory' and e['path'].split('/')[-1].rpartition('__')[0]==r['trial'].rpartition('__')[0]:
                        read_trial(job,e['path']+'/result.json')
        if len(records)>1 and len({(t['total_start'],t['total_end'],t['agent_s'],t['verifier_s']) for t in records})>1:
            atomic(p,dict(**r,reason='ambiguous duplicate trial timestamps',sources=[t['sha256'] for t in records]));return
        atomic(p,records[0] if records else dict(**r,reason='no exact trial ID / label in archived task result files',path='|'.join(opts),rejected=rejected,checked_paths=sorted(tried)))
    parallel(locked,one,16)
    out=[js(cache/(fingerprint((r['agent']+'/'+r['trial']).encode())+'.json')) for r in locked];write(R/'terminal_items.csv',out)
def numeric(x):
    if isinstance(x,list):
        return sum((numeric(v) for v in x),[])
    return [x]
def field(value):
    ls=numeric(value);ok=ls and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in ls)
    return (sum(ls),len(ls),sum(v==0 for v in ls)) if ok else (None,None,None)
def bfcl():
    rev=(P/'BFCL-Result.rev').read_text().strip();snap=js(P/'bf_archive.json');assert snap['commit']==rev
    a={r['agent'] for r in rows(P/'bfcl-matrix.csv')};tasks={}
    for f in (S/'gorilla').rglob('BFCL_v4_multi_turn_*.json'):
        for l in f.read_bytes().splitlines():
            if l.strip():
                x=json.loads(l);tasks[x['id']]=len(x['question'])
    assert len(tasks)==800
    tree=js(S/'BFCL-Result-2bcce9646dff3093a235670a3e4b71650f360e70-True.json');assert not tree['truncated']
    files=[e for e in tree['tree'] if len(e['path'].split('/'))==4 and e['path'].split('/')[0]=='result' and e['path'].split('/')[1] in a and any(e['path'].endswith('_multi_turn_'+c+'_result.json') for c in ['base','miss_func','miss_param','long_context'])]
    assert len(files)==436
    cache=ARCH/'bfcl';cache.mkdir(parents=True,exist_ok=True)
    def one(e):
        p=cache/(e['sha']+'.json')
        if p.exists():return
        path=snap['date']+'/'+e['path'];b=fetch(BF+rev+'/'+quote(path));assert b and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==e['sha']
        out=[];fingerprint_val=fingerprint(b)
        for line in b.splitlines():
            if not line.strip():continue
            x=json.loads(line);uid=x['id'];assert uid in tasks
            lat,n,z=field(x.get('latency'));tin=field(x.get('input_token_count'))[0];tout=field(x.get('output_token_count'))[0]
            log=x.get('inference_log');entries=[v for turn in log if isinstance(turn,dict) for k,v in turn.items() if k.startswith('step_') and isinstance(v,list)] if isinstance(log,list) else []
            counts=[sum(isinstance(h,dict) and h.get('role')=='tool' for h in st) for st in entries]
            answered=x.get('result');rs=sum(len(t) for t in answered) if isinstance(answered,list) and all(isinstance(t,list) for t in answered) else None
            ok=lat is not None and lat>0 and z==0 and (rs is None or rs==n)
            out.append(dict(agent=e['path'].split('/')[1],item=uid,turns=tasks[uid],logged_turns=len(answered) if isinstance(answered,list) else None,
                            inference_steps=rs,tool_steps=sum(c>0 for c in counts) if entries else None,tool_responses=sum(counts) if entries else None,
                            model_latency_s=lat if ok else None,reported_latency_sum_s=lat,latency_entries=n,zero_entries=z,input_tokens=tin,output_tokens=tout,
                            reason='' if ok else 'missing, zero, invalid or incomplete latency',path=path,sha256=fingerprint_val))
        assert len({r['item'] for r in out})==len(out)
        atomic(p,out)
    parallel(files,one,8)
    out=[r for f in files for r in js(cache/(f['sha']+'.json'))];write(R/'bfcl_items.csv',out)
if __name__=='__main__':{'terminal':harbor,'bfcl':bfcl}[sys.argv[1]]()
