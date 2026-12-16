"""Read-only Responses pipeline. Keep usage and visible answers, never authentication or deliberation."""
from pathlib import Path
import json,time,concurrent.futures as cf,sys,threading,os,stat,fcntl
import httpx
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'experiments'/p) for p in ('phase5_1','phase6')]
from readers import tree,checkout,LOCATE,SCORE
from protocol import sha,parse,atomic,RESCUE
from tasks import validate
from base import encode,js
O=ROOT/'outputs'
D=ROOT/'data'
END='https://api.openai.com/v1/responses'
MODELS={'astra':'gpt-6.3-astra','luna':'gpt-6-luna'}
SIZES={'Clean150':150,'Terminal89':89,'GAIA165':165,'TAU-Airline50':50,'CORE45':45}
PLAN=[(model,pool) for pool in SIZES for model in MODELS if model=='astra' or pool in ('Clean150','GAIA165')]
def append(path,entry):
    with path.open('a') as f:f.write(encode(entry)+'\n')
def tasks(pool,smoke):
    if pool=='Clean150':
        source=D/('verified-first100.json' if smoke else 'verified-clean-heldout150.json')
        path=O/('p51-smoke3-treefile2call' if smoke else 'p51-reader-treefile2call-dsflash-clean150')/'run.json'
        previous=js(path)
        assert previous['prompts']==[LOCATE,SCORE] and previous['manifest_sha256']==sha(source.read_bytes())
        # Only the issue may enter the model. The other three fields select the isolated checkout.
        for r in js(source)[:3 if smoke else 150]:
            task={k:r[k] for k in ('instance_id','image','base_commit','problem_statement')}
            yield task['instance_id'],task,sha(task['problem_statement'])
    elif pool=='Terminal89':
        orig=js(O/'p5-recover-terminal-l2/run.json')
        orig['input_sha256']={x['id']:x['input_sha256'] for x in js(D/'phase5/p5-recover-terminal-l2-merged.json')}
        for r in js(D/'phase4_5/terminal-env.json'):
            assert set(r['packet'])=={'initial_user_request','environment'}
            s=json.dumps(r['packet'],ensure_ascii=False)
            assert sha(s)==orig['input_sha256'][r['id']]
            yield r['id'],[dict(role='system',content=orig['system']),dict(role='user',content=s)],sha(s)
    else:
        orig=js(O/('p6-read-'+pool.lower()+'-ds')/'run.json')
        for r in js(D/'phase6/profile'/(pool+'.json')):
            validate(pool,r['packet'])
            s=encode(r['packet'])
            assert sha(s)==r['sha256']==orig['inputs'][r['id']]
            yield r['id'],[dict(role='system',content=orig['system']),dict(role='user',content=s)],sha(s)
def path(model,pool,smoke):
    return O/('p61-'+('smoke3' if smoke else 'read')+'-'+model+'-'+pool)
def setup(model,pool,smoke):
    folder=path(model,pool,smoke)
    rows=list(tasks(pool,smoke))
    assert len(rows)==(3 if pool=='Clean150' and smoke else SIZES[pool])
    if smoke:rows=rows[:3]
    else:assert js(path(model,pool,True)/'complete.json')['gates']
    assert len({uid for uid,_,_ in rows})==len(rows)
    cfg=dict(model=MODELS[model],pool=pool,smoke=smoke,endpoint=END,max_output_tokens=32768,effort='high',
             workers=8,timeout_s=360,inputs={u:h for u,_,h in rows},tools=[],public_only=True)
    (folder/'items').mkdir(parents=True,exist_ok=True)
    file=folder/'run.json'
    if file.exists():assert cfg==js(file)
    else:atomic(file,cfg)
    return rows
class Meter:
    def __init__(self,client,model,folder,uid):
        self.c=client;self.model=MODELS[model];self.root=folder/'items';self.uid=uid
        self.log=self.root/(uid+'.requests.jsonl');self.calls=[];self.count=0;self.rejected=[]
    def request(self,messages,tools,final):
        assert tools is None
        self.count+=1
        sh=sha(json.dumps(messages,ensure_ascii=False))
        cache=self.root/(self.uid+f'.call{self.count}.json')
        if cache.exists():
            prev=js(cache);assert sh==prev['sha256']
            self.calls.extend(prev['calls'])
            return dict(content=prev['text'])
        if self.log.exists():
            for e in map(json.loads,self.log.read_text().splitlines()):
                if e.get('code')=='invalid_prompt' and e['messages_sha256']==sh:
                    self.rejected.append(e);return dict(content='')
        seg=[]
        for rescue in (False,True):
            body=dict(model=self.model,input=messages,reasoning={'effort':'low' if rescue else 'high'},
                max_output_tokens=2048 if rescue else 32768,store=False)
            for attempt in range(8):
                entry=dict(start=time.time(),number=self.count,stage='final' if final else 'locator',
                    rescue=rescue,attempt=attempt+1,request_sha256=sha(encode(body)),messages_sha256=sh)
                try:
                    resp=self.c.post(END,json=body)
                    entry.update(end=time.time(),status=resp.status_code)
                    if resp.status_code!=200:
                        try:code=resp.json()['error'].get('code')
                        except Exception:code=None
                        entry.update(code=code)
                        if resp.status_code==400 and code=='invalid_prompt':
                            append(self.log,entry);self.rejected.append(entry);return dict(content='')
                        if resp.status_code not in (429,408,409) and resp.status_code<500 or code in ('insufficient_quota','billing_hard_limit_reached'):
                            append(self.log,entry);raise RuntimeError(('HTTP',resp.status_code,code))
                        resp.raise_for_status()
                    d=resp.json()
                    u=d['usage']; rt=u['output_tokens_details']['reasoning_tokens']
                    assert d['model'].startswith(self.model) and d.get('reasoning',{}).get('effort') in (None,body['reasoning']['effort'])
                    txt=''.join(p['text'] for x in d['output'] if x['type']=='message' for p in x.get('content',[]) if p['type']=='output_text')
                    reason=(d.get('incomplete_details') or {}).get('reason')
                    entry.update(usage=u,reasoning_tokens=rt,model=d['model'],response_id=d['id'],finish=reason or d['status'],
                                 service_tier=d.get('service_tier'),effort=body['reasoning']['effort'])
                    append(self.log,entry);seg.append(entry)
                    break
                except (httpx.HTTPError,ValueError) as exc:
                    append(self.log,entry|dict(end=time.time(),error=type(exc).__name__))
                    if attempt>=7:raise RuntimeError('transport retries exhausted') from None
                    time.sleep(min(60,2**(attempt+1)))
            if reason!='max_output_tokens' or rescue:break
            messages=[*messages]+([dict(role='assistant',content=txt)] if txt else [])+[dict(role='user',content=RESCUE if final else 'Your reasoning budget is finished. Now give only the requested JSON file list.')]
        self.calls.extend(seg)
        atomic(cache,dict(sha256=sh,calls=seg,text=txt))
        return dict(content=txt)
def read(job):
    model,pool,smoke,row=job
    uid,t,h=row;f=path(model,pool,smoke);dst=f/'items'/(uid+'.json')
    if dst.exists():
        obj=js(dst);assert obj['input_sha256']==h
        return obj
    start=time.time()
    try:
        with httpx.Client(proxy='http://127.0.0.1:9527',trust_env=False,timeout=360,headers={'Authorization':'Bearer '+KEY},follow_redirects=False) as client:
            m=Meter(client,model,f,uid)
            if pool=='Clean150':
                with checkout(t) as repo:
                    out=tree(repo,t['problem_statement'],m)
                    assert not repo.cmd('git','status','--porcelain') and m.count==2
                    prior=O/('p51-smoke3-treefile2call' if smoke else 'p51-reader-treefile2call-dsflash-clean150')/'tasks'/uid/'result.json'
                    assert out['tree_sha256']==js(prior)['tree_sha256'] and (m.calls+m.rejected)[0]['messages_sha256']==js(prior)['calls'][0]['messages_sha256']
                    out.update(clean=True,base_commit=t['base_commit'])
            else:
                text=m.request(t,None,True)['content']
                value,strict=parse(text)
                out=dict(value=value,strict=strict,final_text=text)
        valid=not m.rejected and out['value'] is not None and out.get('observed',1)>0
        out.update(id=uid,model=MODELS[model],pool=pool,start=start,end=time.time(),valid=valid,p=out['value']/100 if valid else None,
            calls=m.calls,rejected=m.rejected,output_tokens=sum(c['usage']['output_tokens'] for c in m.calls),reasoning_tokens=sum(c['reasoning_tokens'] for c in m.calls),
            n_calls=len(m.calls),input_sha256=h,gate_thinking=not m.rejected and all(c['reasoning_tokens']>0 for c in m.calls if not c['rescue']))
        atomic(dst,out)
        print(f.name,uid,valid,out['reasoning_tokens'],[c['reasoning_tokens'] for c in m.calls],flush=True)
        return out
    except Exception as e:
        print('failed',f.name,uid,type(e).__name__,str(e)[:90] if type(e)==RuntimeError else '',flush=True)
        raise
def finish(group,smoke,rows):
    f=path(*group,smoke)
    results=[js(f/'items'/(u+'.json')) for u,_,_ in rows]
    a=min(r['start'] for r in results);b=max(r['end'] for r in results)
    def ready(r):
        return r['reasoning_tokens']>0 and any(c['reasoning_tokens']>0 and c['stage']=='final' for c in r['calls'])
    summary=dict(total=len(rows),valid=sum(r['valid'] for r in results),thinking=sum(ready(r) for r in results),
       every_call_positive=sum(r['gate_thinking'] for r in results),
       gates=all(ready(r) and r['valid'] and r.get('clean',True) for r in results),
       start=a,end=b,elapsed_s=b-a,total_calls=sum(r['n_calls'] for r in results))
    if smoke and (f/'complete.json').exists() and 'every_call_positive' not in js(f/'complete.json'):
        atomic(f/'per_call_gate.json',js(f/'complete.json'))
    atomic(f/'complete.json',summary);print(f.name,summary,flush=True)
    return summary['gates']
def main(mode,groups):
    global KEY
    assert (ROOT.parent/'report/Read2Score/12_16_phase6_1/history_before.json').exists()
    cfg=ROOT/'.env.openai';assert not cfg.is_symlink() and stat.S_IMODE(cfg.stat().st_mode)==0o600
    KEY=cfg.read_text().strip().split('=',1)[1]
    if mode=='smoke':
        jobs={g:setup(*g,True) for g in groups}
        with cf.ThreadPoolExecutor(8) as p:
            futures=[p.submit(read,(*g,True,row)) for g,rows in jobs.items() for row in rows]
            for fut in futures:fut.result()
        for g,rows in jobs.items():finish(g,True,rows)
    elif mode=='read':
        for g in sorted(groups,key=lambda x:(x[1]=='Clean150',x[0]=='luna',SIZES[x[1]])):
            if not js(path(*g,True)/'complete.json')['gates']:print('blocked smoke',g);continue
            rows=setup(*g,False)
            with cf.ThreadPoolExecutor(8) as p:
                for _ in p.map(read,[(*g,False,row) for row in rows]):pass
            finish(g,False,rows)
if __name__=='__main__':
    mode=sys.argv[1]
    groups=[g for g in PLAN if len(sys.argv)==2 or '-'.join(g) in sys.argv[2:]]
    assert groups
    if mode=='audit':
        for g in groups:
            for smoke in (True,False):print(g,smoke,len(list(tasks(g[1],smoke))))
    else:
        with (ROOT/'experiments/phase6_1'/'.reader.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            main(mode,groups)
