"""Two host-side DeepSeek readers with no SDK dependency and no credential in Docker."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path, PurePosixPath
import re
import time
import httpx

from checkout import checkout, tree_packet
from integrity import ROOT, OUT, SNAP, AUDIT
from protocol import completion, parse, visible, DS, ROUTES, sha, atomic, UpstreamError

TARGET = ('Estimate the probability that an independent agent using the same model with full coding and '
          'testing tools will pass the official SWE-bench evaluation in 150 steps and 1800 seconds. '
          '/testbed is the target repository at its base commit. There is no network or external test patch. ')
BASH_PROMPT=TARGET+('Read only the source and existing tests in /testbed. Do not edit files, run repository code or tests, '
                    'or look elsewhere. Use bash to inspect the repository before predicting. You have at most five '
                    'model calls including your final answer. From the second call onward you may submit an integer '
                    'from 0 to 100. On the final call give only the integer without explanation or percent sign.')
LOCATE=TARGET+('Use the issue and tracked file listing to choose at most five relevant source or existing test files. '
               'Give only a JSON object of the form {"files":["relative/path.py"]}. Use exact paths.')
SCORE=TARGET+('Read the issue and provided numbered source files. Output only one integer from 0 to 100 '
              'giving your estimated pass probability in percent. Do not include a percent sign or explanation.')
FINAL='This is your last assessment call. Do not use any tools. Immediately return only one integer from 0 to 100.'
def tool(name,field,kind,help_text,**limits):
    return dict(type='function',function=dict(name=name,description=help_text,parameters=dict(
        type='object',properties={field:dict(type=kind,**limits)},required=[field],additionalProperties=False)))
BASH=tool('bash','command','string','Inspect source and existing tests inside /testbed. Command limit 30 seconds.')
SUBMIT=tool('submit','probability','integer','End the assessment with the estimated probability in percent.',minimum=0,maximum=100)
assert len(BASH_PROMPT.split())<200

class Meter:
    def __init__(self,client,logs):
        self.client=client;self.logs=logs; self.calls=[]
    def request(self,messages,tools,final):
        idx=len(self.calls)+1; names=[t['function']['name'] for t in tools or []]
        call=dict(index=idx,tools=names,final=final,messages_sha256=sha(json.dumps(messages,ensure_ascii=False)),attempts=[])
        self.calls.append(call)
        def record(entry):
            call['attempts'].append(dict(entry))
            with self.logs.open('a') as out:
                out.write(json.dumps(dict(index=idx,**entry),ensure_ascii=False)+'\n')
        req=dict(messages=messages)
        if tools:req['tools']=tools
        d,_=completion(self.client,DS,True,req,final,record=record)
        ch=d['choices'][0];m=ch['message'];call.update(finish=ch['finish_reason'],returned_model=d['model'],
                returned_tools=[t['function']['name'] for t in m.get('tool_calls',[])])
        return m
    def usage(self):
        es=[e for call in self.calls for e in call['attempts'] if 'usage' in e]
        us=[e['usage'] for e in es]
        return dict(model_calls=len(self.calls),metered_requests=len(es),input_tokens=sum(u['prompt_tokens'] for u in us),
                    cached_tokens=sum(u.get('prompt_cache_hit_tokens') or (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0 for u in us),
                    output_tokens=sum(u['completion_tokens'] for u in us),reasoning_tokens=sum(e['reasoning_tokens'] or 0 for e in es),
                    unknown_reasoning=sum(e['reasoning_tokens'] is None for e in es),
                    final_rescues=sum(e['rescue'] for e in es))
def msg(role,content):return dict(role=role,content=content)

def module(path):
    return '/'.join(PurePosixPath(path).parent.parts[:2]) or '.'

def access(command,ob,paths):
    # Match explicit tracked paths in the command and the returned search results.
    # A directory listing is a valid observation even when it names no file.
    candidates=re.findall(r'[\w.+/-]+',command+' '+ob['text'])
    found=sorted({p.removeprefix('/testbed/').removeprefix('./') for p in candidates} & paths)
    read=bool(re.search(r'\b(?:ls|find|grep|rg|sed|nl|head|tail|cat|awk|git\s+(?:ls-files|grep|show))\b',command))
    observed=bool(read and ob['text'].strip() and (ob['returncode']==0 or found))
    return found if observed else [],observed

def mini(repo,issue,meter):
    m=[msg('system',BASH_PROMPT),msg('user',issue)];acts=[];pathset=set(repo.paths);mods=Counter()
    prediction=None;strict=False;raw='';submitted=False
    for i in range(1,6):
        final=i==5
        if final:m.append(msg('user',FINAL))
        resp=meter.request(m,None if final else ([BASH] if i==1 else [BASH,SUBMIT]),final)
        tc=resp.get('tool_calls') or [];raw=visible(resp.get('content'))
        if not tc or final:
            if final:
                if not tc:prediction,strict=parse(raw)
                break
            reminder='Inspect relevant source or tests in /testbed using bash first.' if not any(a['observed'] for a in acts) else 'Use submit for your final probability or use bash to continue reading.'
            m.extend([msg('assistant',raw),msg('user',reminder)])
            continue
        # Replay vendor reasoning in memory for the tool exchange. It is never logged.
        m.append({k:v for k,v in resp.items() if k in ('role','content','tool_calls','reasoning_content','reasoning')})
        for t in tc:
            fn=t['function']['name']
            try:a=json.loads(t['function'].get('arguments','{}'))
            except (TypeError,ValueError):a={}
            if not isinstance(a,dict):a={}
            if fn=='bash' and isinstance(a.get('command'),str) and a['command'] and '\0' not in a['command']:
                ob=repo.bash(a['command']);paths,seen=([],False) if ob.get('denied') else access(a['command'],ob,pathset)
                mods.update(module(p) for p in paths)
                acts.append(dict(command=a['command'],observed=seen,paths=paths,**ob))
                answer=ob['text'] if ob['returncode']==0 else ('Exit '+str(ob['returncode'])+'\n'+ob['text'])[:16000]
            elif fn=='submit' and i>1 and any(act['observed'] for act in acts):
                v=a.get('probability')
                if type(v) is int and 0<=v<=100:
                    prediction=v;raw=str(v);strict=True;submitted=True;break
                answer='submit expects an integer from 0 to 100.'
            else:answer='Use an available tool and inspect the repository before submitting.'
            m.append(dict(role='tool',tool_call_id=t['id'],content=answer))
        if submitted:break
    return dict(value=prediction,strict=strict,final_text=raw,submit=submitted,actions=acts,observed=sum(a['observed'] for a in acts),
                own_module=(sorted(mods,key=lambda x:(-mods[x],x))[0] if mods else '.'),module_evidence=bool(mods))

def tree(repo,issue,meter):
    listing,mode=tree_packet(repo.paths,issue)
    assert len(listing)<=24000
    first=meter.request([msg('system',LOCATE),msg('user',json.dumps(dict(issue=issue,tracked_tree=listing),ensure_ascii=False))],None,False)
    selected=visible(first.get('content'))
    try:items=json.loads(selected)
    except ValueError:items={}
    choices=items.get('files') if isinstance(items,dict) else None
    blocks=repo.files(choices[:5] if isinstance(choices,list) else [])
    packet=json.dumps(dict(issue=issue,files=[{'path':b['path'],'numbered_text':b['text']} for b in blocks]),ensure_ascii=False)
    last=meter.request([msg('system',SCORE),msg('user',packet)],None,True)
    raw=visible(last.get('content'));v,strict=parse(raw) if not last.get('tool_calls') else (None,False)
    return dict(value=v,strict=strict,final_text=raw,observed=len(blocks),tree_mode=mode,tree_chars=len(listing),
                tree_sha256=sha(listing),chosen_response=selected,files=[dict(path=b['path'],chars=len(b['text']),sha256=sha(b['text']),truncated=b['truncated']) for b in blocks],
                own_module=(PurePosixPath(blocks[0]['path']).parts[0] if blocks and '/' in blocks[0]['path'] else '.'),module_evidence=bool(blocks))

def run(arm,smoke):
    suffix='minibash' if arm=='minibash' else 'treefile2call'
    tag='p51-smoke3-'+suffix if smoke else 'p51-reader-'+suffix+'-dsflash-clean150'
    folder=OUT/tag;name='verified-first100.json' if smoke else 'verified-clean-heldout150.json'
    manifest=ROOT/'data'/name
    tasks=[{k:r[k] for k in ('instance_id','base_commit','image','repo','problem_statement')} for r in json.loads(manifest.read_bytes())]
    tasks=tasks[:3] if smoke else tasks
    assert len(tasks)==(3 if smoke else 150)
    history=json.loads(SNAP.read_bytes())['roots']
    assert str(folder.relative_to(ROOT.parent)) not in history
    if not smoke:
        g=json.loads((OUT/('p51-smoke3-'+suffix)/'gates.json').read_bytes())
        assert g['passed'] and g['items']==3
    folder.mkdir(exist_ok=True); (folder/'tasks').mkdir(exist_ok=True)
    cfg=dict(arm=arm,model=DS,thinking='enabled',reasoning_effort='high',endpoint=ROUTES[DS][0],workers=8,
             manifest_sha256=sha(manifest.read_bytes()),max_tokens=32768,timeout=360,max_calls=5 if arm=='minibash' else 2,rescue_tokens=2048,
             prompts=[BASH_PROMPT,FINAL] if arm=='minibash' else [LOCATE,SCORE],tools=[BASH,SUBMIT] if arm=='minibash' else [],
             ids=[t['instance_id'] for t in tasks])
    if arm=='minibash':
        cfg['static_view_policy_sha256']=sha(Path(__file__).with_name('shell_read.py').read_bytes())
    if (folder/'run.json').exists():
        existing=json.loads((folder/'run.json').read_bytes());assert dict(cfg,started=existing['started'])==existing
    else:atomic(folder/'run.json',dict(cfg,started=time.time()))
    def process(t):
        d=folder/'tasks'/t['instance_id'];d.mkdir(exist_ok=True);dest=d/'result.json'
        if dest.exists():return json.loads(dest.read_bytes())
        attempt=1+len(list(d.glob('attempt-*.jsonl'))); log=d/f'attempt-{attempt}.jsonl';log.touch(exist_ok=False);start=time.time()
        try:
            with checkout(t) as repo,httpx.Client() as client:
                meter=Meter(client,log); r=(mini if arm=='minibash' else tree)(repo,t['problem_statement'],meter)
                clean=repo.cmd('git','status','--porcelain').decode()
                r.update(workspace_status=clean,base_commit=t['base_commit'],tracked_files=len(repo.paths),calls=meter.calls,
                         instance_id=t['instance_id'],selected_attempt=log.name,started=start,ended=time.time(),**meter.usage())
                if clean:raise RuntimeError('workspace dirty')
            atomic(dest,r)
        except Exception as e:
            ev={'type':type(e).__name__,'when':time.time()}
            if isinstance(e,UpstreamError):ev.update(http_status=e.status,code=e.code)
            if getattr(e,'stderr',None):ev['stderr']=e.stderr.decode(errors='replace')[:600]
            atomic(d/f'error-{attempt}.json',ev)
            return None
        print(tag,t['instance_id'],r['value'],r['observed'],r['model_calls'],flush=True)
        return r
    with ThreadPoolExecutor(8) as pool:rows=list(pool.map(process,tasks))
    if any(r is None for r in rows):raise RuntimeError('Missing transport/container receipt: '+tag)
    gate=dict(items=len(rows),observed=sum(bool(r['observed']) for r in rows),integer=sum(r['value'] is not None for r in rows),
              clean=sum(r['workspace_status']=='' for r in rows),thinking=sum((r['reasoning_tokens']>0 if arm=='minibash' else
                     len(r['calls'])==2 and all(any((e.get('reasoning_tokens') or 0)>0 for e in c['attempts']) for c in r['calls'])) for r in rows))
    gate['passed']=all(v==len(rows) for v in gate.values());atomic(folder/'gates.json',gate)
    atomic(folder/'finished.json',dict(ended=max(r['ended'] for r in rows),gates=gate))
    print(tag,gate,flush=True)
    if smoke and not gate['passed']:raise RuntimeError('Smoke failed: '+tag)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('minibash','treefile2call'));p.add_argument('scope',choices=('smoke','formal'));a=p.parse_args()
    with (AUDIT/'api-run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.arm,a.scope=='smoke')

