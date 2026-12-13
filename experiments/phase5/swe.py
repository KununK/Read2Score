"""Host-only phase-five relay and item-level checkpoints. Containers retain the default tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
from socketserver import UnixStreamServer
import sys
from threading import Thread,Event
from types import SimpleNamespace
import time
import httpx
from protocol import ROOT,OUT,DATA,LOCAL,PLAN,DASH,TAGS,atomic,routing,completion,UpstreamError,parse,sha,visible

sys.path.insert(0,str(ROOT))
from src import task_run
from assessment import assess,FINAL_INSTRUCTION
CODE=Path(__file__).resolve().parent
TEMPLATE=(ROOT/'src/prompts/repo_prob.txt').read_text().rstrip('\n')
assert TEMPLATE.count('You may answer early.')==1
PROMPT=TEMPLATE.replace('You may answer early.','Inspect the relevant source and existing test files in /testbed before giving your final answer.').replace('{target_steps}','150').replace('{target_seconds}','1800').replace('{max_calls}','5')
native_command=task_run.task_command
def command(*args,**kwargs):
    cmd=native_command(*args,**kwargs)
    i=cmd.index('--entrypoint')
    cmd[i:i]=task_run.mount(CODE/'container_entry.py','/run/read2score/container_entry.py')
    script=next(i for i,s in enumerate(cmd) if isinstance(s,str) and 'exec /opt/read2score-python/' in s)
    cmd[script]=cmd[script].replace('python3.12 -B /run/read2score/openhands_runner.py','python3.12 -B /run/read2score/container_entry.py')
    return cmd
task_run.task_command=command
def make_relay(on,tokenizer):
    @contextmanager
    def relay(sock,credential,session_token,calls,*,model,endpoint,timeout):
        assert endpoint==routing(model,on)[0]
        memory={}
        class Relay(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def answer(self,code,data):
                blob=json.dumps(data).encode()
                self.send_response(code);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(blob)));self.end_headers()
                try:self.wfile.write(blob)
                except (BrokenPipeError,ConnectionResetError):pass
            def do_POST(self):
                if self.path not in ('/v1/chat/completions','/chat/completions') or not compare_digest(self.headers.get('Authorization',''),'Bearer '+session_token):
                    return self.answer(403,{'error':{'message':'unauthorized'}})
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<=8*1024*1024:return self.answer(400,{'error':{'message':'payload size'}})
                req=json.loads(self.rfile.read(size)); index=len(calls)+1
                if req.get('model')!=model or index>5 or req.get('stream'):return self.answer(400,{'error':{'message':'request shape'}})
                if index==1:
                    req['tools']=[t for t in req['tools'] if t['function']['name'] in ('terminal','file_editor','task_tracker')]
                if index==5:
                    req.pop('tools',None);req.pop('tool_choice',None)
                for m in req['messages']:
                    toolcalls=m.get('tool_calls') or []
                    if m['role']=='assistant' and toolcalls:
                        k=toolcalls[0].get('id')
                        if k in memory:m.update(memory[k])
                names=[t['function']['name'] for t in req.get('tools') or []]
                call={'index':index,'tools':names,'max_tokens':32768}
                calls.append(call)
                try:
                    data,ledger=completion(client,model,on,req,index==5,tokenizer=tokenizer)
                    choice=data['choices'][0];m=choice['message']
                    call.update(http_status=200,attempts=ledger,finish_reason=choice.get('finish_reason'),returned_model=data.get('model'))
                    u=[e['usage'] for e in ledger if 'usage' in e]
                    call['usage']={k:sum(x.get(k) or 0 for x in u) for k in ('completion_tokens','prompt_tokens')}
                    call['usage']['prompt_cache_hit_tokens']=sum(x.get('prompt_cache_hit_tokens') or (x.get('prompt_tokens_details') or {}).get('cached_tokens') or 0 for x in u)
                    call['tool_calls']=[t['function']['name'] for t in m.get('tool_calls') or []]
                    replay={k:m[k] for k in ('reasoning_content','reasoning') if m.get(k)}
                    for t in m.get('tool_calls') or []:memory[t['id']]=replay
                    m.pop('reasoning',None);m.pop('reasoning_content',None)
                    if m.get('content'):m['content']=visible(m['content'])
                    if index==5:
                        text=m.get('content') or '';last=text.splitlines()[-1].strip() if text else ''
                        call['visible_final']=dict(visible_chars=len(text),sha256=sha(text),strict=parse(text)[1],
                                                   last_line=last if len(last)<=128 and re.search(r'\d',last) else '')
                    if index==5 and choice['finish_reason']=='length':
                        # SDK must expose the final text. Original finish reasons stay in the physical ledger.
                        choice['finish_reason']='stop'
                    self.answer(200,data)
                except UpstreamError as exc:
                    call.update(http_status=exc.status or 502,attempts=exc.ledger,error=exc.code)
                    self.answer(exc.status or 502,{'error':{'message':'Phase 5 upstream request failed','code':exc.code}})
                except Exception as exc:
                    call.update(error=type(exc).__name__)
                    self.answer(502,{'error':{'message':'Phase 5 protocol failure'}})
        with httpx.Client(trust_env=model!=LOCAL) as client, UnixStreamServer(str(sock),Relay) as server:
            sock.chmod(0o666)
            thread=Thread(target=server.serve_forever,daemon=True);thread.start()
            try:yield
            finally:server.shutdown();thread.join()
    return relay

def repo_views(task):
    actions={}; good=[]
    for line in (task/'container.log').read_text(errors='replace').splitlines():
        if not line.startswith('P5_AUDIT '):continue
        r=json.loads(line[9:])
        if r['kind']=='action':
            actions[r['id']]=r;continue
        if r.get('error') or r['id'] not in actions:continue
        arg=actions[r['id']]['args'];cmd=arg.get('command') or '';path=arg.get('path') or ''
        if r['tool']=='file_editor':
            ok=cmd=='view' and (path=='/testbed' or path.startswith('/testbed/'))
        else:
            cwd=r.get('cwd') or '/testbed'
            ok=(r['exit_code']==0 and (cwd=='/testbed' or cwd.startswith('/testbed/'))
                and bool(re.search(r'(?:^|[;&|\n]\s*)\s*(?:git\s+)?(?:cat|sed|head|tail|ls|find|rg|grep|nl|awk|tree|less|show|ls-files)\b',cmd))
                and not re.search(r'(?:^|\s)/(?!testbed(?:/|\s|$)|dev/null)\w',cmd))
        if ok:good.append(r['id'])
    return good

def arm(model,on,smoke,repair_ids=None,repair_index=1):
    tag=('qwen38-27b' if model==LOCAL else TAGS[model])+('-think' if on else '-nothink')
    folder=OUT/(('p5-smoke3-'+tag) if smoke else ('p5-reader-'+tag+'-clean150'))
    if repair_ids:
        folder=OUT/('p5-repair-'+tag+'-clean150-a'+str(repair_index).zfill(2))
    pinned=json.loads((DATA/'history-before.json').read_text())['roots']
    assert str(folder.relative_to(ROOT.parent)) not in pinned
    folder.mkdir(exist_ok=True);(folder/'tasks').mkdir(exist_ok=True)
    manifest=ROOT/'data'/('verified-first100.json' if smoke else 'verified-clean-heldout150.json')
    tasks=json.loads(manifest.read_text())[:3 if smoke else 150];workers=3 if model in PLAN else 6
    if repair_ids:
        tasks=[t for t in tasks if t['instance_id'] in repair_ids]
        assert len(tasks)==len(repair_ids)
        workers=1 if model==LOCAL else workers
    url,_=routing(model,on)
    args=SimpleNamespace(model=model,python_runtime=task_run.PORTABLE_PYTHON,api_base=url,max_steps=150,
                         timeout=14400 if repair_ids else 3600,output=folder,assessment_prompt=PROMPT,final_instruction=FINAL_INSTRUCTION,
                         max_calls=5,max_output_tokens=32768,output_format='prob',no_thinking=not on)
    tokenizer=None
    if model==LOCAL:
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(os.environ['P5_TOKENIZER'])
    task_run.model_relay=make_relay(on,tokenizer)
    cfg=dict(model=model,thinking=on,workers=workers,api_base=url,max_calls=5,request_timeout=360,max_tokens=32768,
             rescue_tokens=2048,assessment_prompt=PROMPT,manifest_sha256=sha(manifest.read_bytes()),ids=[t['instance_id'] for t in tasks])
    if (folder/'run.json').exists(): assert json.loads((folder/'run.json').read_text())==cfg
    else:atomic(folder/'run.json',cfg)
    stop_quota=Event()
    def work(task):
        if stop_quota.is_set():return None
        uid=task['instance_id'];td=folder/'tasks'/uid;td.mkdir(exist_ok=True);file=td/'result.json'
        cached=file.exists()
        if cached:
            r=json.loads(file.read_text())
        else:
            r=assess(task,args,'')
        r['repo_views']=repo_views(td)
        seen=[e for c in r['model_requests'] for e in c.get('attempts',[]) if 'usage' in e]
        known=[e['reasoning_tokens'] for e in seen if e['reasoning_tokens'] is not None]
        r['reasoning_tokens']=sum(known) if known else None
        r['reasoning_counts_missing']=len(seen)-len(known)
        val,strict=parse(r.get('raw_final_response'))
        ok=r['status'] in ('completed','invalid_output') and r.get('workspace_status')==[]
        r.update(valid=ok and val is not None,p=val/100 if ok and val is not None else None,strict=ok and strict,
                 upstream_success=bool(seen) and all(c.get('http_status')==200 for c in r['model_requests']))
        if not cached:atomic(file,r)
        if model=='deepseek-v4-pro':
            from quota import monthly_codes
            codes=monthly_codes([r])
            if codes:
                stop_quota.set()
                atomic(folder/'quota-'+uid+'.json',{'codes':codes,'id':uid})
        print(tag,uid,r['status'],len(r['repo_views']),r['reasoning_tokens'],flush=True)
        return r
    with ThreadPoolExecutor(workers) as pool: rows=[r for r in pool.map(work,tasks) if r is not None]
    gates=dict(repo=len(rows)==len(tasks) and all(r['repo_views'] for r in rows),thinking=all(r['reasoning_tokens'] is not None and (r['reasoning_tokens']>0 if on else r['reasoning_tokens']==0 and not r['reasoning_counts_missing']) for r in rows),
               integer=all(r['valid'] for r in rows),clean=all(r.get('workspace_status')==[] for r in rows))
    atomic(folder/'gates.json',gates)
    if smoke and not all(gates.values()):raise RuntimeError('Smoke gate: '+str(gates))
    return len(rows)==len(tasks) and all(r['upstream_success'] for r in rows)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('channel',choices=['plan','dash','local-on','local-off'])
    a=parser.parse_args();lock=(DATA/(a.channel+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for m in (PLAN if a.channel=='plan' else [DASH] if a.channel=='dash' else [LOCAL]):
        on=a.channel!='local-off'
        arm(m,on,True)
        if not arm(m,on,False):raise RuntimeError('Upstream coverage incomplete: '+m)
if __name__=='__main__':main()
