"""Durable per-item recovery. Do not resubmit a task with a metered completion, including length stops."""
import argparse,json,time,re,os
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from dotenv import dotenv_values
import requests
from paths import ROOT,DATA,dump,digest
from rate import SYSTEM,END,packets
OUT=ROOT/'outputs';BASE='p45-read-bfcl-l2-fullspec-think'
def index():
    rows={}
    for d in [OUT/BASE,*sorted(OUT.glob(BASE+'-recovery*')),*sorted(OUT.glob(BASE+'-transport-retry*'))]:
        for f in (d/'items').glob('*.json'):
            r=json.loads(f.read_text())
            if r.get('finish'):
                if r['id'] in rows:raise ValueError('Duplicate paid completion: '+r['id'])
                rows[r['id']]=r
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--probe',action='store_true');ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    assert re.fullmatch(r'[a-z0-9-]+',a.name)
    folder=OUT/(BASE+'-recovery-'+a.name);folder.mkdir();(folder/'items').mkdir()
    known=index();rows=[(i,p) for i,p in packets('bfcl','full') if i not in known]
    if a.probe:rows=rows[:1]
    key=os.getenv('DEEPSEEK_API_KEY') or dotenv_values(ROOT/'.env')['DEEPSEEK_API_KEY']
    dump(folder/'run.json',dict(arm='bfcl-l2-fullspec-think',model='deepseek-flash',system=SYSTEM,max_tokens=16384,thinking=True,temperature=0,
                                workers=a.workers,items=len(rows),already_received=len(known),started=time.time(),endpoint=END))
    def read(pair):
        uid,p=pair;msg=json.dumps(p,ensure_ascii=False)
        req={'model':'deepseek-flash','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':msg}],'temperature':0,'max_tokens':16384,
             'thinking':{'type':'enabled'},'reasoning_effort':'high'}
        r=dict(id=uid,input_sha256=digest(msg),p=0,valid=False,output_tokens=0,reasoning_tokens=0,thought_observed=False,attempts=[]); start=time.time()
        for _ in range(1 if a.probe else 3):
            try:
                h=requests.post(END,json=req,headers={'Authorization':'Bearer '+key},timeout=(15,360));receipt={'http':h.status_code};r['attempts'].append(receipt)
                if h.status_code>=400:
                    try: err=h.json().get('error') or {}
                    except ValueError: err={}
                    receipt.update(error_code=str(err.get('code',''))[:100],error_type=str(err.get('type',''))[:100],
                                   retry_after=h.headers.get('Retry-After',''),balance_error='balance' in str(err.get('message','')).lower())
                    if h.status_code in (401,402,403,400) or a.probe:break
                    time.sleep(30);continue
                j=h.json();u=j['usage'];receipt['usage']=u;c=j['choices'][0];m=c['message'];v=re.sub(r'<think>.*?</think>','',m.get('content') or '',flags=re.S).strip()
                good=bool(re.fullmatch(r'(?:100|[1-9]?[0-9])',v))
                r.update(p=int(v)/100 if good else 0,valid=good,finish=c['finish_reason'],output_tokens=u['completion_tokens'],
                         reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens',0),
                         thought_observed=bool(m.get('reasoning_content') or m.get('reasoning') or '<think>' in (m.get('content') or '')),model=j['model'])
                break
            except requests.RequestException as exc:r['attempts'].append({'error':type(exc).__name__})
        r['seconds']=time.time()-start;dump(folder/'items'/(uid+'.json'),r);return r
    halted=False
    with ThreadPoolExecutor(a.workers) as pool,(folder/'results.jsonl').open('x',buffering=1) as log:
        it=iter(rows);pending={}
        def take():
            pair=next(it,None)
            if pair:pending[pool.submit(read,pair)]=pair[0]
        for _ in range(a.workers):take()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future];r=future.result();log.write(json.dumps(r)+'\n')
                if not r.get('finish'):
                    print(r['id'],[(v.get('http'),v.get('error_code'),v.get('error_type'),v.get('balance_error')) for v in r['attempts']],flush=True)
                    if any(v.get('http') in (401,402,403) for v in r['attempts']):halted=True
                if not halted:take()
    dump(folder/'finished.json',dict(time=time.time(),halted=halted))
    print('Effective L2 receipts:',len(index()),flush=True)
if __name__=='__main__':main()
