"""One tool-free probability per public packet; persist token accounting, never deliberation."""
import argparse,os,time,threading,re,requests,json
from concurrent.futures import ThreadPoolExecutor
from dotenv import dotenv_values
from paths import ROOT,P4,DATA,dump,digest
SYSTEM=json.loads((ROOT/'outputs/p4-read-bfcl-official/run.json').read_text())['system']
END='https://api.deepseek.com/chat/completions'
ARMS={'terminal-l1-think':('terminal','base',True),'terminal-l2-env-think':('terminal','env',True),'bfcl-l0-think':('bfcl','base',True),'bfcl-l1-initstate-think':('bfcl','init',True),'bfcl-l2-fullspec-think':('bfcl','full',True),'terminal-l0-capmatch':('terminal','base',False),'bfcl-l0-capmatch':('bfcl','base',False)}
def packets(bench,level):
    if level=='base':
        for r in json.loads((P4/(bench+'-input.json')).read_text()):
            pkt={'initial_user_request':r['text']}
            if bench=='bfcl':pkt['initial_tool_schemas']=r['schemas']
            yield r['id'],pkt
    else:
        for r in json.loads((DATA/(bench+'-'+level+'.json')).read_text()):yield r['id'],r['packet']
def run(arm,workers,only=None,suffix=''):
    bench,level,think=ARMS[arm];rows=[(uid,pkt) for uid,pkt in packets(bench,level) if only is None or uid in only];out=ROOT/'outputs'/('p45-read-'+arm+suffix);out.mkdir(exist_ok=False);(out/'items').mkdir()
    key=os.getenv('DEEPSEEK_API_KEY') or dotenv_values(ROOT/'.env')['DEEPSEEK_API_KEY'];local=threading.local()
    dump(out/'run.json',dict(arm=arm,started=time.time(),system=SYSTEM,model='deepseek-flash',thinking=think,max_tokens=16384,temperature=0,workers=workers,items=len(rows),endpoint=END))
    def work(pair):
        uid,pkt=pair;msg=json.dumps(pkt,ensure_ascii=False);start=time.time();attempts=[]
        body=dict(model='deepseek-flash',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=msg)],temperature=0,max_tokens=16384,thinking={'type':'enabled' if think else 'disabled'})
        if think:body['reasoning_effort']='high'
        if not hasattr(local,'client'):local.client=requests.Session()
        result=dict(id=uid,input_sha256=digest(msg),valid=False,p=0,output_tokens=0,reasoning_tokens=0,thought_observed=False)
        for attempt in range(8 if only is not None else 5):
            try:
                resp=local.client.post(END,json=body,headers={'Authorization':'Bearer '+key},timeout=(15,360));http=resp.status_code;rec={'http':http};attempts.append(rec)
                if http>=400:
                    try: upstream=resp.json().get('error',{})
                    except ValueError: upstream={}
                    rec.update(error_type=str(upstream.get('type',''))[:100],error_code=str(upstream.get('code',''))[:100],
                               retry_after=resp.headers.get('Retry-After',''))
                    if only is not None:print('HTTP',http,uid,rec.get('error_type'),rec.get('error_code'),rec.get('retry_after'),flush=True)
                if http in (401,402,403):raise RuntimeError('Upstream credential or payment failure')
                resp.raise_for_status();j=resp.json();choice=j['choices'][0];usage=j['usage'];m=choice['message'];visible=re.sub(r'<think>.*?</think>','',m.get('content') or '',flags=re.S).strip()
                valid=bool(re.fullmatch(r'(?:100|[1-9]?[0-9])',visible));rec['usage']=usage
                result.update(valid=valid,p=int(visible)/100 if valid else 0,output_tokens=usage['completion_tokens'],reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',0),thought_observed=bool(m.get('reasoning_content') or m.get('reasoning') or '<think>' in (m.get('content') or '')),finish=choice.get('finish_reason'),model=j.get('model'))
                break
            except (ValueError,KeyError,requests.RequestException) as exc:
                attempts.append({'error':type(exc).__name__})
                if isinstance(exc,requests.HTTPError) and exc.response.status_code==400:break
                if only is not None and isinstance(exc,requests.HTTPError) and exc.response.status_code==429:
                    header=exc.response.headers.get('Retry-After','');delay=float(header) if header.isdigit() else min(55,12+9*attempt);time.sleep(min(60,max(5,delay)))
                elif attempt<(7 if only is not None else 4):time.sleep(min(45,2**attempt))
        result.update(seconds=time.time()-start,attempts=attempts);dump(out/'items'/(uid+'.json'),result);return result
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(workers) as pool,(out/'results.jsonl').open('x',buffering=1) as f:
        for i,fu in enumerate(as_completed([pool.submit(work,r) for r in rows]),1):
            f.write(json.dumps(fu.result())+'\n')
            if i%100==0:print(arm,i,flush=True)
    dump(out/'finished.json',dict(time=time.time()))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arms',nargs='+',choices=ARMS);parser.add_argument('--workers',type=int,default=8);a=parser.parse_args()
    with ThreadPoolExecutor(len(a.arms)) as ex:list(ex.map(lambda arm:run(arm,a.workers),a.arms))
