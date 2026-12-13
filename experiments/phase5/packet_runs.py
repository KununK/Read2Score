"""Recover only Phase 4.5 length receipts, with byte-exact request provenance."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import httpx
from protocol import ROOT, DATA, OUT, DS, atomic, sha, completion, parse, UpstreamError
sys.path.insert(1,str(ROOT/'experiments/phase4_5'))
from rate import packets, SYSTEM

ARMS={
    'terminal-l1':('terminal','base','p45-read-terminal-l1-think',89,9),
    'terminal-l2':('terminal','env','p45-read-terminal-l2-env-think',89,28),
    'bfcl-l2':('bfcl','full','p45-read-bfcl-l2-fullspec-think',800,20)}
CLEAN=SYSTEM.replace('Use only the initial information.','Use only the provided unlabelled task specification (scripted user turns, initial state, and tool schemas).')
assert CLEAN!=SYSTEM
def history(name):
    folder=OUT/name
    saved={}
    for src in [folder,*sorted(OUT.glob(name+'-recovery-*')),*sorted(OUT.glob(name+'-transport-retry*'))]:
        for file in (src/'items').glob('*.json'):
            r=json.loads(file.read_bytes())
            if r.get('finish'):
                assert r['id'] not in saved
                saved[r['id']]=(r,file)
    return saved
def load_arm(arm, clean):
    bench,lvl,old,n,cut=ARMS[arm]
    raw=history(old);rows=[]
    assert len(raw)==n
    for uid,pkt in packets(bench,lvl):
        r,f=raw[uid]; msg=json.dumps(pkt,ensure_ascii=False)
        assert r['input_sha256']==sha(msg)
        selected=(not r['valid'] and r['finish']=='length')
        rows.append((uid,msg,f,selected))
    assert len(rows)==n and sum(x[3] for x in rows)==cut
    return rows
def run(arm,clean,workers, dry):
    rows=load_arm(arm,clean)
    tag='p5-read-bfcl-l2-cleanprompt' if clean else 'p5-recover-'+arm
    dest=OUT/tag
    eligible=[r for r in rows if clean or r[3]]
    print(tag,len(eligible),flush=True)
    if dry:return
    prior=json.loads((DATA/'history-before.json').read_text())
    assert str(dest.relative_to(ROOT.parent)) not in prior['roots']
    dest.mkdir(exist_ok=True); (dest/'items').mkdir(exist_ok=True);(dest/'errors').mkdir(exist_ok=True)
    sysmsg=CLEAN if clean else SYSTEM
    cfg=dict(arm=arm,system=sysmsg,model=DS,workers=workers,max_tokens=32768,rescue_tokens=2048,
             input_sha256={r[0]:sha(r[1]) for r in eligible})
    if (dest/'run.json').exists():assert json.loads((dest/'run.json').read_text())==cfg
    else: atomic(dest/'run.json',cfg)
    def work(row):
        uid,msg,f,_=row; path=dest/'items'/(uid+'.json')
        if path.is_file():
            found=json.loads(path.read_bytes())
            assert found['id']==uid and found['input_sha256']==sha(msg) and found['system_sha256']==sha(sysmsg)
            return
        start=time.time();payload=dict(temperature=0,messages=[{'role':'system','content':sysmsg},{'role':'user','content':msg}])
        log=dest/'items'/(uid+'.requests.jsonl')
        def append(entry):
            with log.open('a') as stream:stream.write(json.dumps(entry)+'\n')
        with httpx.Client() as client:
            try: result,meter=completion(client,DS,True,payload,True,record=append)
            except UpstreamError as exc:
                atomic(dest/'errors'/(uid+'.json'),dict(status=exc.status,code=exc.code,when=time.time()))
                return
        choice=result['choices'][0];number,strict=parse(choice['message'].get('content'))
        atomic(path,dict(id=uid,input_sha256=sha(msg),system_sha256=sha(sysmsg),original_receipt_sha256=sha(f.read_bytes()),
            valid=number is not None,strict=strict,p=number/100 if number is not None else None,
            finish=choice['finish_reason'],returned_model=result.get('model'),output_tokens=sum(i['usage']['completion_tokens'] for i in meter if 'usage'in i),
            reasoning_tokens=sum(i.get('reasoning_tokens') or 0 for i in meter),calls=sum('usage'in i for i in meter),
            elapsed_seconds=time.time()-start,source=tag))
    with ThreadPoolExecutor(workers) as pool:list(pool.map(work,eligible))
    merged=[]
    for uid,msg,old,selected in rows:
        path=dest/'items'/(uid+'.json') if selected or clean else old
        if not path.is_file():continue
        r=json.loads(path.read_bytes())
        merged.append(dict(r,source_path=str(path.relative_to(ROOT)),source_sha256=sha(path.read_bytes()),
                           original_path=str(old.relative_to(ROOT)),original_sha256=sha(old.read_bytes())))
    atomic(DATA/(tag+'-merged.json'),merged)
    outcome=dict(expected=len(rows),received=len(merged),valid=sum(r['valid'] for r in merged))
    atomic(dest/'coverage.json',outcome);print(tag,outcome,flush=True)
    if len(merged)!=len(rows): raise RuntimeError('Transport receipts missing: '+tag)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=[*ARMS,'clean','audit','all'])
    a=parser.parse_args()
    for arm in ([*ARMS,'clean'] if a.arm in ('audit','all') else [a.arm]):
        run('bfcl-l2' if arm=='clean' else arm,arm=='clean',8,a.arm=='audit')
