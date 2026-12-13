"""Recover only requests without a final model response. Keep invalid model outputs intact."""
import json,time
from paths import ROOT,DATA,lines,dump
OUT=ROOT/'outputs'
def available_rows(folder):
    by={}
    for candidate in [folder,*sorted(OUT.glob(folder.name+'-recovery-*')),*sorted(OUT.glob(folder.name+'-transport-retry*'))]:
        if (candidate/'items').is_dir():
            rows=(json.loads(p.read_text()) for p in (candidate/'items').glob('*.json'))
        else:rows=lines(candidate/'results.jsonl')
        for r in rows:
            uid=r['id'];prev=by.get(uid)
            if prev:
                assert r.get('input_sha256')==prev.get('input_sha256')
                if prev.get('finish') and r.get('finish'):raise ValueError('Duplicate paid completion '+uid)
                if prev.get('finish'):continue
            by[uid]=r
    return {uid:r for uid,r in by.items() if r.get('finish')}
def base_and_retries(folder,wait=False):
    expected=json.loads((folder/'run.json').read_text())['items']
    end=time.monotonic()+2700
    while True:
        try:
            by=available_rows(folder)
        except json.JSONDecodeError:
            if not wait or time.monotonic()>=end:raise
        else:
            if len(by)==expected:return list(by.values())
        if not wait or time.monotonic()>=end:raise RuntimeError('Missing responses in '+folder.name)
        time.sleep(10)
def repair():
    from rate import ARMS,run
    affected={}
    for name in sorted(ARMS,key=lambda x:x=='bfcl-l2-fullspec-think'):
        folder=OUT/('p45-read-'+name)
        while not (folder/'finished.json').is_file():time.sleep(10)
        base=lines(folder/'results.jsonl');missing={r['id'] for r in base if not r.get('finish')}
        if not missing:continue
        affected[name]=dict(original_missing=sorted(missing),attempts=[])
        for i in range(1,4):
            suffix='-transport-retry'+str(i);other=OUT/(folder.name+suffix)
            if not (other/'finished.json').exists():run(name,2,missing,suffix)
            rows=lines(other/'results.jsonl')
            assert set(r['id'] for r in rows)==missing
            missing={r['id'] for r in rows if not r.get('finish')}
            affected[name]['attempts'].append(dict(run=other.name,remaining=sorted(missing)))
            if not missing:break
        if missing:raise RuntimeError('Transport repair exhausted: '+str(len(missing)))
    dump(DATA/'transport_repairs.json',affected)
if __name__=='__main__':repair()
