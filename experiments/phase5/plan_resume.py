"""Continue the same subscription queue under its existing lock, including transport-only repairs."""
import fcntl
import json
from pathlib import Path
from protocol import OUT,DATA,PLAN,TAGS,atomic
from receipts5 import missing,accepted
from swe import arm

from quota import monthly_codes as confirmed_exhaustion

def run():
    with (DATA/'plan.lock').open('a') as lock:
        # The first process owns the token plan until all its threads have stopped.
        fcntl.flock(lock,fcntl.LOCK_EX)
        for model in PLAN:
            tag=TAGS[model]+'-think'
            smoke=OUT/('p5-smoke3-'+tag);folder=OUT/('p5-reader-'+tag+'-clean150')
            try:
                if not (smoke/'gates.json').exists() or not all(json.loads((smoke/'gates.json').read_bytes()).values()):
                    arm(model,True,True)
            except RuntimeError:
                rows=[json.loads(f.read_bytes()) for f in smoke.glob('tasks/*/result.json')]
                codes=confirmed_exhaustion(rows)
                if model=='deepseek-v4-pro' and codes:
                    atomic(DATA/'deepseek-v4-pro-quota.json',dict(confirmed_monthly_quota=True,codes=codes,completed=0))
                    return
                raise
            if not (folder/'gates.json').exists():
                arm(model,True,False)
            originals=sorted(folder.glob('tasks/*/result.json'))
            if len(originals)<150 and model=='deepseek-v4-pro':
                saved=[json.loads(p.read_bytes()) for p in originals];codes=confirmed_exhaustion(saved)
                if codes:
                    recovered={r['instance_id'] for p,r in map(accepted,originals) if not missing(r,p.parent)}
                    ids=json.loads((folder/'run.json').read_bytes())['ids']
                    atomic(DATA/'deepseek-v4-pro-quota.json',dict(confirmed_monthly_quota=True,codes=codes,completed=len(recovered),missing=sorted(set(ids)-recovered)))
                    return
            assert len(originals)==150
            for attempt in range(4):
                accepted_rows=[accepted(p) for p in originals]
                lost=[r['instance_id'] for p,r in accepted_rows if missing(r,p.parent)]
                if not lost:break
                codes=confirmed_exhaustion([r for _,r in accepted_rows])
                if model=='deepseek-v4-pro' and codes:
                    atomic(DATA/'deepseek-v4-pro-quota.json',dict(confirmed_monthly_quota=True,codes=codes,completed=150-len(lost),missing=lost))
                    return
                if attempt==3:raise RuntimeError(f'{model}: transport unresolved for {len(lost)} items')
                index=1+len(list(OUT.glob('p5-repair-'+tag+'-clean150-a[0-9][0-9]')))
                arm(model,True,False,lost,index)
            print('verified full subscription arm',model,flush=True)
if __name__=='__main__':run()
