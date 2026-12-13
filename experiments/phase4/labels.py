"""Only the scoring stage reads gold/status data; the numerical reader runs independently."""
from fetch_public import *
from collections import defaultdict,Counter
import csv
def dump(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def bf():
    valid=[]; audit=[]
    ids=[r['id'] for r in json.loads((D/'bfcl-input.json').read_text())]
    snap=json.loads((D/'bf_archive.json').read_text())
    for model in sorted({s.split('/')[1] for s in snap['scores']}):
        row={'agent':model}
        reason=''
        try:
            for c in cats:
                expected={i for i in ids if i.startswith(c+'_')}; assert len(expected)==200
                file=CACHE/'BFCL-Result'/snap['date']/'score'/model/'multi_turn'/('BFCL_v4_'+c+'_score.json')
                with file.open() as f:
                    h=json.loads(next(f));errs=[]
                    for l in f:
                        if not l.strip():continue
                        x=json.loads(l);assert x['valid']==False and x['id'] in expected;errs.append(x['id'])
                assert len(errs)==len(set(errs))==200-h['correct_count'] and h['total_count']==200 and abs(h['accuracy']-h['correct_count']/200)<1e-8
                row.update({i:int(i not in set(errs)) for i in expected})
        except (OSError,ValueError,AssertionError,KeyError) as e:reason=type(e).__name__
        if not reason: valid.append({k:row[k] for k in ['agent']+ids})
        audit.append({'agent':model,'included':not reason,'reason':reason})
    dump(D/'bfcl-matrix.csv',valid);dump(D/'bfcl-coverage.csv',audit);print('bfcl',len(valid),len(ids))
def tb():
    ids=[r['id'] for r in json.loads((D/'terminal-input.json').read_text())];allow=set(ids)
    base=CACHE/'terminal-results/submissions/terminal-bench/2.0'
    valid=[]; audit=[];mean=[];trialrows=[]; r2=[]
    for k in htree(rev('hf'),'submissions/terminal-bench/2.0'):
        if k['type']!='directory':continue
        agent=k['path'].split('/')[-1];seen={};exc=set();reason='';n=0
        for f in sorted((base/agent).glob('*/result.json')):
            cfg=f.with_name('config.json')
            datasets=json.loads(cfg.read_text()).get('datasets',[]) if cfg.exists() else []
            if any(x.get('version')=='2.1' or 'terminal-bench-2-1' in str(x.get('name','')) for x in datasets):reason='other version';break
            if re.search(r'(?:bench|tb)[-_ ]?(?:v)?2[.]1',f.parent.name,re.I):reason='other version';break
            for run,stats in json.loads(f.read_text()).get('stats',{}).get('evals',{}).items():
                for v,names in stats.get('reward_stats',{}).get('reward',{}).items():
                    for uid in names:
                        item=uid.rpartition('__')[0];item='install-windows-3.11' if item=='install-windows-3-11' else item; assert float(v) in (0,1)
                        if uid in seen and seen[uid]!=(item,float(v)):reason='conflicting trial';break
                        seen[uid]=(item,float(v))
                for names in stats.get('exception_stats',{}).values():exc.update(names)
        by=defaultdict(list)
        for uid,(item,v) in seen.items():by[item].append((uid,v))
        # Only use explicit verifier rewards. Never assign an infrastructure exception a zero.
        if set(by)!=allow and not reason:reason='missing or extra task'
        if not reason:
            # Label-blind SHA order, one trial per item per system; second trial for sensitivity if available.
            order=lambda z:hashlib.sha256(('phase4|'+z[0]).encode()).digest()
            for ls in by.values():ls.sort(key=order)
            valid.append({'agent':agent,**{i:int(by[i][0][1]) for i in ids}})
            mean.append({'agent':agent,**{i:sum(v for _,v in by[i])/len(by[i]) for i in ids}})
            if all(len(by[i])>=2 for i in ids):r2.append({'agent':agent,**{i:int(by[i][1][1]) for i in ids}})
            for i in ids:trialrows.append(dict(agent=agent,item=i,trial=by[i][0][0],label=by[i][0][1],explicit_trials=len(by[i])))
        audit.append(dict(agent=agent,included=not reason,reason=reason,unique_items=len(by),explicit_rewards=len(seen),exception_only=len(exc-set(seen))))
    dump(D/'terminal-matrix.csv',valid);dump(D/'terminal-repeat2.csv',r2);dump(D/'terminal-mean.csv',mean);dump(D/'terminal-trials.csv',trialrows);dump(D/'terminal-coverage.csv',audit); print('terminal',len(valid),len(ids),'second',len(r2))
if __name__=='__main__':bf();tb()
