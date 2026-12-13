"""Independent file- and request-level checks against the locked experiment specification."""
import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from protocol import ROOT,OUT,DATA,REPORT,DS,LOCAL,PLAN,DASH,parse,sha,atomic
from evaluate_phase5 import KS,HISTORY,NEW,ORDER,records,FLAGSHIPS,OLD45
from PIL import Image
def check(full):
    stats={};profiles=records(REPORT/'profiles.csv');items=records(REPORT/'items.csv');metrics=records(REPORT/'metrics.csv')
    pairs=records(REPORT/'paired.csv');all_records={};counts={}
    for r in items:all_records.setdefault((r['pool'],r['reader']),[]).append(r)
    for (pool,reader),rr in all_records.items():
        assert [r['id'] for r in rr]==ORDER['CleanReader' if pool=='Clean150' else pool]
        if not reader.startswith('3-'):
            keys=[]
            for r in rr:
                if r['valid']=='False':assert float(r['b'])==0
                else:keys.append((-float(r['p']),int(r['output_tokens']),float(r['b'])))
            seq=[b for _,_,b in sorted(keys)]
            assert seq==sorted(seq)
    for pool in KS:
        assert {int(r['k']) for r in metrics if r['pool']==pool}==set(KS[pool])
        assert len({(r['method'],r['k']) for r in metrics if r['pool']==pool})==sum(r['pool']==pool for r in metrics)
    reference_checks=0;max_reference_difference=0
    for pool in KS:
        previous={(r['method'],r['k']):r for r in records(OLD45/(pool+'-metrics.csv'))}
        for row in metrics:
            if row['pool']!=pool or '/' in row['method']:continue
            prior=previous.get((row['method'],row['k']))
            if prior:
                ds=[abs(float(row[m])-float(prior[m])) for m in ('mae','rmse','tau','rho')]
                max_reference_difference=max(max_reference_difference,*ds);reference_checks+=1
    assert max_reference_difference<1e-8
    stats.update(frozen_baseline_rows_reconciled=reference_checks,max_frozen_baseline_metric_difference=max_reference_difference)
    for r in metrics:
        assert all(float(r[k])>=0 for k in ('mae','rmse'))
        assert float(r['rmse'])>=float(r['mae'])-1e-9
        assert -1.000001<=float(r['tau'])<=1.000001
    assert all(float(r['p'])<=float(r['p_holm'])+1e-12 and float(r['lo'])<=float(r['hi']) for r in pairs)
    for d in sorted(OUT.glob('p5-*')):
        cfg=d/'run.json'
        if not cfg.is_file():continue
        config=json.loads(cfg.read_text());model=config['model']
        if 'ids' in config:
            assert config['workers']==(1 if model==LOCAL and d.name.startswith('p5-repair-') else 3 if model in PLAN else 6)
            raw=[json.loads(p.read_bytes()) for p in d.glob('tasks/*/result.json')]
            gate=d/'gates.json'
            if d.name.startswith('p5-smoke') and gate.exists():
                passed=all(json.loads(gate.read_text()).values())
                exception=(model=='deepseek-v4-pro' and (DATA/'deepseek-v4-pro-quota.json').is_file())
                if full and not exception:assert passed
                if passed:
                    assert len(raw)==3
                    assert all(r['repo_views'] and r['valid'] and r['workspace_status']==[] and (r['reasoning_tokens']>0 if config['thinking'] else r['reasoning_tokens']==0) for r in raw)
            for r in raw:
                calls=r['model_requests'];assert len(calls)<=5
                for j,c in enumerate(calls,1):
                    ts=set(c['tools'])
                    if j==1:assert ts=={'terminal','file_editor','task_tracker'}
                    if 1<j<5:assert ts=={'terminal','file_editor','task_tracker','finish'}
                    if j==5:assert not ts
                    ledger=c.get('attempts',[])
                    assert sum(e.get('rescue',False) and 'usage' in e for e in ledger)<=1
                    for e in ledger:
                        assert e['max_tokens']==(2048 if e['rescue'] else 32768)
                        if model=='glm-5.4':assert e['thinking'] is True
                assert sum(e['usage']['completion_tokens'] for c in calls for e in c.get('attempts',[]) if 'usage'in e)==r['output_tokens']
                if r['valid']:assert parse(r['raw_final_response'])[0]/100==r['p']
            counts[d.name]=len(raw)
        else:
            read=DATA/(d.name+'-merged.json')
            if not read.is_file():continue
            merged=json.loads(read.read_text())
            for r in merged:
                path=ROOT/r['source_path'];old=ROOT/r['original_path']
                assert sha(path.read_bytes())==r['source_sha256'] and sha(old.read_bytes())==r['original_sha256']
                assert json.loads(old.read_bytes())['input_sha256']==r['input_sha256']
            counts[d.name]=len(merged)
    for path in REPORT.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if not link.startswith(('https://','http://','#')):assert (path.parent/link).is_file(),link
    for stem in ('fig_p5_reader_scaling_and_families','fig_p5_multibench_full_curves'):
        with Image.open(REPORT/(stem+'.png')) as im:
            assert im.width>=3000 and im.height>=1900;im.verify()
        pdf=(REPORT/(stem+'.pdf')).read_bytes()
        assert pdf.startswith(b'%PDF') and b'/Font' in pdf
    assert (DATA/'.env').stat().st_mode & 0o777==0o600
    subprocess.run(['git','check-ignore','-q','data/phase5/.env'],cwd=ROOT,check=True)
    prior=json.loads((DATA/'history-before.json').read_bytes());stats.update(initial_entries=len(prior['files']),audited_runs=counts,metrics=len(metrics),paired=len(pairs),item_rows=len(items))
    if full:
        from dotenv import dotenv_values
        secrets=[v.encode() for env in (DATA/'.env',ROOT/'.env') for k,v in dotenv_values(env).items() if k.endswith('_KEY') and v]
        assert len(secrets)>=3
        leaks=[]
        for folder in [ROOT/'experiments/phase5',REPORT,DATA,*OUT.glob('p5-*')]:
            for path in folder.rglob('*'):
                if path.is_file() and path!=DATA/'.env':
                    blob=path.read_bytes()
                    if any(key in blob for key in secrets):leaks.append(str(path.relative_to(ROOT.parent)))
        assert not leaks,leaks
        stats['plaintext_credential_matches_outside_private_env']=0
        assert json.loads((DATA/'history-check.json').read_text())['differences']==[]
        assert json.loads((DATA/'gpu-final.json').read_text())['released']
        assert len({r['reader'] for r in profiles if r['pool']=='BFCL800'})==5
        assert len({r['reader'] for r in profiles if r['pool']=='Terminal89'})==3
        for model,tag in NEW.items():
            if model=='deepseek-v4-pro' and ('Clean150',model) not in all_records:continue
            assert ('Clean150',model) in all_records
            smoke=OUT/('p5-smoke3-'+tag)/'gates.json'
            assert all(json.loads(smoke.read_bytes()).values())
        if ('Clean150','deepseek-v4-pro') not in all_records:
            quota=json.loads((DATA/'deepseek-v4-pro-quota.json').read_bytes())
            assert quota['confirmed_monthly_quota'] is True and quota['codes']
            stats['fourth_subscription_model_exception']=quota
        from adjudicate_deadlines import exhausted
        timeouts=[json.loads(p.read_bytes()) for p in (DATA/'reserved-final-timeouts').glob('*/*.json')]
        for cert in timeouts:
            assert cert['reserved_final_timeouts']==7*cert['full_trajectories']>=28
            for source in cert['evidence']:
                path=ROOT/source['source']
                assert exhausted(path) and sha(path.read_bytes())==source['sha256']
            assert any(r['id']==cert['instance_id'] and r.get('residual_final_deadline')=='True' and r['p']=='' and float(r['b'])==0 for r in items)
        stats['exhausted_reserved_finals']=len(timeouts)
        for run,n in [('p5-recover-terminal-l1',89),('p5-recover-terminal-l2',89),('p5-recover-bfcl-l2',800),('p5-read-bfcl-l2-cleanprompt',800)]:
            c=json.loads((OUT/run/'coverage.json').read_text());assert c['received']==n
        stats['all_required_verified']=True
    atomic(DATA/'deliverable-check.json',stats)
    print('verified',stats['metrics'],'metrics,',stats['paired'],'paired rows')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--full',action='store_true');check(parser.parse_args().full)
