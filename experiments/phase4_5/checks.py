"""Verify source identity, historical score reproduction, model receipts and final resources."""
import json,re,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
from paths import DATA,CODE,ROOT,REPORT,OLD,P4,records,lines,digest,dump
from study import OUT,KS,ORDER

def reproduce():
    out=[]
    for pool,former in [('BFCL800','BFCL800'),('Terminal89','Terminal89'),('Clean150','CleanReader')]:
        a={(r['method'],r['k']):r for r in records(OLD/(former+'-metrics.csv'))}
        b={(r['method'],r['k']):r for r in records(REPORT/(pool+'-metrics.csv'))}
        controls={'Uniform':'Uniform','gp-IRT':'gp-IRT','Outcome-KRR':'Outcome-KRR','Issue-Medoids':'Prompt-Medoids',
                  'Category-Stratified' if pool!='Clean150' else 'Repo-Stratified':'Category-Stratified',
                  '2-View Read-MoE-CAT':'CAT/L0' if pool!='Clean150' else 'CAT/DS-ON-strict',
                  'Read-Static (2-View)':'Static/L0' if pool!='Clean150' else 'Static/DS-ON-strict'}
        for old,new in controls.items():
            values=[abs(float(a[old,str(k)][metric])-float(b[new,str(k)][metric])) for k in KS[pool]
                    for field in ['mae','rmse','tau','rho'] for metric in [field,field+'_lo',field+'_hi']]
            error=max(values)
            assert error<1e-9,(pool,old,error)
            out.append(dict(pool=pool,reference=old,method=new,statistics=len(values),max_abs_difference=error))
    return out

def main():
    c={};manifest=json.loads((DATA/'protected.json').read_text())
    protection=subprocess.run([sys.executable,'-B',CODE/'protect.py','after'],capture_output=True,text=True,check=True)
    c.update(protected_roots=len(manifest['roots']),protected_entries=len(manifest['hashes']),protected_regular_files=sum(v!='dir' and not v.startswith('link:') for v in manifest['hashes'].values()),
             historical_differences=0,verification_output=protection.stdout.strip(),before_manifest_sha256=digest((DATA/'protected.json').read_bytes()))
    resume_manifest=DATA/'resume_previous_raw_manifest.json'
    if resume_manifest.is_file():
        old=json.loads(resume_manifest.read_text())
        verified=subprocess.run([sys.executable,'-B',CODE/'protect.py','after',resume_manifest],capture_output=True,text=True,check=True)
        c['pre_resume_raw_outputs']=dict(runs=len(old['roots']),files=sum(v!='dir' for v in old['hashes'].values()),
                                         differences=0,verification=verified.stdout.strip(),manifest_sha256=digest(resume_manifest.read_bytes()))
    c['historical_reproduction']=reproduce()
    c['matrix_sha256']={p:digest((ROOT/'data'/folder/p).read_bytes()) for folder,p in [('phase3','public.csv'),('phase4','bfcl-matrix.csv'),('phase4','terminal-matrix.csv')]}
    c['phase4_item_order_sha256']=digest((P4/'item-order.json').read_bytes());c['phase4_folds_sha256']=digest((OLD/'folds.csv').read_bytes())
    folds=records(REPORT/'bfcl_family_folds.csv')
    assert len(folds)==len(set(r['agent'] for r in folds))==109
    families={r['family'] for r in folds};assert all(len(set(r['fold'] for r in folds if r['family']==g))==1 for g in families)
    c['bfcl_family_groups']=len(families)
    c['qwen_acceptance']=json.loads((OUT/'p45-reader-qwen3-14b-think-smoke3-directed/gates.json').read_text())
    assert all(c['qwen_acceptance'].values())
    for arm,mode in [('think',True),('nothink',False)]:
        d=OUT/('p45-reader-qwen3-14b-'+arm+'-clean150');r=json.loads((d/'p45-audit.json').read_text());obs=sum(t['nonempty_thinking'] for t in r)
        assert len(r)==150 and all(not t['valid'] or t['clean'] for t in r) and (obs>0 if mode else obs==0)
        c['qwen_'+arm]=dict(tasks=len(r),clean_worktrees=sum(t['clean'] for t in r),returns_with_thought=obs,first_call_only=sum(t['calls']==1 for t in r),sum_output_tokens=sum(t['output_tokens'] for t in r))
    c['gpu_final']=json.loads((DATA/'final_gpu.json').read_text())
    c['actual_manifests']={x.name:digest((x/'run.json').read_bytes()) for x in OUT.glob('p45-*') if (x/'run.json').exists()}
    dump(REPORT/'checks.json',c)
if __name__=='__main__':main()
