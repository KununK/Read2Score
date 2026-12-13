"""Recompute maps on frozen item orders. Profiles and selection never receive outcomes."""
import argparse
from collections import Counter,defaultdict
import copy
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.stats import pearsonr,rankdata,spearmanr
from receipts5 import accepted,missing,final_value
from protocol import ROOT,DATA,OUT,REPORT,TAGS,PLAN,DASH,parse,sha
sys.path.insert(1,str(ROOT/'experiments/phase4_5'))
from study import frozen,ORDER,SEED,FLAGSHIPS,pick,domain_scales,paired_fields
from item_bootstrap import item_draws
from paths import records,csvout,OLD,P4
OLD45=OLD.parent/'12_12_phase4_5'
KS={'Clean150':(10,15,20,30,45),'Terminal89':(4,9,13,18),'BFCL800':(10,20,40,80,120)}
HISTORY={'DS-ON':None,'DS-OFF':'p45-reader-dsflash-nothink-clean150','Q30-OFF':'p4-reader-qwen30b-clean150',
         'Q14-ON':'p45-reader-qwen3-14b-think-clean150','Q14-OFF':'p45-reader-qwen3-14b-nothink-clean150',
         'Q14-grounded':'p45-reader-qwen3-14b-think-repogrounded-clean150'}
NEW={'Q38-27B-ON':'qwen38-27b-think','Q38-27B-OFF':'qwen38-27b-nothink',
     **{m:TAGS[m]+'-think' for m in (*PLAN,DASH)}}
ENSEMBLE=('DS-ON','Q14-ON','glm-5.4')
FLAG_ENSEMBLE=('deepseek-v4-pro','qwen4-max','glm-5.4')

def ranks(rows):
    for r in rows:
        if not r['valid']:r['p']=None
    legacy=[dict(r,p=r['p'] if r['valid'] else 0) for r in rows]
    frozen.rank_difficulty(legacy)
    frozen.rank_difficulty([r for r in rows if r['valid']])
    for r,old in zip(rows,legacy):
        if not r['valid']:r['b']=0.
        r['legacy_b']=old['b']
def desc(pool,arm,rows,names,y,out,boot_cache):
    vals=[r['p'] for r in rows if r['valid'] and r['p'] is not None]
    counts=Counter(vals);freq=np.array(list(counts.values()),float)/max(1,len(vals))
    thought=[r['reasoning_tokens'] for r in rows if r.get('reasoning_tokens') is not None]
    for group,subset in [('all',np.ones(len(names),bool))]+([('flagship',np.array([a in FLAGSHIPS for a in names]))] if pool=='Clean150' else []):
        z=y[(y.min(1)!=y.max(1)) & subset]
        n=len(rows)
        rng=np.random.default_rng(SEED);weights=rng.multinomial(n,np.full(n,1/n),1000);agents=rng.integers(len(z),size=(1000,len(z)))
        s=-np.array([r['b'] for r in rows])
        auc=frozen.auc(z,s);bs=item_draws(z,s,weights,agents)
        valid_items=np.array([r['valid'] for r in rows],dtype=bool)
        valid_auc=frozen.auc(z[:,valid_items],s[valid_items])
        lo,hi=np.nanquantile(bs,[.025,.975])
        boot_cache[group][arm]=(auc.mean(),bs)
        out['profiles'].append(dict(pool=pool,reader=arm,group=group,items=n,agents=int(subset.sum()),defined=len(z),valid=sum(bool(r['valid']) for r in rows),
               strict=sum(r.get('strict',False) for r in rows),strict_rate=sum(r.get('strict',False) for r in rows)/n if not arm.startswith('3-') else '',
               valid_rate=sum(r['valid'] for r in rows)/n,unique_probability=len(vals) and len(counts),entropy_bits=-sum(freq*np.log2(freq)) if len(vals) else '',
               reasoning_median=np.median(thought) if thought else '',reasoning_items=len(thought),auc=auc.mean(),lo=lo,hi=hi,
               valid_only_auc=np.nanmean(valid_auc),valid_only_defined=int(np.isfinite(valid_auc).sum()),
               legacy_auc=frozen.auc(z,-np.array([r['legacy_b'] for r in rows])).mean()))
    for r in rows:
        out['items'].append(dict(pool=pool,reader=arm,total_completion_tokens=r.get('output_tokens'),residual_final_deadline=bool(r.get('residual_final_deadline')),unsolicited_final_tool_calls=r.get('unsolicited_final_tool_calls',''),**{k:r.get(k) for k in ('id','p','b','legacy_b','valid','strict','output_tokens','reasoning_tokens','own_module','source','sha256')}))
def swe(ids,partial):
    prev=records(OLD45/'Clean150-items.csv')
    base=frozen.ev.features(ids)
    result={}
    for arm,folder in {**HISTORY,**{k:'p5-reader-'+v+'-clean150' for k,v in NEW.items()}}.items():
        fresh=arm in NEW
        if fresh:
            paths=[OUT/folder/'tasks'/i/'result.json' for i in ids]
            if not all(f.exists() for f in paths):
                if partial or arm=='deepseek-v4-pro': continue
                raise RuntimeError('Incomplete '+arm)
        historic={} if fresh else {r['id']:r for r in prev if r['arm']==arm}
        rows=[]
        for uid,b in zip(ids,base):
            path=OUT/(folder or b['source'])/'tasks'/uid/'result.json'
            if fresh:path,d=accepted(path)
            else:d=json.loads(path.read_bytes())
            if fresh and missing(d,path.parent):
                if partial or arm=='deepseek-v4-pro':break
                raise RuntimeError('Nonresponse '+str(path))
            if fresh:
                num,strict=final_value(d,path.parent);valid=num is not None
            else:
                num,strict=parse(d.get('raw_final_response'));valid=num is not None and d.get('workspace_status')==[] and d['status'] in ('completed','invalid_output')
            rt=d.get('reasoning_tokens') if fresh else (int(historic[uid]['reasoning_tokens']) if historic[uid]['reasoning_tokens'] else None)
            unsolicited=[t for c in d['model_requests'] if c.get('index')==5 and not c.get('tools') for t in c.get('tool_calls') or []] if fresh else []
            rows.append(dict(b,id=uid,p=num/100 if valid else None,valid=valid,strict=valid and strict,reasoning_tokens=rt,residual_final_deadline=bool(d.get('residual_final_deadline')),unsolicited_final_tool_calls='|'.join(unsolicited),
                        output_tokens=d['output_tokens'],own_module=frozen.behavior(path.parent)['main_module'],source=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes())))
        if len(rows)==len(ids):
            ranks(rows);result[arm]=rows
    for name,models in [('3-family',ENSEMBLE),('3-flagship',FLAG_ENSEMBLE)]:
        if not all(m in result for m in models):continue
        n=len(ids);rows=[]
        for coord in ('b','legacy_b'):
            scores=np.mean([(rankdata([r[coord] for r in result[m]])-.5)/n for m in models],axis=0)
            if not rows:rows=[dict(b,id=uid,p=None,valid=True,strict=False,reasoning_tokens=None,output_tokens=None,source=' + '.join(models)) for uid,b in zip(ids,base)]
            for r,v in zip(rows,scores):r[coord]=float(logit(v))
        result[name]=rows
    return result
def packets(pool,ids):
    bench='terminal' if pool=='Terminal89' else 'bfcl'
    historic=records(OLD45/(pool+'-items.csv'));out={}
    for arm in (('L0','L1','L2') if bench=='terminal' else ('L0','L0-Think','L1','L2-recovered','L2-cleanprompt')):
        path=DATA/('p5-read-bfcl-l2-cleanprompt-merged.json' if arm=='L2-cleanprompt' else 'p5-recover-'+bench+'-'+('l2' if arm.startswith('L2') else arm.lower())+'-merged.json')
        recovered=arm.startswith('L2') or bench=='terminal' and arm=='L1'
        if recovered and not path.exists():continue
        src=json.loads(path.read_text()) if recovered else [r for r in historic if r['arm']==arm]
        if len(src)!=len(ids):continue
        rows=[]
        for r in pick(src,ids,'id'):
            valid=r['valid'] in (True,'True')
            rows.append(dict(id=r['id'],valid=valid,p=float(r['p']) if valid else None,output_tokens=int(r['output_tokens']),
               reasoning_tokens=int(r['reasoning_tokens']) if r.get('reasoning_tokens') not in ('',None) else None,
               strict=r.get('strict',valid) in (True,'True'),source=r.get('source_path',str((OLD45/(pool+'-items.csv')).relative_to(ROOT.parent))),
               sha256=r.get('source_sha256',None)))
        ranks(rows);out[arm]=rows
    return out
def cooked_space(template,rows,legacy):
    s=copy.copy(template);s.cache={};s.valid=np.array([r['valid'] for r in rows],bool)
    s.valid_counts=[s.valid[g].sum() for g in s.strata]
    s.b=np.array([r['legacy_b' if legacy else 'b'] for r in rows])
    s.dist=.5*s.domain_distance+.5*abs(expit(s.b)[:,None]-expit(s.b))
    return s
def summarize(pool,k,names,y,preds,legacy,out):
    t=y.mean(1);rng=np.random.default_rng(SEED)
    ix=rng.integers(len(t),size=(1000,len(t))); designs=rng.integers(1000,size=(1000,32))
    boots={};points={};metrics=['bias',*frozen.MEASURES]
    for name,z in preds.items():
        assert np.isfinite(z).all()
        per_agent=100*(np.atleast_2d(z).mean(0)-t)
        point=np.r_[per_agent.mean(),frozen.avg(frozen.measure(t,z))]
        b=np.column_stack([per_agent[ix].mean(1),frozen.boot(t,z,ix,designs)])
        boots[name]=b;points[name]=point
        r=dict(pool=pool,k=k,method=name,agents=len(t),items=y.shape[1])
        for j,m in enumerate(metrics):
            lo,hi=np.nanquantile(b[:,j],[.025,.975]);r.update({m:point[j],m+'_lo':lo,m+'_hi':hi})
        out['metrics'].append(r)
        if name in legacy:
            old=frozen.avg(frozen.measure(t,legacy[name]))
            out['legacy_zero'].append(dict(pool=pool,k=k,method=name,neutral_mae=point[1],legacy_mae=old[0],neutral_rmse=point[2],legacy_rmse=old[1],neutral_tau=point[3],legacy_tau=old[2]))
    base=[a for a in preds if '/' not in a]
    pairs={(a,b) for a in preds if '/' in a for b in base}
    for a in preds:
        if a.startswith('CAT/'):pairs.add((a,'Static/'+a[4:]))
        if a.endswith('/own'):pairs.add((a,a.removesuffix('/own')+'/shared'))
        if pool!='Clean150' and a.startswith(('CAT/','Static/')):
            for b in preds:
                if b!=a and b.split('/')[0]==a.split('/')[0] and list(preds).index(b)<list(preds).index(a):pairs.add((a,b))
    if pool=='Clean150':
        for a in preds:
            parts=a.split('/')
            if len(parts)!=3:continue
            method,reader,domain=parts
            references=['DS-ON']
            if reader=='3-family':references+=list(ENSEMBLE)
            if reader=='3-flagship':references+=list(FLAG_ENSEMBLE)
            if reader in ('Q38-27B-ON','Q14-ON','DS-ON'):references.append(reader.replace('-ON','-OFF'))
            for ref in references:
                k2='/'.join((method,ref,domain))
                if k2 in preds and k2!=a:pairs.add((a,k2))
    if 'gp-IRT grouped' in preds:pairs.add(('gp-IRT grouped','gp-IRT'))
    rs=[]
    for a,b in sorted(pairs):rs.extend(paired_fields(a,b,boots[a],boots[b],points[a],points[b],pool,k,metrics))
    for m in metrics:
        family=sorted((r for r in rs if r['metric']==m),key=lambda r:r['p']);prev=0
        for j,r in enumerate(family):
            prev=max(prev,min(1.,r['p']*(len(family)-j)));r['p_holm']=prev
    out['paired'].extend(rs)

def run(pool,partial):
    ids=ORDER['CleanReader' if pool=='Clean150' else pool];ks=KS[pool];out=defaultdict(list)
    spaces={};oldspaces={};auc_boot=defaultdict(dict)
    if pool=='Clean150':
        names,y=frozen.ev.matrix('public',ids);readers=swe(ids,partial)
        raw=frozen.read_table(ROOT/'data/verified-78f471b.parquet',columns=['instance_id','problem_statement']).to_pylist()
        dist=frozen.issue_distance([r['problem_statement'] for r in pick(raw,ids,'instance_id')])
        for a,rows in readers.items():
            desc(pool,a,rows,names,y,out,auc_boot)
            for own in [False,True] if a not in ('3-family','3-flagship') else [False]:
                r=[dict(x,main_module=x.get('own_module',x['main_module']) if own else x['main_module']) for x in rows]
                key=a+('/own' if own else '/shared')
                spaces[key]=frozen.Map(r,'interaction')
                oldspaces[key]=frozen.Map([dict(x,b=x['legacy_b']) for x in r],'interaction')
        for a,x in readers.items():
            for b,z in readers.items():
                u=[r['b'] for r in x];v=[r['b'] for r in z]
                out['correlations'].append(dict(left=a,right=b,n=len(u),spearman=spearmanr(u,v).statistic,pearson=pearsonr(u,v).statistic))
    else:
        bench='terminal' if pool=='Terminal89' else 'bfcl'
        tasks=pick(json.loads((P4/(bench+'-input.json')).read_text()),ids,'id')
        mat=records(P4/(bench+'-matrix.csv'));names=[r['agent'] for r in mat];y=np.array([[int(r[i]) for i in ids] for r in mat])
        readers=packets(pool,ids)
        if not partial and len(readers)!=(3 if bench=='terminal' else 5):raise RuntimeError('Missing recovered receipts')
        template=frozen.UniversalMap(tasks,{i:dict(p=.5,valid=True,output_tokens=0) for i in ids})
        dist=template.text_distance
        for a,rs in readers.items():
            desc(pool,a,rs,names,y,out,auc_boot)
            spaces[a]=cooked_space(template,rs,False);oldspaces[a]=cooked_space(template,rs,True)
            if bench=='bfcl' and a.startswith('L2'):
                for store in (spaces,oldspaces):store[a+'+Domain']=domain_scales(store[a],tasks,ids)['L2+Domain']
    for group,vals in auc_boot.items():
        results=[]
        for i,(a,(pa,ba)) in enumerate(vals.items()):
            for b,(pb,bb) in list(vals.items())[:i]:
                effect=pa-pb;v=ba-bb;lo,hi=np.quantile(v,[.025,.975])
                pv=(1+np.count_nonzero(abs(v-effect)>=abs(effect)-1e-12))/(len(v)+1)
                results.append(dict(pool=pool,group=group,left=a,right=b,delta=effect,lo=lo,hi=hi,p=pv))
        last=0
        for j,r in enumerate(sorted(results,key=lambda r:r['p'])):
            last=max(last,min(1,r['p']*(len(results)-j)));r['p_holm']=last
        out['auc_contrasts']+=results
    folds={r['agent']:int(r['test_fold']) for r in records(OLD/'folds.csv') if r['pool']==('CleanReader' if pool=='Clean150' else pool)}
    fv=np.array([folds[a] for a in names]);assert np.array_equal(fv,frozen.ev.oof(len(names)))
    fits={'':frozen.ev.history_sets(y,fv,None,max(ks))}
    if pool=='BFCL800':
        group=pick(records(OLD45/'bfcl_family_folds.csv'),names,'agent')
        assert all(len({r['fold'] for r in group if r['family']==g})==1 for g in {r['family'] for r in group})
        fits[' grouped']=frozen.ev.history_sets(y,np.array([int(r['fold']) for r in group]),None,max(ks))
    n=len(ids)
    for k in ks:
        print(pool,k,len(spaces),flush=True);pr={};legacy={}
        for a,space in spaces.items():
            for method,share in [('CAT',.75),('Static',1.)]:
                key=method+'/'+a;args=frozen.PARAM|{'shared':share}
                pr[key]=space.estimate(y,k,**args)['rasch']
                legacy[key]=pr[key] if np.array_equal(space.b,oldspaces[a].b) else oldspaces[a].estimate(y,k,**args)['rasch']
        first=next(iter(spaces.values()))
        for a,g in [('Uniform',[np.arange(n)]),('Category-Stratified',frozen.cells(first.repo))]:
            pr[a]=frozen.draw_stratified(g,k,n,1000,np.random.default_rng(SEED+n+k))@y.T
        sel,ass=frozen.medoids(dist,k);pr['Prompt-Medoids']=y[:,sel]@(np.bincount(ass)/n)
        for suffix,splits in fits.items():
            for _,ii,fit in splits:
                p=fit.deterministic(y[ii],k)[0]
                for a in (['gp-IRT'] if suffix else ['gp-IRT','Outcome-KRR']):
                    pr.setdefault(a+suffix,np.zeros(len(y)))[ii]=p[a]
        summarize(pool,k,names,y,pr,legacy,out)
    for key,rows in out.items():csvout(DATA/(pool+'-'+key+'.csv'),rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pool',choices=KS);p.add_argument('--partial',action='store_true')
    a=p.parse_args();run(a.pool,a.partial)
