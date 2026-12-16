"""Paired item/solver audits. No model requests or labels used during profiling."""
from collections import Counter
from itertools import combinations,product
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from family_profiles import (D,ROOT,P5,P51,P6,REPORT,DS,AST,LUN,ENS,CLEAN,TERM,GAIA,TAU,CORE,
                             POOLS,U,SEED,CORE_READERS,rows,joined,write,truth)
B=4000
BIASES=('Matched 1:1','Unmatched','No RAG','Verified model only','Nearest 1:5 with overlap',
        'Phase 5.1 up to 5','Phase 5.1 verified 1:5','GPT-5 only','Outside Clean150')
OLDER=ROOT/'external/swebench-experiments/evaluation/verified'


def groups(names,y):
    """Refer to legacy submission IDs only when the identifier itself names the model."""
    info=joined(rows(P51/'solver_groups.csv'), names, 'agent')
    sets=[]
    for i,(submission,r) in enumerate(zip(names,info)):
        p=OLDER/submission/'metadata.yaml'
        display=re.search(r'model_display: (.+)',p.read_text()) if p.exists() else None
        if r['model']:
            text=r['model']; source='phase3 model list'
        elif display and display[1]!='Undisclosed':
            text=display[1]; source='metadata model_display'
        elif submission=='20250610_augment_agent_v1':
            text='Claude Sonnet 4';source='README'
            assert 'using Claude Sonnet 4' in (OLDER/submission/'README.md').read_text()
        elif submission in ('20250929_Prometheus_v1.2_gpt5','20251015_Prometheus_v1.2.1_gpt5'):
            text=submission;source='directory only'
        else:
            text='';source='undisclosed'
        models=text.lower().split(' | ')
        family=next((tag for tag in ('GPT','Claude') if all(tag.lower() in s for s in models)),
                    'Mixed' if len(models)>1 else 'Other' if text else 'Undisclosed')
        rate=float(r['public500_rate'])
        assert abs(y[i].mean()-float(r['clean150_rate']))<1e-12 and (rate>.7)==truth(r['flagship'])
        sets.append(dict(agent=submission,framework=r['framework'],model_evidence=text,evidence=source,
                         family=family,public500_rate=rate,clean150_rate=float(y[i].mean()),
                         other350_rate=(round(rate*500)-int(y[i].sum()))/350,flagship=int(rate>.7)))
    write(REPORT/'family_solver_membership.csv',sets)
    ix=np.arange(len(sets))
    ids={fam:ix[[x['family']==fam for x in sets]] for fam in ('GPT','Claude')}
    ids['flagship']=ix[[x['flagship']==1 for x in sets]]
    assert tuple(map(len,ids.values()))==(6,23,25)
    matching=[]
    designs={}
    for name in BIASES:
        g,c=ids['GPT'],ids['Claude']
        rate='other350_rate' if name=='Outside Clean150' else 'public500_rate'
        rates=np.array([r[rate] for r in sets])
        if name=='No RAG':
            g=np.array([i for i in g if sets[i]['framework']!='RAG baseline'])
        if name=='GPT-5 only':
            g=np.array([i for i in g if sets[i]['public500_rate']>.70])
        if name in ('Verified model only','Phase 5.1 verified 1:5'):
            g=np.array([i for i in g if sets[i]['evidence']!='directory only'])
        if name=='Unmatched':
            designs[name]=(g,c)
            continue
        if name in ('Nearest 1:5 with overlap','Phase 5.1 up to 5','Phase 5.1 verified 1:5'):
            groups=[];seen=set()
            for i in g:
                pick=sorted((j for j in c if j not in seen),
                            key=lambda j:(abs(rates[i]-rates[j]),names[j]))[:5]
                if name.startswith('Phase'):
                    seen.update(pick)
                groups.append(pick)
            if name.startswith('Phase'):
                designs[name]=(g,np.array(sorted(seen)))
            else:
                designs[name]=(g,np.array(groups))
        else:
            ii,jj=linear_sum_assignment(np.abs(rates[g,None]-rates[c]))
            assert np.array_equal(ii,np.arange(len(g)))
            groups=[[c[j]] for j in jj]
            designs[name]=(g,np.array(groups))
        for i,neighbors in zip(g,groups):
            for j in neighbors or [None]:
                matching.append(dict(design=name,matched_on=rate,gpt=names[i],gpt_rate=rates[i],n_controls=len(neighbors),
                    claude=names[j] if j is not None else None,claude_rate=rates[j] if j is not None else None,
                    abs_difference_pp=100*abs(rates[i]-rates[j]) if j is not None else None))
    write(REPORT/'family_score_matches.csv',matching)
    return sets,ids,designs


def panel(pool):
    if pool==CLEAN:
        return ROOT/'data/phase3/public.csv'
    return ROOT/'data/phase4/terminal-matrix.csv' if pool==TERM else ROOT/'data/phase6/hal'/pool/'matrix.csv'


def interval(point,samples,zero=None):
    s=samples[np.isfinite(samples)]
    lo,hi=np.percentile(s,[2.5,97.5]) if len(s) else (None,None)
    p=(1+int(np.sum(np.abs(s-point)>=abs(point-zero)-1e-12)))/(1+len(s)) if zero is not None and len(s) else None
    return dict(estimate=point,lo95=lo,hi95=hi,bootstrap_n=len(s),p=p)


def holm(group):
    ordered=sorted((r for r in group if r.get('p') is not None),key=lambda r:r['p'])
    m=len(ordered)
    corrected=0
    for j,r in enumerate(ordered):
        corrected=max(corrected,min(1.,(m-j)*r['p']))
        r.update(p_holm=corrected,holm_tests=m)


def avg(x,axis=-1):
    count=np.sum(np.isfinite(x),axis=axis)
    return np.divide(np.nansum(x,axis=axis),count,out=np.full(count.shape,np.nan),where=count>0)


def weighted_auc(y,b,w):
    """Predict solver success by -b. Recompute tied U statistics under multinomial task weights."""
    pos=w@y.T
    denom=pos*(w.sum(1)[:,None]-pos)
    _,inv=np.unique(-b,return_inverse=True)
    order=np.argsort(inv,kind='stable')
    start=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1]
    count=np.add.reduceat(w[:,order],start,axis=1)
    rank=(np.cumsum(count,axis=1)-.5*count)[:,inv]
    u=(rank*w)@y.T-.5*pos**2
    vals=np.divide(u,denom,out=np.full_like(u,np.nan),where=denom>0)
    for j, label in enumerate(y):
        win=b[label==1]; fail=b[label==0]
        if not len(win)*len(fail):
            assert not np.isfinite(vals[0,j])
            continue
        delta=fail[None,:]-win[:,None]
        brute=((delta>0)+.5*(delta==0)).mean()
        assert abs(brute-vals[0,j])<1e-12
    return vals


def correlations(pool,profile):
    # Inter-reader agreement is defined on tasks only, so resample a common task index.
    result=[]
    scores=np.stack(list(profile.values()))
    n=scores.shape[1]
    rng=np.random.default_rng(SEED)
    indexes=np.vstack([np.arange(n),rng.integers(n,size=(B,n))])
    rho=[]
    for block in np.array_split(indexes,40):
        ranks=rankdata(scores[:,block].transpose(1,0,2),axis=2)
        ranks-=(n+1)/2
        scale=np.linalg.norm(ranks,axis=2,keepdims=True)
        ranks=np.divide(ranks,scale,out=np.full_like(ranks,np.nan),where=scale>0)
        rho.append(ranks@ranks.transpose(0,2,1))
    rho=np.clip(np.concatenate(rho),-1,1)
    lo,hi=np.nanquantile(rho[1:],[.025,.975],axis=0)
    for i,(left,x) in enumerate(profile.items()):
        for j,(right,y) in enumerate(profile.items()):
            rankcorr=float(np.corrcoef(rankdata(x),rankdata(y))[0,1])
            assert abs(rankcorr-rho[0,i,j])<1e-10
            result.append(dict(pool=pool,left=left,right=right,n=n,spearman=rankcorr,
                pearson=float(np.corrcoef(x,y)[0,1]),spearman_lo95=lo[i,j],spearman_hi95=hi[i,j],
                bootstrap_n=np.isfinite(rho[1:,i,j]).sum()))
    return result


def paired_bias(boot,meta,matched):
    results=[]
    rates=np.array([r['public500_rate'] for r in meta])
    for name,(g,c) in matched.items():
        if name=='Outside Clean150':
            scores=np.array([r['other350_rate'] for r in meta])
        else:
            scores=rates
        draw=np.random.default_rng(SEED).integers(len(g),size=(B,len(g)))
        idx=np.vstack((np.arange(len(g)),draw))
        if c.ndim==1:
            cg=np.random.default_rng(SEED+1).integers(len(c),size=(B,len(c)))
            cj=np.vstack((np.arange(len(c)),cg))
        for ref in (DS,'qwen4-max','glm-5.4'):
            subset=[]
            for target in (AST,LUN):
                if target not in boot:continue
                delta=boot[target]-boot[ref]
                if c.ndim==2:
                    # A pair is re-drawn as a block. Undefined AUROC on either side excludes that pair.
                    control=avg(delta[:,c])
                    gx=np.take_along_axis(delta[:,g],idx,axis=1)
                    cx=np.take_along_axis(control,idx,axis=1)
                    diff=avg(gx-cx)
                    within=delta[0,g]-control[0]
                    sign=np.array(list(product([-1,1],repeat=len(g))))
                    exact=float((abs(sign@within/len(g))>=abs(diff[0])-1e-12).mean()) if c.shape[1]==1 else None
                else:
                    gx=np.take_along_axis(delta[:,g],idx,axis=1)
                    cx=np.take_along_axis(delta[:,c],cj,axis=1)
                    diff=avg(gx)-avg(cx)
                    exact=None
                r=dict(pool=CLEAN,design=name,reader=target,reference=ref,
                    n_gpt=len(g),n_claude=len(np.unique(c)),matched_on='other350' if name=='Outside Clean150' else 'Public500',
                    gpt_mean_score=scores[g].mean(),claude_mean_score=scores[c].mean(),
                    mean_abs_gap_pp=100*np.abs(scores[g,None]-scores[c]).mean() if c.ndim==2 else None,
                    max_abs_gap_pp=100*np.abs(scores[g,None]-scores[c]).max() if c.ndim==2 else None,
                    reader_gpt_auc=boot[target][0,g].mean(),reader_claude_auc=boot[target][0,c].mean(),
                    ref_gpt_auc=boot[ref][0,g].mean(),ref_claude_auc=boot[ref][0,c].mean(),
                    gpt_gap=gx[0].mean(),claude_gap=cx[0].mean(),sign_flip_p=exact,
                    **interval(diff[0],diff[1:],0.))
                subset.append(r)
            holm(subset)
            results.extend(subset)
    return results


def secondary_key(y,profiles,pool,weights,aucs):
    """Hold the item pool fixed while dropping only the secondary completion-token key."""
    results=[]
    rng=np.random.default_rng(SEED)
    idx=rng.integers(len(y),size=(B,len(y)))
    for tag,source in profiles.items():
        if tag not in (DS,AST,LUN):continue
        valid=np.array([truth(r['valid']) for r in source])
        p=np.array([float(r['p']) for r in source if truth(r['valid'])])
        h=np.full(y.shape[1],.5);h[valid]=(rankdata(-p)-.5)/len(p)
        raw=weighted_auc(y,h,weights)
        diff=aucs[tag]-raw
        delta=avg(np.take_along_axis(diff[1:],idx,axis=1))
        count=np.unique(p,return_counts=True)[1]
        results.append(dict(pool=pool,reader=tag,n_systems=len(y),valid=int(valid.sum()),
            tied_items=int(count[count>1].sum()),tied_pair_fraction=float(np.sum(count*(count-1))/(len(p)*(len(p)-1))),
            primary_auc=np.nanmean(aucs[tag][0]),p_only_auc=np.nanmean(raw[0]),
            **interval(np.nanmean(diff[0]),delta,0.)))
    return results


def observed(y,names,pool,b,full,output):
    rng=np.random.default_rng(SEED)
    w=np.vstack((np.ones(y.shape[1]),rng.multinomial(y.shape[1],np.full(y.shape[1],1/y.shape[1]),B)))
    auc={tag:weighted_auc(y,v,w) for tag,v in b.items()}
    output['family_secondary_key']+=secondary_key(y,full,pool,w,auc)
    groupset={'all':np.arange(len(y))}
    if pool==CLEAN:
        meta,extra,matched=groups(names,y)
        groupset.update(extra)
        output['family_bias_audit']+=paired_bias(auc,meta,matched)
    for group,index in groupset.items():
        keep=index[np.isfinite(auc[DS][0,index])]
        ids=keep[rng.integers(len(keep),size=(B,len(keep)))]
        draws={}
        for tag,values in auc.items():
            assert np.array_equal(keep,index[np.isfinite(values[0,index])])
            sims=avg(np.take_along_axis(values[1:],ids,axis=1))
            point=float(values[0,keep].mean())
            draws[tag]=(point,sims)
            valid=np.array([truth(r['valid']) for r in full[tag]])
            probs=Counter(float(r['p']) for r in full[tag] if r['p'])
            masses=np.array(list(probs.values()))/max(1,sum(probs.values()))
            h=-np.sum(masses*np.log2(masses)) if len(masses) else None
            rt=[int(r['reasoning_tokens']) for r in full[tag] if r['reasoning_tokens']!='']
            row=dict(pool=pool,reader=tag,group=group,n_items=y.shape[1],n_systems=len(index),n_defined=len(keep),
                     valid=int(valid.sum()),strict=sum(truth(r['strict']) for r in full[tag] if r['strict']!='') if probs else None,
                     with_reasoning=sum(x>0 for x in rt) if rt else None,
                     median_reasoning=np.median(rt) if rt else None,entropy_bits=h,distinct_p=len(probs) if probs else None,
                     mode=' / '.join(f'{p:.0%}' for p in sorted(probs) if probs[p]==max(probs.values())) if probs else None,
                     mode_n=max(probs.values()) if probs else None,
                     mean_p=np.average(list(probs),weights=list(probs.values())) if probs else None,
                     **interval(point,sims))
            output['family_auc'].append(row)
            if group=='all':
                output['family_agent_auc'].extend(dict(pool=pool,reader=tag,agent=agent,successful=int(labels.sum()),
                    n_items=len(labels),auc=float(v) if np.isfinite(v) else None)
                    for v,agent,labels in zip(values[0],names,y))
        pairs=[]
        for ref,target in combinations(draws.keys(),2):
            if ref not in CORE_READERS and target not in CORE_READERS:continue
            if target==DS or (target==AST and ref==LUN):
                target,ref=ref,target
            p0,a=draws[ref];p1,t=draws[target]
            pairs.append(dict(pool=pool,group=group,left=target,right=ref,n_systems=len(keep),
                     **interval(p1-p0,t-a,0.)))
        for kind in (True,False):
            selected=[r for r in pairs if (r['left'] in CORE_READERS and r['right'] in CORE_READERS)==kind]
            for r in selected:r['family']='primary' if kind else 'historical'
            holm(selected)
        output['family_auc_paired']+=pairs


def rho_many(x,t):
    xr=rankdata(x,axis=1)-(x.shape[1]+1)/2
    tr=rankdata(t,axis=1)-(t.shape[1]+1)/2
    divisor=np.sqrt(np.sum(xr*xr,1)*np.sum(tr*tr,1))
    return np.divide(np.sum(xr*tr,1),divisor,out=np.full(len(x),np.nan),where=divisor>0)


def human_metrics(ids,profiles):
    ref=joined(rows(ROOT/'data/phase6/profile/gaia_human_postfreeze.csv'),ids)
    levels=np.array([int(r['level']) for r in ref])
    steps=np.array([float(r['steps']) if r['steps'] else np.nan for r in ref])
    assert np.array_equal(np.bincount(levels),[0,53,86,26]) and np.isfinite(steps).sum()==164
    results=[]
    for i,(target,label) in enumerate([('rho_level',levels),('rho_steps',steps),('auc_L3_vs_L1',levels)]):
        rng=np.random.default_rng(SEED+i)
        keep=np.isfinite(label) if i!=2 else levels!=2
        z=label[keep]
        if i==2:
            ix3=np.where(z==3)[0];ix1=np.where(z==1)[0]
            ix=np.column_stack([rng.choice(t,(B,len(t))) for t in (ix3,ix1)])
        else:
            ix=rng.integers(len(z),size=(B,len(z)))
        pick=np.vstack((np.arange(len(z)),ix))
        null=np.array([rng.permutation(z) for _ in range(B)])
        vals={}
        group=[]
        for reader,b in profiles.items():
            x=b[keep]
            val=x[pick];human=z[pick]
            if i==2:
                n1,n3=int((z==1).sum()),int((z==3).sum())
                offset=n3*(n3+1)/2
                scores=((rankdata(val,axis=1)*(human==3)).sum(1)-offset)/(n1*n3)
                perm=((null==3)@rankdata(x)-offset)/(n1*n3)
                baseline=.5
            else:
                scores=rho_many(val,human);perm=rho_many(np.broadcast_to(x,null.shape),null)
                baseline=0
            vals[reader]=scores
            r=dict(reader=reader,metric=target,n=len(z),reference='',**interval(scores[0],scores[1:]))
            r.update(p=(1+int((np.abs(perm-baseline)>=abs(scores[0]-baseline)-1e-12).sum()))/(B+1))
            group.append(r)
        holm(group);results+=group
        gap=[]
        for ref,reader in combinations(vals.keys(),2):
            diff=vals[reader]-vals[ref]
            gap.append(dict(reader=reader,metric=target,n=len(z),reference=ref,
                **interval(diff[0],diff[1:],0.)))
        holm(gap);results+=gap
    return results


def verify_old(aucs,human):
    old={(r['pool'],r['reader'],r['group']):float(r['auc']) for r in rows(P5/'profiles.csv')}
    for x in rows(P51/'auc.csv'):
        if x['group'] in ('All 67','Flagships'):
            arm={'Tree-File-2Call':DS,'Minimal-Bash':'DS-Bash','OpenHands':'DS-ON'}[x['reader']]
            old[CLEAN,arm,'all' if x['group']=='All 67' else 'flagship']=float(x['auc'])
    old[TERM,DS,'all']=old[TERM,'L2','all']
    for row in rows(P6/'difficulty_auc.csv'):
        if row['scope']=='all' and row['arm']=='L2':old[row['pool'],DS,'all']=float(row['estimate'])
    for r in aucs:
        key=r['pool'],r['reader'],r['group']
        if key in old:assert abs(r['estimate']-old[key])<1e-12,(r,old[key])
    ref={('level','spearman_rho'):'rho_level',('steps','spearman_rho'):'rho_steps',('level','auc_L3_vs_L1'):'auc_L3_vs_L1'}
    truthset={ref[(r['target'],r['metric'])]:float(r['estimate']) for r in rows(P6/'gaia_human_level_alignment.csv')
              if (r['target'],r['metric']) in ref}
    assert len(truthset)==3
    for r in human:
        if r['reader']==DS and not r['reference']:assert abs(r['estimate']-truthset[r['metric']])<1e-12


def common_valid(profiles,b,names,y):
    # Repeat only on tasks where all four core readers have a valid score.
    # The original solver matching and all b coordinates stay frozen.
    mask=np.logical_and.reduce([[truth(r['valid']) for r in profiles[k]] for k in CORE_READERS])
    n=int(mask.sum())
    z=y[:,mask]
    meta,sub,matched=groups(names,y)
    rng=np.random.default_rng(SEED)
    weights=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),B)])
    auc={tag:weighted_auc(z,b[tag][mask],weights) for tag in (*CORE_READERS,'qwen4-max','glm-5.4')}
    result=[]
    for g,idx in [('all',np.arange(len(names))),('flagship',sub['flagship'])]:
        pts=idx[np.isfinite(auc[DS][0,idx])]
        ids=pts[rng.integers(len(pts),size=(B,len(pts)))]
        for arm in CORE_READERS:
            a=auc[arm]
            draws=avg(np.take_along_axis(a[1:],ids,axis=1))
            result.append(dict(pool=CLEAN,n_items=n,group=g,reader=arm,n_defined=len(pts),
                               **interval(a[0,pts].mean(),draws)))
    effects=[dict(r,n_items=n) for r in paired_bias(auc,meta,matched)
             if r['design']=='Matched 1:1' and r['reference']==DS]
    write(REPORT/'family_common_valid_auc.csv',result)
    write(REPORT/'family_common_valid_bias.csv',effects)


def run(partial=False):
    data=rows(D/'family_all.csv')
    output={key:[] for key in ['family_auc','family_agent_auc','family_auc_paired','family_bias_audit',
                               'cross_family_correlations','family_gaia_human','family_secondary_key']}
    for pool in POOLS:
        subset=[r for r in data if r['pool']==pool]
        order=dict.fromkeys(r['reader'] for r in subset)
        profiles={k:[r for r in subset if r['reader']==k] for k in order}
        ids=[r['item_id'] for r in profiles[DS]]
        assert len(set(ids))==len(ids)==U[pool]
        assert all([r['item_id'] for r in s]==ids for s in profiles.values())
        b={tag:np.array([float(r['b']) for r in records]) for tag,records in profiles.items()}
        output['cross_family_correlations']+=correlations(pool,b)
        if pool==GAIA and (not partial or LUN in b and AST in b):
            output['family_gaia_human']+=human_metrics(ids,b)
        if not partial:
            assert all(k in b for k in CORE_READERS if k!=LUN or pool in (CLEAN,GAIA))
        matrix=rows(panel(pool))
        names=[r['agent'] for r in matrix]
        y=np.array([[int(r[i]) for i in ids] for r in matrix],float)
        assert np.isin(y,[0,1]).all() and len(set(names))==len(y)
        observed(y,names,pool,b,profiles,output)
        if not partial and pool==CLEAN:common_valid(profiles,b,names,y)
    verify_old(output['family_auc'],output['family_gaia_human'])
    holm(output['family_secondary_key'])
    if not partial:
        across={}
        for r in output['family_auc_paired']:
            if r['group']=='all' and r['family']=='primary':
                across.setdefault((r['left'],r['right']),[]).append(r)
        for key,group in across.items():
            copy=[dict(r) for r in group]
            holm(copy)
            for r,c in zip(group,copy):
                r['p_holm_pools']=c['p_holm']
                r['n_pools']=c['holm_tests']
    for name,records in output.items():
        if records:write(REPORT/(name+'.csv'),records)
    print({name:len(x) for name,x in output.items()})


if __name__=='__main__':
    import sys
    run('--partial' in sys.argv)
