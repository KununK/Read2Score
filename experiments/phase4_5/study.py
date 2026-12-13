"""Paired evaluation on the fixed phase-four agent matrices. Readers never receive labels."""
import csv
import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import pearsonr, rankdata, spearmanr

from receipts import base_and_retries,available_rows
from paths import ROOT, DATA, P4, OLD, REPORT, csvout, digest, lines, records

sys.path.insert(1, str(ROOT/'experiments/phase4'))
import analysis as frozen

ORDER = json.loads((P4/'item-order.json').read_text())
SEED = frozen.SEED
OUT = ROOT/'outputs'
ARMS = {
    'Terminal89': {'L0':'p4-read-terminal','L0-cap':'p45-read-terminal-l0-capmatch',
                   'L1':'p45-read-terminal-l1-think','L2':'p45-read-terminal-l2-env-think'},
    'BFCL800': {'L0':'p4-read-bfcl-official','L0-cap':'p45-read-bfcl-l0-capmatch',
                'L0-Think':'p45-read-bfcl-l0-think','L1':'p45-read-bfcl-l1-initstate-think',
                'L2':'p45-read-bfcl-l2-fullspec-think'},
}
KS = {'Clean150':(15,20,30,45),'Terminal89':(4,9,13),'BFCL800':(40,80,120)}
FLAGSHIPS = {r['agent'] for r in records(OLD/'flagships.csv') if r['above70']=='True'}
assert len(FLAGSHIPS)==25

def pick(rows, ids, key):
    lookup = {r[key]:r for r in rows}
    assert len(rows)==len(lookup) and set(ids)<=lookup.keys()
    return [lookup[i] for i in ids]

def flagged_aucs(y,b,p,agents,groups,arm,pool,out):
    difficulty = frozen.auc(y,-np.asarray(b))
    probability = frozen.auc(y,np.asarray(p))
    for i,a in enumerate(agents):
        out['agent_auc'].append(dict(pool=pool,arm=arm,agent=a,actual=y[i].mean(),
                                     auc=difficulty[i],probability_auc=probability[i]))
    for group,mask in groups.items():
        for score,vals in [('difficulty',difficulty),('probability',probability)]:
            v=vals[np.asarray(mask)&np.isfinite(vals)]
            if not len(v): continue
            draw=np.random.default_rng(SEED).choice(v,(2000,len(v))).mean(1)
            lo,hi=np.quantile(draw,[.025,.975])
            out['auc'].append(dict(pool=pool,arm=arm,group=group,score=score,items=len(b),agents=sum(mask),
                                   defined=len(v),mean=v.mean(),lo=lo,hi=hi))

def profile(pool,arm,rows,agents,y,out,reference=None,slices=None):
    frozen.rank_difficulty(rows)
    groups={'all':[True]*len(y)}
    if pool in ('Clean150','First100'):groups['flagship']=[a in FLAGSHIPS for a in agents]
    cuts={'all':np.ones(len(rows),bool)} | (slices or {})
    for cut,mask in cuts.items():
        sub=[r for keep,r in zip(mask,rows) if keep]
        p=np.array([r['p'] for r in sub]); b=np.array([r['b'] for r in sub])
        flagged_aucs(y[:,mask],b,p,agents,groups,arm,pool if cut=='all' else pool+'/'+cut,out)
        vals=[r['p'] for r in sub if r['valid']]
        cnt=Counter(vals)
        freq=np.array(list(cnt.values()))/len(vals) if vals else np.array([])
        refs=np.asarray(reference)[mask] if reference is not None else None
        subset=[r.get('input_sha256') for r in sub]
        row=dict(pool=pool,slice=cut,arm=arm,items=len(sub),valid=len(vals),unique_probability=len(cnt),
                 modes='|'.join(str(k) for k,v in sorted(cnt.items()) if v==max(cnt.values())),
                 mode_share=max(freq) if len(freq) else None,
                 entropy_bits=float(-np.sum(freq*np.log2(freq))) if len(freq) else None,
                 unique_inputs=len(set(subset)) if all(subset) else None,
                 unique_input_fraction=len(set(subset))/len(sub) if all(subset) else None,
                 repeated_instances=sum(v for v in Counter(subset).values() if v>1) if all(subset) else None,
                 pearson_to_ds=pearsonr(b,refs).statistic if refs is not None else None,
                 spearman_to_ds=spearmanr(b,refs).statistic if refs is not None else None)
        for key in ('reasoning_tokens','output_tokens','calls','repo_actions','forced','clean','strict','thought_observed'):
            known=[r[key] for r in sub if r.get(key) is not None]
            if known:
                row.update({key+'_known':len(known),key+'_sum':int(sum(known)),key+'_mean':np.mean(known),
                            key+'_p25':np.quantile(known,.25) if key not in ('forced','clean','strict','thought_observed') else '',
                            key+'_median':np.median(known),key+'_p90':np.quantile(known,.90) if key not in ('forced','clean','strict','thought_observed') else ''})
        if all('calls' in r for r in sub):row['single_call']=sum(r['calls']==1 for r in sub)
        if all('repo_actions' in r for r in sub):row['no_repo_actions']=sum(r['repo_actions']==0 for r in sub)
        out['profiles'].append(row)
    for r in rows:
        out['items'].append({'pool':pool,'arm':arm}|{k:r.get(k) for k in ('id','p','b','valid','input_sha256','output_tokens','reasoning_tokens','thought_observed','calls','repo_actions','forced','clean','strict')})

def domain_scales(space,tasks,ids):
    spaces={}
    audit=pick(records(DATA/'bfcl_fields_audit.csv'),ids,'id')
    scale=np.array([[len(t['text']),int(t.get('turns',1)),int('```' in t['text'])] for t in tasks])
    expanded=np.column_stack([scale[:,0],[int(r['turns']) for r in audit],scale[:,2],[int(r['config_bytes']) for r in audit]])
    def structure(u):
        ranks=(rankdata(u,axis=0)-.5)/len(u)
        return cdist(ranks,ranks,'cityblock')/u.shape[1]
    import copy
    for label,coords in [('L2+turns',expanded[:,:3]),('L2+Domain',expanded)]:
        enhanced=copy.copy(space);enhanced.cache={}
        enhanced.domain_distance=space.domain_distance+.2*(structure(coords)-structure(scale))
        enhanced.dist=.5*enhanced.domain_distance+.5*abs(expit(space.b)[:,None]-expit(space.b))
        spaces[label]=enhanced
    return spaces

def packets(pool,agents,y,tasks,out,omit_incomplete=False):
    bench='bfcl' if pool=='BFCL800' else 'terminal'
    spaces={}
    for arm,run in ARMS[pool].items():
        path=OUT/run
        if arm!='L0' and not (path/'finished.json').is_file():
            if omit_incomplete and len(available_rows(path))<len(tasks):continue
            if len(available_rows(path))<len(tasks):raise RuntimeError('Unfinished '+run)
        ids=[r['id'] for r in tasks]
        raw=lines(path/'results.jsonl') if arm=='L0' else base_and_retries(path,wait=True);assert len(raw)==len(ids)
        rows=pick(raw,ids,'id')
        for t,r in zip(tasks,rows):
            base={'initial_user_request':t['text']}
            if bench=='bfcl':base['initial_tool_schemas']=t['schemas']
            h=digest(json.dumps(base,ensure_ascii=False))
            if arm in ('L0','L0-cap','L0-Think') or (bench=='terminal' and arm=='L1'):
                assert r.get('input_sha256',h)==h
                r['input_sha256']=h
            r.setdefault('reasoning_tokens',0)
            r.setdefault('thought_observed',False);r.update(calls=1,strict=r['valid'])
            if not r.get('finish'):raise RuntimeError('Unresolved transport failure '+run+' '+r['id'])
        if bench=='bfcl':
            slices={c:np.array([t['category']==c for t in tasks]) for c in sorted({t['category'] for t in tasks})}
        else:slices=None
        profile(pool,arm,rows,agents,y,out,slices=slices)
        space=frozen.UniversalMap(tasks,{r['id']:r for r in rows})
        spaces[arm]=space
        if arm=='L2' and bench=='bfcl':
            # Preserve the exact original domain for the content-only contrast, then change just metadata.
            spaces.update(domain_scales(space,tasks,ids))
    return spaces

def swe(agents,y,ids,out,partial=False):
    base=frozen.ev.features(ids)
    spaces={}
    for name,folder in [('DS-ON',None),('DS-OFF','p45-reader-dsflash-nothink-clean150'),
                        ('Q30-OFF','p4-reader-qwen30b-clean150'),
                        ('Q14-ON','p45-reader-qwen3-14b-think-clean150'),('Q14-OFF','p45-reader-qwen3-14b-nothink-clean150'),
                        ('Q14-grounded','p45-reader-qwen3-14b-think-repogrounded-clean150')]:
        if folder and not (OUT/folder/'results.jsonl').exists():
            if name=='Q14-grounded' or partial:continue
            raise RuntimeError('Unfinished '+folder)
        if folder:
            raw=pick(lines(OUT/folder/'results.jsonl'),ids,'instance_id')
        extra=None
        if name.startswith('Q14'):extra=pick(json.loads((OUT/folder/'p45-audit.json').read_text()),ids,'id')
        if name=='Q30-OFF':extra=pick(lines(P4/'qwen-clean150-profile.jsonl'),ids,'instance_id')
        rows=[]
        for i,(uid,old) in enumerate(zip(ids,base)):
            r=dict(old,id=uid,strict=bool(old['valid']),forced=old['forced_final_call'],calls=old['model_calls'],repo_actions=old['actions'])
            if folder:
                rawrow=raw[i];source=OUT/folder/'tasks'/uid
                obs=frozen.behavior(source)
                r.update(output_tokens=rawrow['output_tokens'],calls=rawrow['model_calls'],clean=rawrow['workspace_status']==[],
                         forced=rawrow['forced_final_call'],repo_actions=obs['actions'],own_module=obs['main_module'])
            else:
                source=OUT/old['source']/'tasks'/uid
                rawrow=json.loads((source/'result.json').read_text())
                assert rawrow['status']==old['status']
            visible=re.sub(r'<think>.*?</think>','',rawrow.get('raw_final_response') or '',flags=re.S).strip()
            matches=[int(x.strip()) for x in visible.splitlines() if re.fullmatch(r'(?:100|[1-9]?[0-9])',x.strip())]
            permitted=rawrow['status'] in ('completed','invalid_output') and rawrow['workspace_status']==[]
            r.update(strict=bool(permitted and re.fullmatch(r'(?:100|[1-9]?[0-9])',visible)),valid=bool(permitted and matches),
                     p=matches[-1]/100 if permitted and matches else 0)
            if name=='DS-OFF':
                log=json.loads((source/'result.json').read_text())
                r['reasoning_tokens']=sum(((c.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens',0) for c in log['model_requests'])
            elif name=='Q30-OFF':
                assert r['p']==extra[i]['p'] and r['valid']==bool(extra[i]['valid'])
                r['reasoning_tokens']=None
            elif name.startswith('Q14'):
                assert r['p']==extra[i]['p'] and r['valid']==bool(extra[i]['valid'])
                r.update(reasoning_tokens=extra[i]['reasoning_tokens'],thought_observed=extra[i]['nonempty_thinking'])
            if name!='Q30-OFF':r.setdefault('thought_observed',bool(r['reasoning_tokens']))
            rows.append(r)
        frozen.rank_difficulty(rows)
        if name=='DS-ON':ref=[r['b'] for r in rows]
        profile('Clean150',name,rows,agents,y,out,reference=ref)
        # Match domain features across the ON/OFF readers. Export a second, independently profiled domain.
        spaces[name]=frozen.Map(rows,'interaction')
        if folder:spaces[name+'-ownDomain']=frozen.Map([dict(r,main_module=r['own_module']) for r in rows],'interaction')
        strict=[dict(r,valid=r['strict'],p=r['p'] if r['strict'] else 0) for r in rows]
        profile('Clean150',name+'-strict',strict,agents,y,out,reference=ref)
        # Some readers have fewer strictly eligible items than the largest budget.
        spaces[name+'-strict']=frozen.Map(strict,'interaction')
    return spaces

def model_groups(agents):
    groups=[]
    rules=[('openai',r'^(gpt-|o[0-9])'),('qwen',r'qwen|hammer|arch-agent|phronetic-ai|salesforce_xlam'),('claude',r'claude'),('gemini',r'gemini'),
           ('gemma',r'gemma'),('llama',r'llama|bitagent|coalm|toolace'),('mistral',r'mistral|ministral|bielik'),('cohere',r'^command-'),
           ('deepseek',r'deepseek'),('grok',r'grok'),('xlam',r'xlam'),('granite',r'granite'),
           ('hammer',r'hammer'),('arch-agent',r'arch-agent'),('nanbeige',r'nanbeige'),('nova',r'^nova-'),
           ('falcon',r'falcon'),('CoALM',r'coalm'),('minicpm',r'minicpm')]
    for agent in agents:
        lower=agent.lower()
        groups.append(next((name for name,pat in rules if re.search(pat,lower)),lower.split('_')[0].removesuffix('-fc')))
    from collections import Counter
    counts=Counter(groups);loads=np.zeros(5,int);assignment={}
    # GroupKFold without shuffling: assign the largest family to the fold of lowest current weight.
    for g,m in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0])):
        f=int(np.argmin(loads));assignment[g]=f;loads[f]+=m
    folds=np.array([assignment[g] for g in groups]);assert len(set(folds))==5
    csvout(REPORT/'bfcl_family_folds.csv',[dict(agent=a,family=g,fold=int(i)) for a,g,i in zip(agents,groups,folds)])
    return folds

def paired_fields(left,right,b0,b1,p0,p1,pool,k,metrics):
    rows=[]
    for j,m in enumerate(metrics):
        delta=p0[j]-p1[j];bs=b0[:,j]-b1[:,j];bs=bs[np.isfinite(bs)]
        lo,hi=np.quantile(bs,[.025,.975])
        pv=(1+np.count_nonzero(abs(bs-delta)>=abs(delta)-1e-12))/(len(bs)+1)
        rows.append(dict(pool=pool,k=k,left=left,right=right,metric=m,delta=delta,lo=lo,hi=hi,p=pv,boot=len(bs)))
    return rows

def aggregate(pool,k,agents,y,pred,out):
    rng=np.random.default_rng(SEED);t=y.mean(axis=1)
    ix=rng.integers(len(t),size=(1000,len(t)));design=rng.integers(1000,size=(1000,32))
    bootstrap={};points={}
    for name,z in pred.items():
        assert np.isfinite(z).all()
        b=frozen.boot(t,z,ix,design); v=frozen.measure(t,z);point=frozen.avg(v)
        bootstrap[name],points[name]=b,point
        row=dict(pool=pool,k=k,method=name,agents=len(agents),items=y.shape[1],designs=len(v))
        for j,m in enumerate(frozen.MEASURES):
            lo,hi=np.nanquantile(b[:,j],[.025,.975])
            row.update({m:point[j],m+'_lo':lo,m+'_hi':hi,m+'_sd':np.nanstd(v[:,j]) if len(v)>1 else ''})
        out['metrics'].append(row)
        for i,agent in enumerate(agents):
            estimates=np.atleast_2d(z)[:,i]
            out['predictions'].append(dict(pool=pool,k=k,method=name,agent=agent,actual=t[i],estimate=estimates.mean(),
                                           expected_abs_error_pp=100*abs(estimates-t[i]).mean()))
    pairs=set()
    for name in pred:
        if '/' in name:
            for baseline in pred:
                if '/' not in baseline:pairs.add((name,baseline))
            if name.startswith('CAT/'):pairs.add((name,name.replace('CAT/','Static/',1)))
    for prefix in ('CAT/','Static/'):
        steps=([('DS-ON','DS-OFF'),('Q14-ON','Q14-OFF'),('Q14-ON','DS-ON'),('Q14-OFF','DS-OFF'),('Q14-grounded','Q14-ON'),('Q14-ON','Q30-OFF')] if pool=='Clean150' else
               [('L0-cap','L0'),('L1','L0'),('L1','L0-cap'),('L2','L1')] if pool=='Terminal89' else
               [('L0-cap','L0'),('L0-Think','L0'),('L0-Think','L0-cap'),('L1','L0-Think'),('L2','L1'),('L2+turns','L2'),('L2+Domain','L2+turns'),('L2+Domain','L2')])
        for new,old in steps:
            if prefix+new in pred and prefix+old in pred:pairs.add((prefix+new,prefix+old))
    if pool=='Clean150':
        for name in pred:
            for suffix in ('-strict','-ownDomain'):
                if name.endswith(suffix) and name.removesuffix(suffix) in pred:pairs.add((name,name.removesuffix(suffix)))
    if 'gp-IRT grouped' in pred:pairs.add(('gp-IRT grouped','gp-IRT'))
    results=[]
    for a,b in sorted(pairs):
        results+=paired_fields(a,b,bootstrap[a],bootstrap[b],points[a],points[b],pool,k,frozen.MEASURES)
    if pool=='Clean150':
        for method in ('CAT/','Static/'):
            required=[method+s for s in ('DS-ON','DS-OFF','Q14-ON','Q14-OFF')]
            if all(n in pred for n in required):
                a,b,c,d=required
                results+=paired_fields(method+'DS ON−OFF',method+'Q14 ON−OFF',bootstrap[a]-bootstrap[b],
                                       bootstrap[c]-bootstrap[d],points[a]-points[b],points[c]-points[d],pool,k,frozen.MEASURES)
    for metric in frozen.MEASURES:
        selected=sorted((r for r in results if r['metric']==metric),key=lambda r:r['p'])
        prev=0
        for i,r in enumerate(selected):
            prev=max(prev,min(1,(len(selected)-i)*r['p']));r['p_holm']=prev
    out['paired']+=results

def evaluate(pool,partial=False):
    out=defaultdict(list);ids=ORDER['CleanReader' if pool=='Clean150' else pool]
    if pool=='Clean150':
        agents,y=frozen.ev.matrix('public',ids)
        spaces=swe(agents,y,ids,out,partial)
        raw=frozen.read_table(ROOT/'data/verified-78f471b.parquet',columns=['instance_id','problem_statement']).to_pylist()
        dist=frozen.issue_distance([r['problem_statement'] for r in pick(raw,ids,'instance_id')])
    else:
        bench='bfcl' if pool=='BFCL800' else 'terminal'
        tasks=pick(json.loads((P4/(bench+'-input.json')).read_text()),ids,'id')
        mat=records(P4/(bench+'-matrix.csv'));agents=[r['agent'] for r in mat]
        y=np.array([[int(r[i]) for i in ids] for r in mat],float)
        spaces=packets(pool,agents,y,tasks,out,omit_incomplete=partial);dist=spaces['L0'].text_distance
    assert np.isin(y,[0,1]).all()
    lookup={r['agent']:int(r['test_fold']) for r in records(OLD/'folds.csv') if r['pool']==('CleanReader' if pool=='Clean150' else pool)}
    folds=np.array([lookup[a] for a in agents])
    assert np.array_equal(folds,frozen.ev.oof(len(y)))
    ks=KS[pool];fits={'':frozen.ev.history_sets(y,folds,None,max(ks))}
    if pool=='BFCL800':fits[' grouped']=frozen.ev.history_sets(y,model_groups(agents),None,max(ks))
    for k in ks:
        print(pool,k,flush=True);pred={}
        for name,space in spaces.items():
            if int(space.valid.sum())<k:continue
            for method,shared in [('CAT',.75),('Static',1)]:
                pred[method+'/'+name]=space.estimate(y,k,**(frozen.PARAM|{'shared':shared}))['rasch']
        n=len(ids);first=next(iter(spaces.values()))
        for name,groups in [('Uniform',[np.arange(n)]),('Category-Stratified',frozen.cells(first.repo))]:
            pred[name]=frozen.draw_stratified(groups,k,n,1000,np.random.default_rng(SEED+n+k))@y.T
        sel,assignment=frozen.medoids(dist,k);pred['Prompt-Medoids']=y[:,sel]@(np.bincount(assignment)/n)
        for suffix,splits in fits.items():
            for _,ix,model in splits:
                result=model.deterministic(y[ix],k)[0]
                for name in (['gp-IRT'] if suffix else ['gp-IRT','Outcome-KRR']):
                    pred.setdefault(name+suffix,np.zeros(len(y)))[ix]=result[name]
        aggregate(pool,k,agents,y,pred,out)
    for key,rows in out.items():csvout(REPORT/(pool+'-'+key+'.csv'),rows)

if __name__=='__main__':evaluate(sys.argv[1], '--partial' in sys.argv)
