"""Matched item-by-agent evaluation of three fixed DeepSeek reader protocols."""
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from integrity import ROOT, OUT, REPORT, AUDIT, REPORTS, SNAP
from protocol import atomic, sha, parse
from evaluate_phase5 import frozen, ORDER, FLAGSHIPS, SEED, ranks, records, csvout

ARMS=('OpenHands','Minimal-Bash','Tree-File-2Call')
RUNS=dict(zip(ARMS[1:],('p51-reader-minibash-dsflash-clean150','p51-reader-treefile2call-dsflash-clean150')))
P5=REPORTS/'12_12_phase5'
BUDGETS=(10,15,20,30,45)
B=4000
def price(i,c,o):return (i-c+.02*c+4*o)/1e6
def interval(values):return list(map(float,np.nanquantile(values,[.025,.975])))
def stats(point,draws):
    lo,hi=interval(draws)
    return dict(estimate=float(point),lo=lo,hi=hi,
                p=float((1+np.count_nonzero(np.abs(draws-point)>=abs(point)-1e-12))/(1+np.isfinite(draws).sum())))
def holm(rows):
    last=0
    for i,r in enumerate(sorted(rows,key=lambda z:z['p'])):
        last=max(last,min(1.,r['p']*(len(rows)-i)));r['p_holm']=last
def union_time(windows):
    total=0;end=-float('inf')
    for a,b in sorted(windows):
        if b>end:total+=b-max(a,end);end=b
    return total

def prepare(ids):
    maps={};costs=[];audit=[];smokes=[]
    hist={r['id']:r for r in records(P5/'items.csv') if r['reader']=='DS-ON' and r['pool']=='Clean150'}
    assert set(ids)==set(hist) and len(hist)==150
    for arm in ARMS:
        rows=[];windows=[];meter=Counter();missing_final=0;dirty=0;no_action=0
        for uid in ids:
            if arm=='OpenHands':
                h=hist[uid];file=ROOT/h['source'];assert sha(file.read_bytes())==h['sha256']
                original=json.loads(file.read_bytes());valid=h['valid']=='True'
                value=float(h['p']) if valid else None
                row=dict(id=uid,p=value,valid=valid,strict=h['strict']=='True',own_module=h['own_module'],output_tokens=int(h['output_tokens']),
                         reasoning_tokens=int(h['reasoning_tokens']))
                # The older trace records tool dispatches, not the observed stdout.
                actions=sum(json.loads(l.split(' ',1)[1]).get('tool') in ('terminal','file_editor')
                            for l in (file.parent/'container.log').read_text(errors='replace').splitlines()
                            if l.startswith('READ2SCORE_ACTION '))
                no_action+=not actions;row['observed']=actions
                calls=original['model_requests'];used=[c for c in calls if c.get('usage')]
                item_elapsed=original['elapsed_seconds'];end=file.stat().st_mtime
                windows.append((end-item_elapsed,end));dirty+=original['workspace_status']!=[]
                meter.update(i=original['input_tokens'],c=original['prompt_cache_hit_tokens'],o=original['output_tokens'],
                             t=row['reasoning_tokens'],requests=len(used),logical=original['model_calls'],seconds=item_elapsed,
                             errors=len(calls)-len(used))
                missing_final+=bool(original.get('forced_final_call'))
            else:
                folder=OUT/RUNS[arm];file=folder/'tasks'/uid/'result.json';original=json.loads(file.read_bytes())
                assert original['instance_id']==uid and original['workspace_status']==''
                v=original['value'];paths=original.get('files',[])
                if arm==ARMS[2]:
                    assert len(paths)<=5 and sum(b['chars'] for b in paths)<=48000 and all(b['chars']<=12000 for b in paths)
                    assert len(original['calls'])==2 and all(not c['tools'] for c in original['calls'])
                    assert 0<=original['tree_chars']<=24000
                    expect=(paths[0]['path'].split('/')[0] if paths and '/' in paths[0]['path'] else '.')
                    assert original['own_module']==expect
                else:
                    tools=[c['tools'] for c in original['calls']];assert len(tools)<=5 and tools[0]==['bash']
                    assert all(t==['bash','submit'] for t in tools[1:4]) and (len(tools)<5 or not tools[4])
                    assert len(tools)==5 or original['submit']
                assert parse(original['final_text'])[0]==v or original['calls'][-1]['returned_tools']
                no_action+=not original['observed']
                row=dict(id=uid,p=v/100 if v is not None else None,valid=v is not None,strict=original['strict'],
                         own_module=original['own_module'],output_tokens=original['output_tokens'],
                         reasoning_tokens=original['reasoning_tokens'],observed=original['observed'])
                row.update(read_mode=original.get('tree_mode','shell'),module_evidence=original['module_evidence'],
                           selected_files=len(paths) if arm==ARMS[2] else None,
                           blocked_commands=sum(bool(a.get('denied')) for a in original.get('actions',[])),
                           logical_calls=original['model_calls'],actual_calls=original['metered_requests'],
                           selected_truncated=sum(b['truncated'] for b in paths) if arm==ARMS[2] else None,
                           locator_finish=original['calls'][0]['finish'] if arm==ARMS[2] else None)
                windows.append((original['started'],original['ended']))
                ledger=[json.loads(l) for f in file.parent.glob('attempt-*.jsonl') for l in f.read_text().splitlines()]
                effective=[e for call in original['calls'] for e in call['attempts'] if 'usage' in e]
                assert sum(e['usage']['completion_tokens'] for e in effective)==row['output_tokens']
                for e in ledger:
                    assert e['max_tokens']==(2048 if e['rescue'] else 32768)
                    assert e['thinking']['type']==('disabled' if e['rescue'] else 'enabled')
                    if e['rescue']:assert not e['tools']
                    if 'usage' not in e:meter['errors']+=1; continue
                    u=e['usage'];meter.update(i=u['prompt_tokens'],c=u.get('prompt_cache_hit_tokens',0),
                        o=u['completion_tokens'],t=e['reasoning_tokens'] or 0,requests=1,rescues=int(e['rescue']))
                meter.update(logical=original['model_calls'],seconds=original['ended']-original['started'])
                missing_final+=len(original['calls'])==(5 if arm==ARMS[1] else 2)
            if row['valid']:
                row['invalid_cause']=''
            elif arm=='OpenHands':
                row['invalid_cause']=original['status']+' / '+str(calls[-1].get('finish_reason'))
            else:
                call=original['calls'][-1]
                text=(original.get('final_text') or '').strip()
                style=('visible tool markup' if 'dsml' in text.lower() or '<tool_call' in text.lower() else
                       'unsolicited tool calls' if call['returned_tools'] else 'empty' if not text else 'other non-integer')
                row['invalid_cause']=call['finish']+' / '+style
            row['source']=str(file.relative_to(ROOT));row['sha256']=sha(file.read_bytes());rows.append(row)
        ranks(rows)
        if arm=='OpenHands':
            assert all(abs(r['b']-float(hist[r['id']]['b']))<1e-12 for r in rows)
        maps[arm]=rows
        frequency=np.array(list(Counter(r['p'] for r in rows if r['valid']).values()),float)
        freq=frequency/frequency.sum();fee=price(meter['i'],meter['c'],meter['o'])
        wall=None
        if arm!='OpenHands':
            cfg=json.loads((OUT/RUNS[arm]/'run.json').read_bytes())
            wall=(OUT/RUNS[arm]/'finished.json').stat().st_mtime-cfg['started']
        costs.append(dict(reader=arm,n=len(rows),avg_model_calls=meter['logical']/150,avg_metered_requests=meter['requests']/150,
            input_tokens=meter['i'],cache_hit_tokens=meter['c'],cache_miss_tokens=meter['i']-meter['c'],completion_tokens=meter['o'],
            reasoning_tokens=meter['t'],visible_or_other_tokens=meter['o']-meter['t'],fee_yuan_150=fee,fee_yuan_500=fee*500/150,
            wall_seconds=wall,active_union_seconds=union_time(windows),sum_item_seconds=meter['seconds'],
            first_to_last_seconds=max(b for a,b in windows)-min(a for a,b in windows),
            valid=sum(r['valid'] for r in rows),strict=sum(r['strict'] for r in rows),entropy_bits=float(-sum(freq*np.log2(freq))),
            unique_probabilities=len(freq),no_repo_action=no_action,dirty=dirty,unmetered_requests=meter['errors'],recovery_requests=meter['rescues'],
            reserved_or_second_call=missing_final))
        for r in rows:audit.append(dict(reader=arm,**r))
    for arm,tag in zip(ARMS[1:],('minibash','treefile2call')):
        d=OUT/('p51-smoke3-'+tag);gate=json.loads((d/'gates.json').read_bytes());assert gate['passed']
        for f in sorted(d.glob('tasks/*/result.json')):
            r=json.loads(f.read_bytes());smokes.append(dict(reader=arm,id=r['instance_id'],calls=r['model_calls'],
                 observed=r['observed'],reasoning_by_call='|'.join(str(sum((e.get('reasoning_tokens') or 0) for e in c['attempts'])) for c in r['calls']),
                 final=r['value'],clean=r['workspace_status']==''))
    return maps,costs,audit,smokes

def additional_costs():
    rows=[]
    for tag in ('p51-audit-firstpass-minibash-smoke3','p51-audit-firstpass-minibash-clean150',
                'p51-smoke3-minibash','p51-smoke3-treefile2call'):
        d=OUT/tag;requests=[json.loads(l) for f in d.glob('tasks/*/attempt-*.jsonl') for l in f.read_text().splitlines()]
        us=[r['usage'] for r in requests if 'usage' in r]
        i=sum(u['prompt_tokens'] for u in us);c=sum(u.get('prompt_cache_hit_tokens',0) for u in us);o=sum(u['completion_tokens'] for u in us)
        rows.append(dict(run=tag,items=len(list(d.glob('tasks/*/result.json'))),metered=len(us),
                         input_tokens=i,cache_hit_tokens=c,completion_tokens=o,fee_yuan=price(i,c,o)))
    return rows

def groups(names,y):
    meta={r['agent']:r for r in records(ROOT/'data/phase3/submissions.csv')}
    public={r['agent']:r for r in records(ROOT/'data/phase3/public.csv')}
    out=[]
    for j,name in enumerate(names):
        m=meta[name];frame=m['framework']
        if not frame:
            path=ROOT/'external/swebench-experiments/evaluation/verified'/name/'README.md'
            assert path.read_text().startswith('# Prometheus');frame='Prometheus'
        out.append(dict(agent=name,framework=frame,source_framework=m['framework'],name=m['name'] or name,model=m['models'],
                        public500_rate=sum(int(v) for k,v in public[name].items() if k!='agent')/500,
                        clean150_rate=float(y[j].mean()),flagship=name in FLAGSHIPS,
                        shared_oh_prompt=name=='20250928_trae_doubao_seed_code'))
    ix=np.arange(len(names));fw=np.array([r['framework'] for r in out]);non=ix[fw!='OpenHands'];oh=ix[fw=='OpenHands']
    g={'All 67':ix,'Flagships':ix[[r['flagship'] for r in out]],'OpenHands':oh,'Non-OpenHands':non,
       'SWE-agent':ix[fw=='SWE-agent'],'Agentless':ix[np.char.startswith(fw,'Agentless')],'Moatless':ix[fw=='Moatless Tools'],
       'TRAE/Sonar/Rovo':ix[np.isin(fw,['TRAE','Sonar Foundation Agent','Atlassian Rovo Dev'])],
       'TRAE':ix[fw=='TRAE'],'Sonar':ix[fw=='Sonar Foundation Agent'],'Rovo':ix[fw=='Atlassian Rovo Dev'],
       'Non-OH excl. shared prompt':np.array([i for i in non if not out[i]['shared_oh_prompt']])}
    used=set()
    for i in oh:
        matches=sorted((j for j in non if j not in used),key=lambda j:(abs(out[i]['public500_rate']-out[j]['public500_rate']),names[j]))[:5]
        for j in matches:out[j]['matched_to']=names[i]
        used.update(matches)
    g['Score-matched non-OH']=np.array(sorted(used))
    assert len(oh)+len(non)==67 and len(g['Flagships'])==25 and all(len(z)>0 for z in g.values())
    return out,g

def weighted_aucs(y,s,weights):
    # Per-agent tie-aware Mann-Whitney statistic for multinomial resamples of the same tasks.
    _,inv=np.unique(s,return_inverse=True);idx=inv.argsort(kind='stable')
    starts=np.r_[0,np.where(np.diff(inv[idx]))[0]+1];arr=[]
    for w in np.array_split(weights,40):
        counts=np.add.reduceat(w[:,idx],starts,axis=1);mid=(np.cumsum(counts,axis=1)-.5*counts)[:,inv]
        pos=w@y.T;den=pos*(w.sum(1)[:,None]-pos)
        arr.append(np.divide((mid*w)@y.T-.5*pos**2,den,out=np.full_like(pos,np.nan),where=den>0))
    return np.vstack(arr)

def compare(maps,names,y,subgroups):
    rng=np.random.default_rng(SEED);n=y.shape[1]
    weights=rng.multinomial(n,np.full(n,1/n),B);auc={};wt={};per=[]
    for arm,rows in maps.items():
        s=-np.array([r['b'] for r in rows]);auc[arm]=frozen.auc(y,s);wt[arm]=weighted_aucs(y,s,weights)
        assert np.allclose(weighted_aucs(y,s,np.ones((40,n),int))[0],auc[arm])
        per.extend(dict(reader=arm,agent=a,auc=float(v)) for a,v in zip(names,auc[arm]))
    estimates=[];paired=[];effects={};bias=[]
    for group,ix in subgroups.items():
        idx=ix[rng.integers(len(ix),size=(B,len(ix)))];point={};boot={}
        for arm in ARMS:
            point[arm]=float(auc[arm][ix].mean())
            boot[arm]=np.nanmean(np.take_along_axis(wt[arm],idx,axis=1),axis=1)
            lo,hi=interval(boot[arm]);estimates.append(dict(group=group,reader=arm,agents=len(ix),auc=point[arm],lo=lo,hi=hi))
        pairs=[]
        for a,b in combinations(ARMS,2):
            d=point[a]-point[b];dist=boot[a]-boot[b]
            pairs.append(dict(group=group,left=a,right=b,agents=len(ix),**stats(d,dist)));effects[group,a,b]=d,dist
        holm(pairs);paired.extend(pairs)
    for comparator in ('Non-OpenHands','Non-OH excl. shared prompt','Score-matched non-OH'):
        contrasts=[]
        for b in ARMS[1:]:
            x,bx=effects['OpenHands',ARMS[0],b];z,bz=effects[comparator,ARMS[0],b]
            contrasts.append(dict(reader=b,control=comparator,n_oh=len(subgroups['OpenHands']),n_control=len(subgroups[comparator]),
                             oh_gap=x,control_gap=z,**stats(x-z,bx-bz)))
        holm(contrasts);bias.extend(contrasts)
    geometry=[]
    for a,b in combinations(ARMS,2):
        x,z=[np.array([r['b'] for r in maps[j]]) for j in (a,b)]
        geometry.append(dict(left=a,right=b,n=len(x),spearman=float(spearmanr(x,z).statistic),pearson=float(pearsonr(x,z).statistic)))
    return geometry,per,estimates,paired,bias

def endpoints(ids,names,y,maps):
    ref=records(P5/'metrics.csv');met=[];individual=[];effects={};base=frozen.ev.features(ids);t=y.mean(1)
    idx=np.random.default_rng(SEED).integers(len(t),size=(1000,len(t)))
    for arm,rows in maps.items():
        for domain in ('shared','own'):
            features=[dict(a,b=r['b'],valid=r['valid'],main_module=r['own_module'] if domain=='own' else a['main_module']) for a,r in zip(base,rows)]
            space=frozen.Map(features,'interaction')
            for k in BUDGETS:
                for mode,frac in [('CAT',.75),('Static',1.)]:
                    fit=space.estimate(y,k,**(frozen.PARAM|{'shared':frac}))
                    pred=fit['rasch'];point=frozen.measure(t,pred)[0];boot=frozen.measure(t[idx],pred[idx])
                    effects[k,domain,mode,arm]=point,boot
                    r=dict(k=k,reader=arm,method=mode,domain=domain)
                    for j,m in enumerate(frozen.MEASURES):
                        r[m]=float(point[j]);r[m+'_lo'],r[m+'_hi']=interval(boot[:,j])
                    met.append(r)
                    individual.extend(dict(k=k,reader=arm,method=mode,domain=domain,agent=name,truth=float(tr),prediction=float(pr)) for name,tr,pr in zip(names,t,pred))
                    if arm=='OpenHands':
                        prior=next(rr for rr in ref if rr['pool']=='Clean150' and rr['k']==str(k) and rr['method']==mode+'/DS-ON/'+domain)
                        assert all(abs(r[m]-float(prior[m]))<1e-8 for m in frozen.MEASURES)
    for row in ref:
        if row['pool']=='Clean150' and row['method'] in ('Uniform','gp-IRT','Outcome-KRR'):
            met.append(dict(k=int(row['k']),reader='Baseline',method=row['method'],domain='—',
                    **{k:float(row[k]) for m in frozen.MEASURES for k in (m,m+'_lo',m+'_hi')}))
    assert len(met)==75
    pairs=[]
    for k in BUDGETS:
        for domain in ('shared','own'):
            for mode in ('CAT','Static'):
                for i,m in enumerate(frozen.MEASURES):
                    group=[]
                    for a,b in combinations(ARMS,2):
                        pa,ba=effects[k,domain,mode,a];pb,bb=effects[k,domain,mode,b]
                        group.append(dict(k=k,domain=domain,method=mode,metric=m,left=a,right=b,
                                     **stats(pa[i]-pb[i],ba[:,i]-bb[:,i])))
                    holm(group);pairs.extend(group)
    return met,individual,pairs

def main():
    assert str(REPORT.relative_to(ROOT.parent)) not in json.loads(SNAP.read_bytes())['roots']
    REPORT.mkdir(exist_ok=True)
    ids=ORDER['CleanReader'];assert len(set(ids))==150 and set(ids)=={x['instance_id'] for x in json.loads((ROOT/'data/verified-clean-heldout150.json').read_bytes())}
    maps,costs,items,smokes=prepare(ids)
    names,y=frozen.ev.matrix('public',ids);md,sg=groups(names,y)
    geom,per,aucs,paired,bias=compare(maps,names,y,sg)
    common=np.array([all(maps[a][j]['valid'] for a in ARMS) for j in range(len(ids))])
    same={a:[r for j,r in enumerate(rr) if common[j]] for a,rr in maps.items()}
    _,_,valid_aucs,valid_pairs,valid_bias=compare(same,names,y[:,common],sg)
    for row in [*valid_aucs,*valid_pairs,*valid_bias]:row['items']=int(common.sum())
    grounded=common & np.array([all(bool(maps[a][j]['observed']) for a in ARMS) for j in range(len(ids))])
    grounded_rows={a:[r for j,r in enumerate(rr) if grounded[j]] for a,rr in maps.items()}
    _,_,ground_aucs,_,ground_bias=compare(grounded_rows,names,y[:,grounded],sg)
    for row in [*ground_aucs,*ground_bias]:row['items']=int(grounded.sum())
    met,pred,endpoint_pairs=endpoints(ids,names,y,maps)
    extras=additional_costs()
    tables=dict(costs=costs,additional_costs=extras,items=items,smokes=smokes,solver_groups=md,geometry=geom,agent_auc=per,auc=aucs,auc_paired=paired,bias=bias,
                metrics=met,endpoint_pairs=endpoint_pairs,score_predictions=pred,common_valid_auc=valid_aucs,common_valid_pairs=valid_pairs,common_valid_bias=valid_bias,
                valid_and_read_auc=ground_aucs,valid_and_read_bias=ground_bias)
    for name,rows in tables.items():csvout(REPORT/(name+'.csv'),rows)
    atomic(REPORT/'summary.json',dict(pool='Clean150',submissions=67,flagships=25,bootstrap=B,seed=SEED,
            shared_ratio=.75,slope=.5,diversity=.5,ridge=.25,weights=[.5,.5],budgets=BUDGETS,
            manifest_sha256=sha((ROOT/'data/verified-clean-heldout150.json').read_bytes()),
            costs=costs,additional_costs=extras,geometry=geom,auc=aucs,auc_paired=paired,bias=bias,metrics=met,smokes=smokes,
            common_valid_n=int(common.sum()),common_valid_auc=valid_aucs,common_valid_bias=valid_bias,
            grounded_n=int(grounded.sum()),grounded_auc=ground_aucs,grounded_bias=ground_bias,
            invalid_causes={a:dict(Counter(r['invalid_cause'] for r in maps[a] if not r['valid'])) for a in ARMS}))
if __name__=='__main__':main()

