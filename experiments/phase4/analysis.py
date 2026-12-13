"""Frozen two-view evaluation. All new artifacts in phase four directories."""
import os,sys,csv,json,warnings,re
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr,pearsonr
from scipy.spatial.distance import pdist,squareform
from universal_profile import UniversalMap
import evaluate as ev
from methods import Map,medoids,cells,draw_stratified,issue_distance
from metrics import measure,auc,MEASURES,SEED
from profiles import rank_difficulty,behavior
from pyarrow.parquet import read_table
ROOT=ev.ROOT;D=ROOT/'data/phase4'; R=ROOT.parent/'report/Read2Score/12_12_phase4';R.mkdir(exist_ok=True)
PARAM=dict(alpha=.5,shared=.75,diversity=.5); MAIN='2-View Read-MoE-CAT';THREE='Read-MoE-CAT (3-View, +Interaction)';STATIC='Read-Static (2-View)'
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def dump(name,rows):
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def jsonl(p):return [json.loads(s) for s in p.read_text().splitlines()]
def avg(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');return np.nanmean(x,axis=0)
def boot(target, pred, idx, draws):
    if pred.ndim==1:return measure(target[idx],pred[idx])
    # Paired agent bootstrap integrates 32 random designs per sample for nonlinear ranks.
    trycount=draws.shape[1]; out=[]
    for start in range(0,len(idx),16):
        i=idx[start:start+16];d=draws[start:start+16]
        t=np.broadcast_to(target[i][:,None,:],(*d.shape,len(target)))
        p=pred[d[:,:,None],i[:,None,:]]
        z=measure(t.reshape(-1,len(target)),p.reshape(-1,len(target))).reshape(len(i),trycount,4)
        with warnings.catch_warnings():warnings.simplefilter('ignore');out.extend(np.nanmean(z,axis=1))
    out=np.asarray(out);out[:,0]=np.mean(np.mean(abs(pred-target)*100,axis=0)[idx],axis=1)
    return out
def score(pool,k,agents,y,preds,out):
    target=y.mean(axis=1);rng=np.random.default_rng(SEED)
    ix=rng.integers(len(y),size=(1000,len(y)));draws=rng.integers(1000,size=(1000,32))
    results={}
    for name,p in preds.items():
        b=boot(target,p,ix,draws); raw=measure(target,p);point=avg(raw);results[name]=(b,point)
        fields=dict(pool=pool,k=k,method=name,n=len(agents),items=y.shape[1],designs=len(raw))
        for j,m in enumerate(MEASURES):
            lo,hi=np.nanquantile(b[:,j],[.025,.975]);fields.update({m:point[j],m+'_lo':lo,m+'_hi':hi,m+'_design_sd':np.nanstd(raw[:,j]) if len(raw)>1 else ''})
        out['metrics'].append(fields)
        for j,a in enumerate(agents):
            z=np.atleast_2d(p)[:,j];out['predictions'].append(dict(pool=pool,k=k,method=name,agent=a,actual=target[j],estimate=z.mean(),bias_pp=100*(z.mean()-target[j]),expected_ae_pp=100*abs(z-target[j]).mean()))
    for j,m in enumerate(MEASURES):
        rr=[]
        for name,(b,point) in results.items():
            if name==MAIN:continue
            delta=(results[MAIN][0]-b)[:,j];delta=delta[np.isfinite(delta)]
            d=(results[MAIN][1]-point)[j]
            lo,hi=np.quantile(delta,[.025,.975]);p=(1+np.sum(abs(delta-d)>=abs(d)-1e-12))/(len(delta)+1)
            rr.append(dict(pool=pool,k=k,reference=name,metric=m,delta=d,lo=lo,hi=hi,p=p,n_boot=len(delta)))
        value=0
        for n,row in enumerate(sorted(rr,key=lambda r:r['p'])):
            value=max(value,min(1,row['p']*(len(rr)-n)));row['p_holm']=value
        out['paired']+=rr
def runpool(pool,agents,y,space,dist,ks,out,train=None,three=None,qspace=None,ids=None):
    fits=ev.history_sets(y,ev.oof(len(y)),train,max(ks));n=y.shape[1]
    for k in ks:
        print(pool,k,flush=True)
        cat=space.estimate(y,k,**PARAM)
        pred={MAIN:cat['rasch'],STATIC:space.estimate(y,k,**{**PARAM,'shared':1})['rasch']}
        if three:pred[THREE]=three.estimate(y,k,**PARAM)['rasch']
        if qspace:
            pred['Qwen30B 2-View']=qspace.estimate(y,k,**PARAM)['rasch']
            pred['Qwen difficulty / DS domain']=qspace.fixed_domain.estimate(y,k,**PARAM)['rasch']
        for name,g in [('Uniform',[np.arange(n)]),('Category-Stratified' if pool in ('BFCL800','Terminal89') else 'Repo-Stratified',cells(space.repo))]:
            pred[name]=draw_stratified(g,k,n,1000,np.random.default_rng(SEED+n+k))@y.T
        centers,labels=medoids(dist,k);pred['Issue-Medoids']=y[:,centers]@(np.bincount(labels)/n)
        for fold,index,h in fits:
            exact=h.deterministic(y[index],k)[0];mc=h.midrange(y[index],k,1000,np.random.default_rng(SEED+n+100*k+fold))
            for name,v in (exact|mc).items():
                if name not in pred:pred[name]=np.zeros((*v.shape[:-1],len(y)))
                pred[name][...,index]=v
        score(pool,k,agents,y,pred,out)
        if pool=='Controlled100':score('Drift6',k,agents[1:],y[1:],{s:p[...,1:] for s,p in pred.items()},out)
        for i,a in enumerate(agents):
            chosen=cat['selected'][i]; mask=np.ones(n,bool);mask[chosen]=False
            phat=expit(cat['theta'][i]-.5*space.b); err=y[i]-phat
            out['routes'].append(dict(pool=pool,k=k,agent=a,theta=cat['theta'][i],theta1=cat['levels'][i],core=json.dumps(cat['core'].tolist()),chosen=json.dumps(chosen.tolist()),unseen_residual_pp=100*err[mask].mean(),binned_ece_unseen_pp=100*sum(abs(err[mask & (np.minimum((phat*5).astype(int),4)==g)].sum()) for g in range(5))/mask.sum()))
    for i,(a,v) in enumerate(zip(agents,auc(y,-space.b))):
        out['transfer'].append(dict(pool=pool,reader='DeepSeek',agent=a,score=y[i].mean(),auc=v))
    if qspace:
        for a,t,v in zip(agents,y.mean(1),auc(y,-qspace.b)):out['transfer'].append(dict(pool=pool,reader='Qwen30B',agent=a,score=t,auc=v))
def reader(rows,ids):
    path=ROOT/'outputs/p4-reader-qwen30b-clean150'; aa={r['instance_id']:r for r in json.loads((path/'parse_audit.json').read_text())}
    raw={r['instance_id']:r for r in jsonl(path/'results.jsonl')}
    parsing=[]
    for uid,row in aa.items():
        lines=(raw[uid].get('raw_final_response') or '').splitlines()
        matches=[int(l.strip()) for l in lines if re.fullmatch(r'(?:100|[1-9]?[0-9])',l.strip())]
        last=matches[-1] if matches else None; terminal_line=row['normalized']
        row['normalized']=last
        row['valid']=last is not None and raw[uid]['status'] in ('completed','invalid_output') and row['clean']
        parsing.append(dict(instance_id=uid,strict=row['strict'],last_nonempty_line=terminal_line,last_standalone=last,valid=row['valid'],clean=row['clean'],forced=row['forced'],calls=raw[uid]['model_calls']))
    dump('reader_parsing.csv',parsing)
    # Swap difficulty only. Keep DeepSeek domain inputs fixed for a controlled substitution.
    new=[dict(r,p=(aa[i]['normalized'] or 0)/100 if aa[i]['valid'] else 0,output_tokens=aa[i]['output_tokens'],valid=int(aa[i]['valid'])) for i,r in zip(ids,rows)]
    rank_difficulty(new); dump('reader_pairs.csv',[dict(instance_id=i,b_ds=r['b'],b_qwen=q['b'],p_ds=r['p'],p_qwen=q['p'],strict=aa[i]['strict'],normalized=aa[i]['normalized'],valid=q['valid']) for i,r,q in zip(ids,rows,new)])
    fixed=Map(new,'interaction')
    for row,uid in zip(new,ids):row['main_module']=behavior(path/'tasks'/uid)['main_module']
    with (D/'qwen-clean150-profile.jsonl').open('w') as f:
        for row,uid in zip(new,ids):
            f.write(json.dumps({k:row[k] for k in ('instance_id','repo','main_module','issue_length','code_block','traceback','valid','p','b','output_tokens')}|{'strict':aa[uid]['strict'],'forced_final_call':aa[uid]['forced'],'clean':aa[uid]['clean']})+'\n')
    independent=Map(new,'interaction');independent.fixed_domain=fixed
    return independent
def main(pool):
    out={s:[] for s in ['metrics','predictions','paired','routes','transfer']}
    if pool in ('BFCL800','Terminal89'):
        name='bfcl' if pool=='BFCL800' else 'terminal'
        tasks=json.loads((D/(name+'-input.json')).read_text()); ids=[t['id'] for t in tasks]
        results=jsonl(ROOT/'outputs'/('p4-read-bfcl-official' if name=='bfcl' else 'p4-read-terminal')/'results.jsonl'); assert len(results)==len(ids)
        ratings={r['id']:r for r in results};space=UniversalMap(tasks,ratings)
        dump(name+'-profile.csv',[dict(id=t['id'],category=t['category'],p=ratings[t['id']]['p'],valid=ratings[t['id']]['valid'],b=b) for t,b in zip(tasks,space.b)])
        mat=readcsv(D/(name+'-matrix.csv'));y=np.array([[int(r[i]) for i in ids] for r in mat]); agents=[r['agent'] for r in mat]
        runpool(pool,agents,y,space,space.text_distance,[max(1,int(np.floor(.5+len(tasks)*r))) for r in [.05,.1,.15]],out)
    else:
        ids=[r['instance_id'] for r in jsonl(ev.PROFILE)]; extra=pool=='CleanReader'
        controlled=pool in ('Controlled100','Controlled100-5fold','Drift6-5fold')
        ids=ev.locked_ids(ids)[0] if pool=='Clean150' or extra else ids[:100] if controlled else ids[100:] if pool=='Rest400' else ids
        agents,y=ev.matrix('controlled' if controlled else 'strict' if pool=='Strict500' else 'public',ids);rows=ev.features(ids)
        if pool=='Drift6-5fold':agents,y=agents[1:],y[1:]
        text={r['instance_id']:r['problem_statement'] for r in read_table(ROOT/'data/verified-78f471b.parquet',columns=['instance_id','problem_statement']).to_pylist()}
        train=None
        if pool=='Controlled100':
            keep={r['agent'] for r in ev.load('submissions') if r['drift_train']=='True'};_,train=ev.matrix('public',ids,keep)
        runpool(pool,agents,y,Map(rows,'interaction'),issue_distance([text[i] for i in ids]),ev.SMALL if controlled else (15,20,30,45) if extra else ev.LARGE,out,train,Map(rows) if not extra else None,reader(rows,ids) if extra else None,ids)
    for s,rs in out.items():dump(pool+'-'+s+'.csv',rs)
if __name__=='__main__':main(sys.argv[1])
