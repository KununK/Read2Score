"""Paired two-way bootstrap on frozen OOF predictions. No model invocation or refitting."""
import os,sys,json,csv,warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
from cat_io import ROOT,DATA,OUT,STATIC,MOE,FREE,BATCH,ZERO,GP,ONLINE,UNLOCK75,UNLOCK25,STATIC_HIST,INTERCEPT,MATCHED,PRIMARY,records,panel
import cat_io as cat
sys.path.insert(1,str(ROOT/'experiments/phase3'))
from metrics import measure
R=ROOT.parent/'report/Read2Score/12_16_phase6_1'
T=ROOT/'data/phase6_1'/'statistics'
SEED=20261211
B=1000
CORE=['Public500','Terminal89','BFCL800','GAIA165','TAU-Airline50','CORE45']
ALL=CORE+['Rest400','Controlled100','Clean150']
DS,HI='DS','History'
HDS='Hist-DSCore-2PL-Matched'
DGP='DS-GPCore-Matched'
HGP='Hist-GPCore-2PL-Matched'
K0='mean'
K1='observed'
COLD=[STATIC,MOE,FREE,BATCH,ZERO]
METS=['mae','rmse','tau','rho','bias','error_sd']
AA=['Astra','Luna','Ensemble']
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,data):
    cols=list(dict.fromkeys(k for d in data for k in d))
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as h:
        c=csv.DictWriter(h,fieldnames=cols);c.writeheader()
        for x in data:c.writerow({k:(v if not isinstance(v,(float,np.floating)) or np.isfinite(v) else '') for k,v in x.items()})
    tmp.replace(p)
def holm(group):
    ok=[r for r in group if np.isfinite(r['p'])]
    running=0.
    for j,r in enumerate(sorted(ok,key=lambda r:r['p'])):
        running=max(running,min(1.,(len(ok)-j)*r['p']))
        r.update(holm_p=running,tests=len(ok))
def desc(draws,est):
    x=draws[np.isfinite(draws)]
    lo,hi=(np.percentile(x,[2.5,97.5]) if len(x) else [np.nan]*2)
    p=(1+np.count_nonzero(abs(x-est)>=abs(est)-1e-12))/(1+len(x)) if len(x) and np.isfinite(est) else np.nan
    return dict(delta=est,lo=lo,hi=hi,p=p,n_boot=len(x))
def stats(truth,pred):
    e=100*(pred-truth)
    return np.column_stack([measure(truth,pred),np.mean(e,axis=-1),np.std(e,axis=-1)])
def draw(y):
    m,n=y.shape;rng=np.random.default_rng(SEED)
    idx=rng.integers(m,size=(B,m));q=rng.multinomial(n,np.full(n,1/n),size=B)
    reference=np.take_along_axis((q@y.T)/n,idx,axis=1)
    return idx,reference
def eligible_pairs(values,readers):
    def arm(m,r=DS,o=K0):return (r,m,o)
    def hist(m,o=K0):return (HI,m,o)
    for r in readers:
        for left,right in [(FREE,MOE),(BATCH,MOE),(BATCH,FREE),(BATCH,STATIC),(ZERO,MOE),(ZERO,STATIC),(FREE,STATIC),(MOE,STATIC),(BATCH,ZERO)]:
            yield 'waves',arm(left,r),arm(right,r)
        for a,b in [(UNLOCK75,MOE),(FREE,UNLOCK75),(UNLOCK25,FREE),(BATCH,UNLOCK25)]:
            yield 'core_controls',arm(a,r),arm(b,r)
        for a in COLD:
            yield 'replacement',arm(a,r,K1),arm(a,r)
            for h in (GP,ONLINE):
                yield 'warm_cold',arm(a,r),hist(h)
            if r!=DS:yield 'readers',arm(a,r),arm(a,DS)
            if r in ('Luna','Ensemble') and 'Astra' in readers:yield 'readers',arm(a,r),arm(a,'Astra')
    yield 'replacement',hist(ONLINE,K1),hist(ONLINE)
    for left,right in [(hist(ONLINE),hist(GP)),(hist(STATIC_HIST,K1),hist(GP)),(hist(STATIC_HIST),hist(STATIC_HIST,K1)),
                       (hist(ONLINE),hist(STATIC_HIST)),(hist(INTERCEPT),arm(ZERO)),(hist(MATCHED),hist(INTERCEPT)),
                       (hist(MATCHED),arm(ZERO)),(hist(ONLINE),hist(MATCHED))]:
        yield 'attribution',left,right
    if hist(HDS) in values:
        for a,b in [(hist(HDS),arm(STATIC)),(hist(MATCHED),hist(HDS)),(hist(MATCHED),hist(HGP)),
                   (hist(HGP),hist(DGP)),(arm(ZERO),hist(DGP)),(hist(HGP),hist(GP))]:
            yield 'factorial',a,b
def decompose(a):
    """Return error reductions (positive=improves). Scalar or vector draws."""
    def h(m,o=K0):return a[HI,m,o]
    def d(m):return a[DS,m,K0]
    gp=h(GP);end=h(ONLINE);z=d(ZERO);hm=h(MATCHED)
    p=h(STATIC_HIST,K1);i=h(STATIC_HIST)
    val={'gp_total':gp-end,'gp_remove_shrink':gp-p,'gp_drop_replacement':p-i,'gp_to_online_fixed2pl':i-end,
         'zero_to_warm':z-end,'hist_intercept':z-h(INTERCEPT),'hist_discrimination':h(INTERCEPT)-hm,
         'warm_prior':hm-end,'hist_parameters_same_ridge':z-hm,'pure_online':d(STATIC)-z,
         'quota_release':d(MOE)-d(UNLOCK75),'core_75_to_50':d(UNLOCK75)-d(FREE),
         'core_50_to_25':d(FREE)-d(UNLOCK25),'extra_waves':d(UNLOCK25)-d(BATCH),
         'batch_total':d(MOE)-d(BATCH),'unlock_total':d(MOE)-d(FREE)}
    if (HI,HDS,K0) in a:
        for name,ds_static,h_static in [('ds',d(STATIC),h(HDS)),('gp',h(DGP),h(HGP))]:
            route=((ds_static-z)+(h_static-hm))/2
            hist=((ds_static-h_static)+(z-hm))/2
            np.testing.assert_allclose(route+hist,ds_static-hm,atol=1e-10)
            val.update({name+'_route_shapley':route,name+'_history_shapley':hist,
                        name+'_interaction':(ds_static-z)-(h_static-hm),
                        name+'_history_static':ds_static-h_static,name+'_online_hist':h_static-hm,
                        name+'_online_ds':ds_static-z})
    np.testing.assert_allclose(gp-end,(gp-p)+(p-i)+(i-end),atol=1e-10)
    return val

def run(pool,fast=False):
    ids,names,y,folds=panel(pool)
    idx,ref=draw(y);truth=y.mean(axis=1)
    n,m=len(ids),len(names)
    assert y.shape==(m,n) and set(folds)==set(range(5))
    group=defaultdict(lambda:defaultdict(dict));waves={}
    import itertools
    extra=cat.factorial(pool) if hasattr(cat,'factorial') and (DATA/pool/'factorial.jsonl').exists() else []
    for r in itertools.chain(records(pool,extra=True),extra):
        k=r['k'];j=r['index'];md=r['method'];rd=r['reader']
        assert names[j]==r['agent'] and r['fold']==folds[j]
        assert abs(r['actual']-truth[j])<1e-10
        assert len(set(sum(r['waves'],[])))==k
        for attr,tag in [('estimate',K0),('observed',K1)]:
            if r.get(attr) is None:continue
            key=(rd,md,tag)
            assert j not in group[k][key]
            group[k][key][j]=r[attr]
            waves[k,key]=len(r['waves'])
    assert group and all((HI,GP,K0) in v for v in group.values())
    scores=[];tests=[];effects=[]
    for k,arms in sorted(group.items()):
        readers=[x for x in [DS,*AA] if (x,STATIC,K0) in arms]
        point={};boot={};factor=bool((HI,HDS,K0) in arms)
        for key,by_index in sorted(arms.items()):
            r,method,o=key
            pred=np.array([by_index[j] for j in range(m)])
            assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=1))
            values=stats(truth,pred)[0];point[key]=values
            draws=stats(ref,pred[idx]);boot[key]=draws
            data=dict(dataset=pool,reader=r,k=k,method=method,readout=o,waves=waves[k,key],agents=m,n=n,
                      scope='primary' if method in PRIMARY else 'control',seed=SEED)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                limits=np.nanpercentile(draws,[2.5,97.5],axis=0)
            for l,metric in enumerate(METS):
                data[metric]=values[l];data[metric+'_lo'],data[metric+'_hi']=limits[:,l]
                data[metric+'_n']=np.isfinite(draws[:,l]).sum()
            scores.append(data)
        families=defaultdict(list)
        for family,left,right in eligible_pairs(point,readers):
            et=point[left]-point[right];bt=boot[left]-boot[right]
            for j,metric in enumerate(METS):
                if j>=4 and family!='replacement':continue
                info=dict(dataset=pool,k=k,metric=metric,comparison=family,reader=left[0],method=left[1],readout=left[2],
                          ref_reader=right[0],ref_method=right[1],ref_readout=right[2])
                row=info|desc(bt[:,j],et[j])
                families[family,metric].append(row)
        for fam in families.values():holm(fam);tests+=fam
        est=decompose({a:v[0] for a,v in point.items()});samples=decompose({a:v[:,0] for a,v in boot.items()})
        subset=[dict(dataset=pool,k=k,term=name,**desc(samples[name],v)) for name,v in est.items()]
        holm(subset);effects.extend(subset)
        print(pool,k,len(arms),readers,'factorial',factor,flush=True)
    T.mkdir(exist_ok=True)
    for label,t in [('metrics',scores),('pairs',tests),('terms',effects)]:write(T/f'{pool}-{label}.csv',t)
def merge(final):
    for label,f in [('metrics','cat_mechanism_ablation'),('pairs','cat_paired'),('terms','cat_contributions')]:
        data=[r for pool in ALL for r in rows(T/f'{pool}-{label}.csv')]
        write(R/(f+'.csv'),data)
        if label=='metrics':
            if final:
                assert len([r for r in data if r['reader']=='DS' and r['method']==STATIC and r['readout']==K0])==35
                assert len([r for r in data if r['reader']=='Astra' and r['method']==STATIC and r['readout']==K0])==20
                assert len([r for r in data if r['reader']=='Luna' and r['method']==STATIC and r['readout']==K0])==9
                assert sum(r['method']==HDS and r['readout']==K0 for r in data)==35
            ref={(r['pool'],r['k'],r['method']):r for r in rows(R.parent/'12_15_phase6/all_benchmarks_metrics.csv') if r['scope']=='common'}
            checked=0
            for r in data:
                if r['dataset']=='Clean150' or r['method'] not in (GP,ONLINE,STATIC,MOE) or r['reader'] not in (DS,HI) or r['readout']!=K0:continue
                v=ref[r['dataset'],r['k'],r['method']]
                assert max(abs(float(r[t])-float(v[t])) for t in METS[:4])<1e-9
                checked+=1
            assert checked==120
        print(f,len(data))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    args=sys.argv[1:]
    targets=[x for x in args if x in ALL] or ALL
    if 'merge' not in args:
        with ProcessPoolExecutor(6) as p:list(p.map(run,targets))
    if 'final' in args or all((T/f'{name}-metrics.csv').exists() for name in ALL):merge('final' in args)
