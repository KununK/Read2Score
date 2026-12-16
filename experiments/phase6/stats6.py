"""Cross-fitted predictions, crossed reference bootstrap and per-family Holm tests."""
from panels import *
from metrics import measure
import warnings,itertools
B=1000
PFX=D/'statistics'
PFX.mkdir(exist_ok=True)
ALL=list(KS)+['TAU-Airline50-listed','TAU-Airline50-strict']
MAIN=['Uniform Random','Stratified Random','Text-Medoids','Anchor Points','gp-IRT','Mid-linear','SparseEval','EssenceBench','Outcome-KRR',FLUID,'TailoredBench',STATIC,CAT]
EXTRA=['Mid-raw','Fluid-pIRT']
MC={'Uniform Random','Stratified Random','Mid-linear','Mid-raw'}
MET=['mae','rmse','tau','rho']
def pack_values(data):
    return {k:(v if not isinstance(v,(float,np.floating)) or np.isfinite(v) else None) for k,v in data.items()}
def checks(ids,k,n):
    assert ids.min()>=0 and ids.max()<n and ids.shape[1]==k and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
def reconstruct(pool,folder,k,m,n,folds):
    arms=MAIN+EXTRA+([STATIC+' L1',CAT+' L1'] if 'TAU' in pool else [])
    with np.load(folder/f'cold-k{k}.npz') as a:
        cold={arm:a[arm] for arm in arms if arm in a}
        for arm in cold:checks(a[arm+'_ids'],k,n)
    mid=[];warm={arm:np.full((B,m) if arm in MC else (m,),np.nan) for arm in arms if arm not in cold}
    for j in range(5):
        with np.load(folder/f'fold{j}-k{k}.npz') as a:
            idx=a['ii'];assert np.array_equal(np.flatnonzero(folds==j),idx)
            assert np.array_equal(a['train'],np.flatnonzero(folds!=j))
            for arm in warm:
                warm[arm][...,idx]=a[arm]
                checks(a['mid_sel' if arm in MC else arm+'_ids'],k,n)
            mid.append(int(a['mid_count']))
    pred=cold|warm
    assert all(np.isfinite(p).all() and p.min()>=-1e-9 and p.max()<=1+1e-9 for p in pred.values())
    return {x:pred[x] for x in arms},mid
def holm(rows):
    rows=sorted((r for r in rows if r['p'] is not None),key=lambda r:r['p'])
    pv=0.
    for j,r in enumerate(rows):
        pv=max(pv,min(1.,r['p']*(len(rows)-j)))
        r['p_holm']=pv;r['tests']=len(rows)
def infer(pool):
    folder=CACHE/pool;lock=js(folder/'design.json');names=lock['names']
    y=np.load(folder/'labels.npz')['y'];m,n=y.shape
    assert sha(y.tobytes())==lock['y_sha'] and len(names)==len(set(names))==m
    folds=np.array(lock['folds']);assert np.array_equal(f.ev.oof(m),folds)
    truth=y.mean(axis=1);true_rank=rankdata(-truth.round(12))
    metrics=[];paired=[];rows=[];rng=np.random.default_rng(SEED)
    idx=rng.integers(m,size=(B,m))
    q=rng.multinomial(n,np.full(n,1/n),size=B)
    boot_truth=np.take_along_axis((q@y.T)/n,idx,axis=1)
    # Sample common designs per bootstrap to integrate design variation, no label-dependent draws.
    RPT=32;mc=rng.integers(B,size=(B,RPT))
    for k in lock['k']:
        pred,mid=reconstruct(pool,folder,k,m,n,folds)
        point={};boot={}
        for arm,p in pred.items():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                vals=measure(truth,p)
                point[arm]=np.nanmean(vals,axis=0)
                if arm in MC:
                    z=p[mc[:,:,None],idx[:,None,:]]
                    boot[arm]=np.nanmean(measure(np.repeat(boot_truth,RPT,axis=0),z.reshape(-1,m)).reshape(B,RPT,4),axis=1)
                else:boot[arm]=measure(boot_truth,p[idx])
                limits=np.nanpercentile(boot[arm],[2.5,97.5],axis=0)
            stat=dict(pool=pool,k=k,method=arm,agents=m,items=n,scope='common' if arm in MAIN else 'supplement',
              cv_seed=SEED,repeats=len(vals),bootstrap=B,mid_candidates_by_fold=encode(mid) if arm.startswith('Mid') else '')
            for j,key in enumerate(MET):
                stat[key]=point[arm][j];stat[key+'_lo'],stat[key+'_hi']=limits[:,j]
                stat[key+'_valid_boot']=np.isfinite(boot[arm][:,j]).sum()
                stat[key+'_valid_point']=np.isfinite(vals[:,j]).sum()
            metrics.append(pack_values(stat))
            est=p.mean(axis=0) if arm in MC else p
            rank=rankdata(-est.round(12))
            for j,name in enumerate(names):
                rows.append(dict(pool=pool,k=k,method=arm,agent=name,test_fold=folds[j],actual=truth[j],estimate=est[j],true_rank=true_rank[j],pred_rank=rank[j],estimate_type='design_mean' if arm in MC else 'single'))
        for j,key in enumerate(MET):
            group=[]
            for a,b in itertools.combinations(pred,2):
                if not (a in (CAT,STATIC) or b in (CAT,STATIC)):continue
                if b in (CAT,STATIC) and a!=STATIC:a,b=b,a
                diff=point[a][j]-point[b][j]
                draws=boot[a][:,j]-boot[b][:,j];draws=draws[np.isfinite(draws)]
                lo,hi=np.percentile(draws,[2.5,97.5]) if len(draws) else (None,None)
                p=(1+np.count_nonzero(abs(draws-diff)>=abs(diff)-1e-12))/(len(draws)+1) if len(draws) and np.isfinite(diff) else None
                group.append(pack_values(dict(pool=pool,k=k,metric=key,left=a,right=b,delta=diff,lo=lo,hi=hi,p=p,valid_bootstrap=len(draws))))
            holm(group);paired.extend(group)
        print(pool,k,'summarized',len(pred),flush=True)
    for label,records in [('metrics',metrics),('paired',paired),('pred',rows)]:writecsv(PFX/f'{pool}-{label}.csv',records)
def assemble():
    def keys(r):return r['pool'],r['k'],r['agent'],r['method']
    costs={keys(r):r for r in readcsv(R/'runtime_systems.csv')}
    if (R/'extra_systems.csv').exists():
        for r in readcsv(R/'extra_systems.csv'):
            assert keys(r) not in costs
            costs[keys(r)]=r
    metrics=[];pairs=[];pred=[]
    for pool in ALL:
        metrics+=readcsv(PFX/f'{pool}-metrics.csv')
        pairs+=readcsv(PFX/f'{pool}-paired.csv')
        for r in readcsv(PFX/f'{pool}-pred.csv'):
            match=costs.get(keys(r));full=costs.get((*keys(r)[:3],'Full'))
            if match and 'estimate' in match:
                assert abs(float(match['estimate'])-float(r['estimate']))<1e-10
            r['timing_basis']=(match or {}).get('basis','leaf_span_s + measured online routing' if match else '')
            for col in ['off_cost','our_cost','off_8w_min','our_8w_min']:
                r[col]=((full if col.startswith('off') else match) or {}).get(col)
            pred.append(r)
    assert sum(r['scope']=='common' for r in metrics)==13*sum(len(KS[p.removesuffix('-strict').removesuffix('-listed')]) for p in ALL)
    for r in readcsv(R/'pta_irt_head2head.csv'):
        if r['method'] in (STATIC,CAT):
            check=next(x for x in metrics if x['pool']==PTA and x['k']==r['k'] and x['method']==r['method'])
            assert all(np.isclose(float(check[v]),float(r[v])) for v in MET)
        else:metrics.append(r|dict(scope='trajectory'))
    for r in readcsv(R/'pta_irt_predictions.csv'):
        if r['method'] not in (STATIC,CAT):
            r.pop('selected');r['test_fold']=r.pop('fold');pred.append(r|dict(estimate_type='single'))
    for r in readcsv(R/'pta_irt_paired.csv'):
        if r['left'].startswith('PTA') or r['right'].startswith('PTA'):pairs.append(dict(pool=PTA,tests=6)|r)
    writecsv(R/'all_benchmarks_metrics.csv',metrics)
    writecsv(R/'all_benchmarks_predictions.csv',pred)
    writecsv(R/'paired.csv',pairs)
    print('metrics, predictions, tests',len(metrics),len(pred),len(pairs))
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='assemble':assemble()
        else:infer(name)
