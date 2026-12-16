"""Save OOF predictions and exact selections. Run each pool once with pinned task and agent order."""
from panels import *
import advanced
import concurrent.futures as cf
from methods import ability,medoids,draw_stratified,cells
from history import Historical
sys.path.insert(0,str(EXT/'fluid-benchmarking'))
from fluid_benchmarking.engine import run_fluid_benchmarking
from scipy.spatial.distance import pdist,squareform
from scipy.stats import rankdata
from scipy.special import expit

def pam(d,k):
    # Start at the frozen BUILD + within-cell solution. Apply exhaustive best swaps.
    m,labels=medoids(d,k)
    while True:
        sub=d[m];c=sub.argmin(axis=0)
        one,two=np.partition(sub,1,axis=0)[:2]
        drop=np.clip(d-one,0,two-one)
        loss=np.zeros((len(d),k))
        perm=np.argsort(c,kind='stable')
        occupied,first=np.unique(c[perm],return_index=True)
        loss[:,occupied]=np.add.reduceat(drop[:,perm],first,axis=1)
        gain=np.maximum(one-d,0).sum(axis=1)[:,None]-loss
        gain[m]=-np.inf
        incoming,out=np.unravel_index(gain.argmax(),gain.shape)
        if gain[incoming,out]<=1e-9:break
        m[out]=incoming
        assert abs(one.sum()-d[m].min(axis=0).sum()-gain[incoming,out])<1e-7
    labels=d[m].argmin(axis=0);labels[m]=np.arange(k)
    return m,labels
def corr_distance(z):
    centered=z-z.mean(axis=0)
    unit=centered/np.maximum(np.linalg.norm(centered,axis=0),1e-12)
    d=np.clip(1-unit.T@unit,0,2)
    # Treat identical response columns, including identical constants, as duplicates.
    d[cdist(z.T,z.T,'hamming')==0]=0
    np.fill_diagonal(d,0.)
    return d
def cluster_pred(y,dist,k):
    sel,cl=pam(dist,k)
    return y[:,sel]@(np.bincount(cl,minlength=k)/len(cl)),np.tile(sel,(len(y),1))
def online(hist,y,k):
    irt=np.column_stack([hist.a,hist.d/hist.a])
    estimates=[];replaced=[];selected=[];latencies=[]
    for row in y:
        t0=time.perf_counter_ns()
        result=run_fluid_benchmarking(lm_responses=row,irt_model=irt,n_max=k,method='map',start_ability=0.)
        latency=(time.perf_counter_ns()-t0)*1e-9
        theta=result['abilities_fb'][-1];sel=result['items_fb']
        prob=expit(theta*hist.a-hist.d)
        estimates.append(prob.mean());prob[sel]=row[sel]
        replaced.append(prob.mean());selected.append(sel);latencies.append(latency)
    return tuple(np.array(x) for x in (estimates,replaced,selected,latencies))
def train_fold(job):
    z,dist,folds,idx,budgets,folder=job
    train=z[folds!=idx];ii=np.flatnonzero(folds==idx);test=z[ii]
    h=Historical(train,max(budgets));corr=corr_distance(train)
    for k in budgets:
        out=folder/f'fold{idx}-k{k}.npz'
        if out.exists():continue
        st=time.time()
        pred,grab,anchor,_=h.deterministic(test,k)
        est,variant,order,clock=online(h,test,k)
        models={'Anchor Points':cluster_pred(test,corr,k),
                'gp-IRT':(pred['gp-IRT'],np.tile(grab,(len(ii),1))),
                'Outcome-KRR':(pred['Outcome-KRR'],np.tile(anchor,(len(ii),1))),
                FLUID:(est,order),'Fluid-pIRT':(variant,order)}
        models.update(advanced.fit_predict(train,test,dist,k,SEED+idx))
        seed=SEED+z.shape[1]+100*k+idx
        mid=h.midrange(test,k,1000,np.random.default_rng(seed))
        mid_sel=h.mid[np.random.default_rng(seed).random((1000,len(h.mid))).argsort(axis=1)[:,:k]]
        if len(h.mid)<k:mid_sel=np.column_stack([mid_sel,np.tile(h.extra[:k-len(h.mid)],(1000,1))])
        assert np.allclose(test[:,mid_sel].mean(axis=2).T,mid['Mid-raw'])
        pack=dict(ii=ii,train=np.flatnonzero(folds!=idx),fluid_s=clock,mid_count=len(h.mid),mid_sel=mid_sel,**mid)
        for key,(scores,selected) in models.items():
            assert selected.shape==(len(ii),k)
            assert np.isfinite(scores).all() and np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
            pack[key]=scores;pack[key+'_ids']=selected
        tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,**pack);tmp.replace(out)
        print(folder.name,idx,k,'fold done',round(time.time()-st,2),flush=True)
def reader_selection(y,space,k,share):
    fit=space.estimate(y,k,**(f.PARAM|{'shared':share}))
    sel=fit['selected'];core=fit['core']
    clocks=np.zeros(len(y))
    if share<1:
        assert len(core)==int(np.ceil(.75*k))
        for j in range(len(y)):
            times=[]
            for _ in range(5):
                start=time.perf_counter_ns()
                theta=ability(y[j:j+1,core],.5*space.b[core])[0,0]
                route=space.route(core,theta,k,.5,.5)
                times.append((time.perf_counter_ns()-start)*1e-9)
                assert np.array_equal(route,sel[j])
            clocks[j]=np.median(times)
    return fit['rasch'],sel,clocks
def run(pool,strict=False,workers=5):
    ids,names,y,space,dist=get(pool,strict)
    n=len(ids);m=len(y);folds=f.ev.oof(m);ks=KS[pool]
    tag=pool+('-listed' if strict=='listed' else '-strict' if strict else '')
    if pool=='TAU-Airline50' and not strict:assert np.sum(np.ptp(y,axis=1)>0)>=15
    if pool in OLD:
        key=pool if pool!='Controlled100' else 'Controlled100-5fold'
        hist={r['agent']:int(r['test_fold']) for r in readcsv(p5.OLD/'folds.csv') if r['pool']==key}
        if hist:assert all(hist[a]==v for a,v in zip(names,folds))
    folder=CACHE/tag;folder.mkdir(parents=True,exist_ok=True)
    lock=dict(pool=tag,names=names,ids=ids,seed=SEED,folds=folds.tolist(),k=ks,
              y_sha=sha(y.tobytes()),map_sha=sha(space.dist.tobytes()),params=f.PARAM|dict(ridge=.25))
    if (folder/'design.json').exists():assert encode(js(folder/'design.json'))==encode(lock)
    else:save(folder/'design.json',lock)
    np.savez_compressed(folder/'labels.npz',y=y,b=space.b,valid=space.valid,category=space.repo.astype(str))
    jobs=[(y,dist,folds,idx,ks,folder) for idx in range(5)]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        tasks=[ex.submit(train_fold,j) for j in jobs]
        for k in ks:
            out=folder/f'cold-k{k}.npz'
            if out.exists():continue
            pack={}
            for name,groups in [('Uniform Random',[np.arange(n)]),('Stratified Random',cells(space.repo))]:
                w=draw_stratified(groups,k,n,1000,np.random.default_rng(SEED+n+k))
                pack[name]=w@y.T;pack[name+'_ids']=np.nonzero(w)[1].reshape(1000,k)
            pack['Text-Medoids'],pack['Text-Medoids_ids']=cluster_pred(y,dist,k)
            for method,share in [(STATIC,1.),(CAT,.75)]:
                pack[method],pack[method+'_ids'],pack[method+'_s']=reader_selection(y,space,k,share)
            if pool=='TAU-Airline50':
                ab=new_space(pool,pool+'-L1',ids)
                for method,share in [(STATIC,1.),(CAT,.75)]:
                    key=method+' L1';pack[key],pack[key+'_ids'],pack[key+'_s']=reader_selection(y,ab,k,share)
            np.savez_compressed(out,**pack)
        for t in tasks:t.result()
    print(tag,'COMPLETE',m,n,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name.removesuffix('-strict').removesuffix('-listed'),'listed' if name.endswith('-listed') else name.endswith('-strict'))
