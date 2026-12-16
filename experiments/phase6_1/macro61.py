"""Aggregate MAE contrasts. Preserve dependence across the SWE-bench slices."""
from contrast61 import *
from itertools import chain
BINS={'six':CORE,'eight':ALL[:-1],'openai5':['Clean150','Terminal89','GAIA165','TAU-Airline50','CORE45'],'openai2':['Clean150','GAIA165']}
def design():
    rng=np.random.default_rng(SEED)
    pools={pool:panel(pool)[:2] for pool in ALL}
    parts={p:set(pools[p][0]) for p in ('Clean150','Rest400','Public500','Controlled100')}
    assert parts['Public500']==parts['Rest400']|parts['Controlled100'] and parts['Clean150']<=parts['Rest400']
    assert pools['Clean150'][1]==pools['Public500'][1]==pools['Rest400'][1]
    common=rng.integers(67,size=(B,67))
    subs=[parts['Controlled100'],parts['Rest400']-parts['Clean150'],parts['Clean150']]
    weights={}
    for subset in subs:
        keys=sorted(subset);n=len(keys)
        weights.update(zip(keys,rng.multinomial(n,np.full(n,1/n),size=B).T))
    for pool,(ids,agents) in pools.items():
        n,m=len(ids),len(agents)
        ix=common if pool in ('Public500','Rest400','Clean150') else rng.integers(m,size=(B,m))
        w=np.array([weights[i] for i in ids]).T if pool in parts else rng.multinomial(n,np.full(n,1/n),size=B)
        assert (w.sum(axis=1)==n).all()
        yield pool,ix,w

def collect(agents_only):
    res={}
    for p,ix,w in design():
        ids,names,y,folds=panel(p);truth=y.mean(1)
        ref=np.take_along_axis((w@y.T)/len(ids),ix,axis=1)
        if agents_only:ref=truth[ix]
        data=defaultdict(lambda:defaultdict(dict))
        for r in chain(records(p,extra=True),cat.factorial(p)):
            for attr,tag in [('estimate',K0),('observed',K1)]:
                if r.get(attr)!=None:data[r['k']][r['reader'],r['method'],tag][r['index']]=r[attr]
        bybudget={}
        for k,grp in data.items():
            score={}
            for key,x in grp.items():
                pred=np.array([x[i] for i in range(len(names))])
                score[key]=100*np.r_[abs(pred-truth).mean(),abs(pred[ix]-ref).mean(axis=1)]
            bybudget[k]=score
        res[p]=bybudget
    return res
def main(agents_only):
    panels=collect(agents_only)
    results=[];pairs=[];gains=[]
    for grid,pools in BINS.items():
        cells=[g for p in pools for g in panels[p].values()]
        keys=set.intersection(*(set(c) for c in cells))
        arms=[x for x in [DS,*AA] if (x,STATIC,K0) in keys]
        for scale in ['cell','pool']:
            def agg(vals):
                return np.mean(vals,axis=0) if scale=='cell' else np.average(vals,axis=0,weights=[1/len(panels[p]) for p in pools for g in panels[p]])
            mean={key:agg([a[key] for a in cells]) for key in keys}
            ref=dict(grid=grid,weight=scale,pools=len(pools),budgets=len(cells))
            for (r,a,o),v in sorted(mean.items()):
                l,h=np.percentile(v[1:],[2.5,97.5])
                results.append(ref|dict(reader=r,method=a,readout=o,mae=v[0],lo=l,hi=h))
            groups=defaultdict(list)
            for group,a,b in eligible_pairs(keys,arms):
                vals=mean[a]-mean[b]
                r=ref|dict(comparison=group,reader=a[0],method=a[1],readout=a[2],ref_reader=b[0],ref_method=b[1],ref_readout=b[2],
                           better=sum(int(c[a][0]<c[b][0]-1e-12) for c in cells),**desc(vals[1:],vals[0]))
                groups[group].append(r)
            for g in groups.values():holm(g);pairs.extend(g)
            ts=[ref|dict(term=name,**desc(v[1:],v[0])) for name,v in decompose(mean).items()]
            holm(ts);gains.extend(ts)
    prefix='agent_only_' if agents_only else 'macro_'
    write(R/(prefix+'means.csv'),results);write(R/(prefix+'tests.csv'),pairs);write(R/(prefix+'contributions.csv'),gains)
    for r in gains:
        if r['grid']=='eight' and r['weight']=='cell':
            print(r['term'],*[round(r[k],4) for k in ('delta','lo','hi','holm_p')])
if __name__=='__main__':
    main(False);main(True)
