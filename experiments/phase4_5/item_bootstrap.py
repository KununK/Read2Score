"""Paired uncertainty over both tasks and submissions. Shared task weights preserve model pairing."""
import json
import numpy as np
from paths import ROOT,REPORT,records,csvout
from study import SEED,FLAGSHIPS,frozen

def item_draws(y,score,weights,agents):
    # Midranks over resampled items via weighted positive-versus-negative U statistics.
    _,inverse=np.unique(score,return_inverse=True)
    order=np.argsort(inverse,kind='stable');groups=inverse[order]
    starts=np.r_[0,np.flatnonzero(np.diff(groups))+1];chunks=[]
    for start in range(0,len(weights),40):
        w=weights[start:start+40];total=w.sum(1)[:,None]
        counts=np.add.reduceat(w[:,order],starts,axis=1)
        mid=(np.cumsum(counts,axis=1)-counts*.5)[:,inverse]
        pos=w@y.T
        s=(w*mid)@y.T-.5*pos*pos
        denom=pos*(total-pos)
        value=np.divide(s,denom,out=np.full_like(s,np.nan),where=denom>0)
        subset=agents[start:start+len(w)]
        chunks.append(np.nanmean(np.take_along_axis(value,subset,axis=1),axis=1))
    return np.concatenate(chunks)

def run():
    output=[]
    for pool in ('First100','Clean150','Terminal89','BFCL800'):
        rows=records(REPORT/(pool+'-items.csv'));arms=sorted({r['arm'] for r in rows})
        by={a:[r for r in rows if r['arm']==a] for a in arms};ids=[r['id'] for r in by[arms[0]]];n=len(ids)
        if pool in ('Clean150','First100'):names,y=frozen.ev.matrix('public',ids)
        else:
            mat=records(ROOT/'data/phase4'/('terminal-matrix.csv' if pool=='Terminal89' else 'bfcl-matrix.csv'))
            names=[r['agent'] for r in mat];y=np.array([[int(r[i]) for i in ids] for r in mat],float)
        for group,gm in [('all',np.ones(len(y),bool))]+([('flagship',np.array([a in FLAGSHIPS for a in names]))] if pool in ('Clean150','First100') else []):
            keep=gm & (y.sum(1)>0) & (y.sum(1)<n);z=y[keep]
            rng=np.random.default_rng(SEED);weights=rng.multinomial(n,np.full(n,1/n),1000)
            indices=rng.integers(len(z),size=(len(weights),len(z)));boot={};points={}
            for arm in arms:
                s=-np.array([float(r['b']) for r in by[arm]])
                assert [r['id'] for r in by[arm]]==ids
                point=frozen.auc(z,s).mean(); bs=item_draws(z,s,weights,indices);lo,hi=np.quantile(bs,[.025,.975])
                points[arm]=point;boot[arm]=bs
                output.append(dict(pool=pool,group=group,left=arm,right='',items=n,agents=len(z),estimate=point,lo=lo,hi=hi))
            for pair in records(REPORT/'auc_paired.csv'):
                if pair['pool']!=pool or pair['group']!=group or pair['sample']!='all' or pair['score']!='b':continue
                a,b=pair['left'],pair['right']
                if a in arms:
                    v=boot[a]-boot[b];point=points[a]-points[b]
                elif a=='DS ON−OFF':
                    v=boot['DS-ON']-boot['DS-OFF']-boot['Q14-ON']+boot['Q14-OFF']
                    point=points['DS-ON']-points['DS-OFF']-points['Q14-ON']+points['Q14-OFF']
                else:continue
                lo,hi=np.quantile(v,[.025,.975])
                output.append(dict(pool=pool,group=group,left=a,right=b,items=n,agents=len(z),estimate=point,lo=lo,hi=hi))
    csvout(REPORT/'auc_two_way_bootstrap.csv',output)
if __name__=='__main__':run()
