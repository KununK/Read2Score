"""Within-stem BFCL rank discrimination. Pairs must share the same historical public packet."""
from collections import defaultdict
import numpy as np
from paths import DATA,REPORT,P4,records,csvout
from study import frozen,SEED

def main():
    rows=records(REPORT/'BFCL800-items.csv')
    stem={r['id']:r['l0'] for r in records(DATA/'bfcl_fields_audit.csv')}
    arms=list(dict.fromkeys(r['arm'] for r in rows));ids=[r['id'] for r in rows if r['arm']==arms[0]]
    clusters=defaultdict(list)
    for i,uid in enumerate(ids):clusters[stem[uid]].append(i)
    groups=[v for v in clusters.values() if len(v)>1]
    pairs=np.concatenate([np.array([(i,j) for a,i in enumerate(g) for j in g[a+1:]]) for g in groups])
    mat=records(P4/'bfcl-matrix.csv');y=np.array([[int(r[i]) for i in ids] for r in mat])
    left,right=pairs.T;truth=y[:,left]-y[:,right];den=(truth!=0).sum(1);out=[]
    for arm in arms:
        subset=[r for r in rows if r['arm']==arm]
        assert [r['id'] for r in subset]==ids
        for key,sign in [('b',-1),('p',1)]:
            s=sign*np.array([float(r[key]) for r in subset])
            comp=np.sign(s[left]-s[right]);z=truth*comp
            v=np.divide((z>0).sum(1)+.5*((truth!=0)&(z==0)).sum(1),den,out=np.full(len(y),np.nan),where=den>0)
            v=v[np.isfinite(v)];rng=np.random.default_rng(SEED)
            lo,hi=np.quantile(rng.choice(v,(2000,len(v))).mean(1),[.025,.975])
            out.append(dict(arm=arm,score=key,total_stems=len(clusters),repeated_stems=len(groups),items_in_repeated_stems=sum(map(len,groups)),unordered_pairs=len(left),
                            defined=len(v),mean_concordance=v.mean(),lo=lo,hi=hi))
    csvout(REPORT/'bfcl_within_stem.csv',out)
if __name__=='__main__':main()
