"""Paired system uncertainty for fixed measured queues and profile costs."""
from base import *
import numpy as np
from collections import defaultdict
def intervals():
    rows=readcsv(R/'runtime_systems.csv')
    batches=defaultdict(dict)
    for r in rows:
        batches[r['pool'],int(r['k']),r['method']][r['agent']]=r
    reference={(r['pool'],int(r['k']),r['method']):r for r in readcsv(R/'hal_runtime_cost_audit.csv')}
    out=[]
    for key,by_agent in batches.items():
        pool,k,a=key;g=reference[key];m=len(by_agent)
        if a=='Full':continue
        assert set(by_agent)==set(batches[pool,k,'Full']) and m==int(g['agents'])
        samples=np.random.default_rng(20261211).integers(m,size=(1000,m))
        def means(col):
            data=np.array([float(by_agent[n][col]) for n in sorted(by_agent)])
            return np.r_[data.mean(),data[samples].mean(axis=1)]
        row=dict(pool=pool,k=k,method=a,agents=m,bootstrap_systems=1000)
        for units,off,sub,prof in [('time','off_8w_min','our_8w_min','profile_min'),('cost','off_cost','our_cost','profile_usd')]:
            full,ours=means(off),means(sub)
            upfront=float(g[prof]) if a!='Fluid-IRT-CAT' else 20*full
            for field,v in [('m1_net_'+units+'_saved_pct',100*(1-(ours+upfront)/full)),(units+'_saved_pct',100*(1-ours/full))]:
                assert np.isclose(float(g[field]),v[0])
                row[field]=v[0]
                row[field+'_lo'],row[field+'_hi']=np.percentile(v[1:],[2.5,97.5])
        out.append(row)
    writecsv(R/'runtime_system_intervals.csv',out)
    print('paired system intervals',len(out))
if __name__=='__main__':intervals()
