"""Scores in percentage points. Common-agent draws retain pairings, ties use midranks."""
import numpy as np
from scipy.stats import rankdata

MEASURES = ['mae','rmse','tau','rho']
REPEATS = 1000
SEED = 20261211


def ratio(x, y):
    return np.divide(x, y, out=np.full(x.shape,np.nan), where=y>0)


def measure(truth, pred):
    t,p = np.broadcast_arrays(np.atleast_2d(truth), np.atleast_2d(pred))
    t,p = t.round(12),p.round(12)
    err = 100*(p-t)
    mae = np.mean(abs(err), axis=1)
    rmse = np.sqrt(np.mean(err**2,axis=1))
    rt,rp = [rankdata(a,axis=1)-(a.shape[1]+1)/2 for a in (t,p)]
    rho = ratio((rt*rp).sum(axis=1),np.sqrt((rt**2).sum(axis=1)*(rp**2).sum(axis=1)))
    i,j = np.triu_indices(t.shape[1],1)
    tau = []
    for start in range(0,len(t),128):
        a,b = [np.sign(x[start:start+128,i]-x[start:start+128,j]).astype(np.int8) for x in (t,p)]
        tau.extend(ratio((a*b).sum(axis=1),np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))))
    return np.column_stack([mae,rmse,tau,rho])


def summarize(truth, pred, indices):
    if not np.all(np.isfinite(pred) & (pred>=-1e-12) & (pred<=1+1e-12)):
        raise ValueError("Invalid estimates")
    random = pred.ndim == 2
    if random:
        assert pred.shape == (REPEATS,len(truth))
    values = measure(truth,pred)
    dist = values if random else measure(truth[indices],pred[indices])
    row = {'type':'MC' if random else 'exact','n_agents':len(truth)}
    for j,key in enumerate(MEASURES):
        v = values[:,j]
        d = dist[:,j]
        d = d[np.isfinite(d)]
        row[key] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        row[key+'_sd'] = float(np.std(d,ddof=1)) if random and len(d)>1 else None
        row[key+'_lo'],row[key+'_hi'] = np.quantile(d,[.025,.975]) if len(d) and not random else (None,None)
        row[key+'_n'] = len(d)
    return row


def auc(y, scores):
    pos = y.sum(axis=1)
    return ratio(y@rankdata(scores)-pos*(pos+1)/2,pos*(len(scores)-pos))
